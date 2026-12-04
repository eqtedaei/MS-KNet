"""MSNet2 - efficient coarse-to-fine kernel estimator (shared weights over the levels).

What is new w.r.t. the first multi-scale network
  * RESIDUAL refinement: at a level that has a prior (the up-sampled estimate of the coarser level) the network outputs a
    correction in logit space:   k_j = softmax( log(k_prior + eps) + delta ).  At the coarsest level (no prior) it is a plain
    prediction.  The last conv is zero-initialised, so a refinement level starts as "copy the prior".
  * One kernel canvas PER LEVEL (e.g. 113 / 57 / 29), so the coarse levels are cheap and the full-resolution kernel can be larger.
  * MULTI-CROP evidence: n crops of the same image (n may differ per level) are encoded separately; ALL their tokens are
    concatenated and the decoder queries cross-attend to them, so the crops are combined inside the network (no averaging
    of per-crop kernels afterwards).
  * Autocorrelation of the gradient images (of b and of the Wiener-deblurred image) is an extra input of the spectrum stream.
  * Per-level FiLM (scale / shift) of the decoder queries and of the output head, plus a level embedding.
  * GroupNorm instead of BatchNorm (levels / crop sizes / batch composition no longer disturb the statistics).
Input crops: any size that is a multiple of 16 (96..256)."""
import torch, torch.nn as nn, torch.nn.functional as F
from fftconv import wiener
from tvadmm import tv_admm


def norm(c, kind): return nn.GroupNorm(8, c) if kind == "gn" else nn.BatchNorm2d(c)


def cbr(i, o, s=1, nk="gn"):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), norm(o, nk), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, i, o, s, nk):
        super().__init__()
        self.c1 = cbr(i, o, s, nk)
        self.c2 = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), norm(o, nk))
        self.skip = nn.Identity() if (i == o and s == 1) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), norm(o, nk))

    def forward(self, x): return F.relu(self.c2(self.c1(x)) + self.skip(x))


def stage(i, o, nk): return nn.Sequential(Res(i, o, 2, nk), Res(o, o, 1, nk))
def up(i, o, nk): return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), cbr(i, o, 1, nk))


class Encoder(nn.Module):
    def __init__(self, cin, dim, nk):
        super().__init__()
        self.stem = cbr(cin, 32, 1, nk)
        self.stages = nn.Sequential(stage(32, 64, nk), stage(64, 128, nk), stage(128, 256, nk), stage(256, dim, nk))   # stride 16

    def forward(self, x): return self.stages(self.stem(x))


def _win(H, W, dev):
    return torch.hann_window(H, periodic=False, device=dev)[:, None] * torch.hann_window(W, periodic=False, device=dev)[None, :]


def log_spectrum(x):
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float(); H, W = x.shape[-2:]
        x = (x - x.mean(dim=(2, 3), keepdim=True)) * _win(H, W, x.device)
        s = torch.log1p(torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1)).abs())
        return (s - s.mean(dim=(2, 3), keepdim=True)) / (s.std(dim=(2, 3), keepdim=True) + 1e-6)


def acorr_maps(x):
    """Autocorrelation (zero lag in the centre, normalised, signed sqrt) of the horizontal / vertical gradient of x (N,1,H,W) -> (N,2,H,W)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float(); H, W = x.shape[-2:]
        g = torch.cat([F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0)), F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))], 1)
        g = (g - g.mean(dim=(2, 3), keepdim=True)) * _win(H, W, x.device)
        ac = torch.fft.fftshift(torch.fft.irfft2(torch.fft.rfft2(g).abs() ** 2, s=(H, W)), dim=(-2, -1))
        ac = ac / (ac[..., H // 2:H // 2 + 1, W // 2:W // 2 + 1] + 1e-8)
        return torch.sign(ac) * ac.abs().sqrt()


def grad_maps(x):
    dx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0)); dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return torch.cat([x - 0.5, 4 * dx, 4 * dy], 1)


def pos_for(pos, h, w):
    d = pos.shape[-1]
    g = pos.transpose(1, 2).reshape(1, d, 16, 16)
    if (h, w) != (16, 16): g = F.interpolate(g, size=(h, w), mode="bicubic", align_corners=False)
    return g.flatten(2).transpose(1, 2)


class KernelEnc(nn.Module):
    def __init__(self, dim, nk):
        super().__init__()
        self.net = nn.Sequential(cbr(1, 32, 1, nk), cbr(32, 64, 2, nk), cbr(64, 128, 2, nk), cbr(128, dim, 2, nk))
        self.pool = nn.AdaptiveAvgPool2d(4)

    def forward(self, k):
        k = (k / (k.amax((2, 3), keepdim=True) + 1e-8)).sqrt()
        return self.pool(self.net(k)).flatten(2).transpose(1, 2)           # (B, 16, dim)


class MSNet2(nn.Module):
    def __init__(self, canvases, dim=256, enc_layers=3, dec_layers=3, use_wiener=True, use_ac=True, use_ktok=True,
                 norm_kind="gn", eps=1e-2, prior_eps=1e-4,
                 latent="wiener", admm_mu=0.003, admm_gamma=0.05, admm_iters=8, admm_border=None, head="plain"):
        super().__init__()
        self.canvases, self.levels, self.dim = list(canvases), len(canvases), dim
        self.use_wiener, self.use_ac, self.use_ktok, self.eps, self.prior_eps = use_wiener, use_ac, use_ktok, eps, prior_eps
        self.head_kind = head
        self.latent, self.admm = latent, dict(mu=admm_mu, gamma=admm_gamma, iters=admm_iters, border=admm_border)   # latent image estimator: 'wiener' or 'admm' (TV-L1 ADMM)
        cin = 6 if use_wiener else 3
        cin_s = cin + ((4 if use_wiener else 2) if use_ac else 0)
        self.enc_img = Encoder(cin, dim, norm_kind); self.pos_img = nn.Parameter(torch.zeros(1, 256, dim))
        self.enc_spec = Encoder(cin_s, dim, norm_kind); self.pos_spec = nn.Parameter(torch.zeros(1, 256, dim))
        if use_ktok:
            self.kenc = KernelEnc(dim, norm_kind); self.pos_k = nn.Parameter(torch.zeros(1, 16, dim))
        self.level_emb = nn.Embedding(self.levels, dim)
        self.film_q = nn.Embedding(self.levels, 2 * dim)
        self.film_h = nn.Embedding(self.levels, 2 * 64)
        el = nn.TransformerEncoderLayer(dim, 8, 4 * dim, 0.0, batch_first=True, norm_first=True)
        self.tr_enc = nn.TransformerEncoder(el, enc_layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.zeros(1, 256, dim))
        dl = nn.TransformerDecoderLayer(dim, 8, 4 * dim, 0.0, batch_first=True, norm_first=True)
        self.tr_dec = nn.TransformerDecoder(dl, dec_layers, norm=nn.LayerNorm(dim))
        self.dec = nn.Sequential(up(dim, 128, norm_kind), up(128, 64, norm_kind))
        self.final = nn.Sequential(cbr(64, 32, 1, norm_kind), nn.Conv2d(32, 1, 3, 1, 1))
        for p in [self.pos_img, self.pos_spec, self.queries] + ([self.pos_k] if use_ktok else []):
            nn.init.trunc_normal_(p, std=0.02)
        nn.init.normal_(self.level_emb.weight, std=0.02)
        nn.init.zeros_(self.film_q.weight); nn.init.zeros_(self.film_h.weight)
        nn.init.zeros_(self.final[1].weight); nn.init.zeros_(self.final[1].bias)      # refinement starts as "copy the prior"
        if head == "refine":
            # full-resolution refinement head: the decoder works on a 64 x 64 grid, which cannot draw a thin path on a 113 x 113 canvas.
            # Here the resized decoder features AND the prior kernel are processed by residual blocks AT the canvas resolution.
            self.refine = nn.Sequential(cbr(65, 64, 1, norm_kind), Res(64, 64, 1, norm_kind), Res(64, 64, 1, norm_kind), nn.Conv2d(64, 1, 3, 1, 1))
            nn.init.zeros_(self.refine[3].weight); nn.init.zeros_(self.refine[3].bias)

    def forward(self, b, init, level, has_prior):
        """b: (B, n, 1, H, W) n crops of the same image; init: (B,1,C_level,C_level) prior kernel; level: int (0 = finest)."""
        B, n, _, H, W = b.shape
        assert H % 16 == 0 and W % 16 == 0
        x = b.reshape(B * n, 1, H, W)
        xh = None
        inp = grad_maps(x)
        if self.use_wiener:
            kp = init.repeat_interleave(n, 0)
            xh = (wiener(x, kp, self.eps) if self.latent == "wiener" else tv_admm(x, kp, **self.admm)).clamp(-0.25, 1.25) if has_prior else x
            inp = torch.cat([inp, grad_maps(xh)], 1)
        spec = log_spectrum(inp)
        if self.use_ac:
            spec = torch.cat([spec, acorr_maps(x)] + ([acorr_maps(xh)] if self.use_wiener else []), 1)
        h, w = H // 16, W // 16
        t = (self.enc_img(inp).flatten(2).transpose(1, 2) + pos_for(self.pos_img, h, w)).reshape(B, n * h * w, self.dim)
        s = (self.enc_spec(spec).flatten(2).transpose(1, 2) + pos_for(self.pos_spec, h, w)).reshape(B, n * h * w, self.dim)
        lt = torch.full((B,), level, device=b.device, dtype=torch.long)
        toks = [t, s]
        if self.use_ktok: toks.append(self.kenc(init) + self.pos_k + self.level_emb(lt)[:, None])
        mem = self.tr_enc(torch.cat(toks, 1))
        g, bt = self.film_q(lt).chunk(2, 1)
        q = self.tr_dec(self.queries.expand(B, -1, -1) * (1 + g[:, None]) + bt[:, None], mem)
        f = q.transpose(1, 2).reshape(B, self.dim, 16, 16)
        y = self.dec(f)
        g2, b2 = self.film_h(lt).chunk(2, 1)
        y = y * (1 + g2[:, :, None, None]) + b2[:, :, None, None]
        C = self.canvases[level]
        y = F.interpolate(y, size=(C, C), mode="bilinear", align_corners=False)
        if self.head_kind == "refine":
            pm = (init / (init.amax((2, 3), keepdim=True) + 1e-8)).sqrt() if has_prior else torch.zeros(B, 1, C, C, device=y.device, dtype=y.dtype)
            logits = self.refine(torch.cat([y, pm.to(y.dtype)], 1)).float()
        else:
            logits = self.final(y).float()
        if has_prior: logits = logits + torch.log(init.float() + self.prior_eps)
        return torch.softmax(logits.flatten(1), 1).view(B, 1, C, C)


def warm_start(model, path):
    """Copy every tensor of a single-scale (v3) checkpoint that fits (shapes equal); stems with fewer input channels are
    zero-padded; the output head is NOT copied (it predicts a residual here)."""
    sd, own, n = torch.load(path, map_location="cpu"), model.state_dict(), 0
    for k, v in sd.items():
        if k not in own or k.startswith("final."): continue
        if own[k].shape == v.shape: own[k] = v; n += 1
        elif v.dim() == 4 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1] and own[k].shape[2:] == v.shape[2:]:
            z = torch.zeros_like(own[k]); z[:, :v.shape[1]] = v; own[k] = z; n += 1
    model.load_state_dict(own)
    return n, len(own)
