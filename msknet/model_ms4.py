"""MS-KNet v2 ("ms4"): redesign that targets the four causes of the blurry full-resolution kernel.

  cause 1  output resolution: the old decoder drew the kernel on a 64 x 64 grid that was stretched to 113 x 113.
           NEW: the decoder goes 16 -> 32 -> 64 -> 128 (three up-blocks); the kernel grid of level j is the 128 >> j map (average-pooled) CROPPED
           (not resized) to the canvas, and a refinement head of residual blocks works AT canvas resolution.
  cause 2  regression to the mean / too little sharp evidence: the head receives PHYSICS MAPS laid out like the kernel (FFT, no learning):
           gradient autocorrelation of b and of the latent x^, K_est = sum_c conj(F grad x^_c) F grad b_c / (sum_c |F grad x^_c|^2 + gamma)
           (the classical kernel-update step, summed over ALL crops: the normal equations of several images), and G = sum_c xcorr(residual_c, x^_c)
           (= the gradient of the re-blur error w.r.t. the kernel). These maps carry fine, thin-path evidence directly at output resolution.
  cause 3  the residual form kept the support of a wrong prior: logits = head(...) + beta * log(prior + eps) with a LEARNED trust gate beta in (0,1)
           predicted from the decoder (initialised at ~0.98 = "copy the prior"); a wrong prior can be switched off and re-written.
  cause 4  little evidence at level 0: more crops (default 2/2/3) and the crop-summed physics maps.
Everything else (streams, transformer, queries, FiLM, GroupNorm, cascade) is inherited from MSNet2, so its weights can be loaded."""
import torch, torch.nn as nn, torch.nn.functional as F
from model_ms2 import MSNet2, cbr, Res, up, log_spectrum, acorr_maps, grad_maps, pos_for
from fftconv import blur_fft, wiener
from tvadmm import tv_admm


# --------------------------------------------------------------------------------------- physics maps on the kernel (lag) grid
def _grads(x):
    return torch.cat([F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0)), F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))], 1)


def _crop_lags(a, K):
    a = torch.fft.fftshift(a, dim=(-2, -1)); H, W = a.shape[-2:]; r = K // 2
    return a[..., H // 2 - r:H // 2 + r + 1, W // 2 - r:W // 2 + r + 1]


def _ssqrt(x): return torch.sign(x) * x.abs().sqrt()


@torch.no_grad()
def lag_maps_mc(x, xh, kp, B, n, gamma=1e-2):
    """x, xh: blurry crops and latent crops (B*n,1,H,W); kp: prior kernel per crop (B*n,1,K,K).  Returns (B,6,K,K):
    [autocorr of grad b (2), autocorr of grad x^ (2), K_est (1), G (1)], crops combined by averaging / summing the normal equations."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, xh, kp = x.float(), xh.float(), kp.float()
        BN, _, H, W = x.shape; K = kp.shape[-1]; c = K // 2
        win = torch.hann_window(H, periodic=False, device=x.device)[:, None] * torch.hann_window(W, periodic=False, device=x.device)[None, :]
        zero = lambda a: a[..., c:c + 1, c:c + 1]

        def spec(u):
            g = _grads(u); g = (g - g.mean((2, 3), keepdim=True)) * win
            return torch.fft.rfft2(g)                                              # (BN,2,Hf,Wf)

        def autoc(Fu):
            A = _crop_lags(torch.fft.irfft2(Fu.abs() ** 2, s=(H, W)), K).view(B, n, 2, K, K).mean(1)
            return _ssqrt(A / (zero(A) + 1e-8))

        Fb, Fx = spec(x), spec(xh)
        Fb5, Fx5 = Fb.view(B, n, 2, *Fb.shape[-2:]), Fx.view(B, n, 2, *Fx.shape[-2:])
        num = (torch.conj(Fx5) * Fb5).sum((1, 2)); den = (Fx5.abs() ** 2).sum((1, 2)); den = den + gamma * den.mean((1, 2), keepdim=True)
        Ke = _crop_lags(torch.fft.irfft2(num / den, s=(H, W))[:, None], K).clamp(min=0)
        Ke = (Ke / (Ke.amax((2, 3), keepdim=True) + 1e-8)).sqrt()
        r = (blur_fft(xh, kp) - x) * win
        xc = (xh - xh.mean((2, 3), keepdim=True)) * win
        G = _crop_lags(torch.fft.irfft2(torch.fft.rfft2(r) * torch.conj(torch.fft.rfft2(xc)), s=(H, W)), K).view(B, n, 1, K, K).sum(1)
        G = _ssqrt(G / (G.abs().amax((2, 3), keepdim=True) + 1e-8))
        return torch.cat([autoc(Fb), autoc(Fx), Ke, G], 1)


class MSNet4(MSNet2):
    def __init__(self, canvases, dim=256, enc_layers=3, dec_layers=3, use_wiener=True, use_ac=True, use_ktok=True, norm_kind="gn",
                 eps=1e-2, prior_eps=1e-4, latent="wiener", admm_mu=0.003, admm_gamma=0.05, admm_iters=8, admm_border=None,
                 head="hr", lag_gamma=1e-2, use_lag=True, use_gate=True):
        super().__init__(canvases, dim, enc_layers, dec_layers, use_wiener, use_ac, use_ktok, norm_kind, eps, prior_eps,
                         latent, admm_mu, admm_gamma, admm_iters, admm_border, "plain")
        nk = norm_kind
        del self.final                                                              # old 64 x 64 -> canvas head
        self.head_kind, self.lag_gamma, self.use_lag, self.use_gate = "hr", lag_gamma, use_lag, use_gate
        self.dec = nn.Sequential(up(dim, 128, nk), up(128, 64, nk), up(64, 32, nk))   # 16 -> 32 -> 64 -> 128 (dec.0 / dec.1 keep the old names)
        self.film_h = nn.Embedding(self.levels, 2 * 32); nn.init.zeros_(self.film_h.weight)
        self.refine = nn.Sequential(cbr(32 + 6 + 1 + 2, 64, 1, nk), Res(64, 64, 1, nk), Res(64, 64, 1, nk), nn.Conv2d(64, 1, 3, 1, 1))
        nn.init.zeros_(self.refine[3].weight); nn.init.zeros_(self.refine[3].bias)
        self.gate = nn.Linear(dim, 1); nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, 4.0)     # trust in the prior ~ 0.98
        for j, C in enumerate(self.canvases):
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, C), torch.linspace(-1, 1, C), indexing="ij")
            self.register_buffer(f"coords{j}", torch.stack([yy, xx])[None], persistent=False)

    def forward(self, b, init, level, has_prior):
        """b: (B, n, 1, H, W) n crops of the same image; init: (B,1,C_level,C_level) prior kernel; level: int (0 = finest)."""
        B, n, _, H, W = b.shape
        assert H % 16 == 0 and W % 16 == 0
        x = b.reshape(B * n, 1, H, W)
        kp = init.repeat_interleave(n, 0)
        xh = x
        inp = grad_maps(x)
        if self.use_wiener:
            if has_prior: xh = (wiener(x, kp, self.eps) if self.latent == "wiener" else tv_admm(x, kp, **self.admm)).clamp(-0.25, 1.25)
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
        y = self.dec(q.transpose(1, 2).reshape(B, self.dim, 16, 16))                 # (B,32,128,128)
        g2, b2 = self.film_h(lt).chunk(2, 1)
        y = y * (1 + g2[:, :, None, None]) + b2[:, :, None, None]
        C = self.canvases[level]
        if level > 0: y = F.avg_pool2d(y, 2 ** level)                                # grid 128 >> level
        o = (y.shape[-1] - C) // 2
        y = y[:, :, o:o + C, o:o + C]                                                # crop, do not resize
        lm = lag_maps_mc(x, xh, kp, B, n, self.lag_gamma) if self.use_lag else torch.zeros(B, 6, C, C, device=y.device)   # physics maps on the kernel grid (ablation: zeros)
        pm = (init / (init.amax((2, 3), keepdim=True) + 1e-8)).sqrt() if has_prior else torch.zeros(B, 1, C, C, device=y.device, dtype=init.dtype)
        co = getattr(self, f"coords{level}").expand(B, -1, -1, -1)
        logits = self.refine(torch.cat([y, lm.to(y.dtype), pm.to(y.dtype), co.to(y.dtype)], 1)).float()
        if has_prior:
            beta = torch.sigmoid(self.gate(q.mean(1)).float()) if self.use_gate else torch.ones(B, 1, device=y.device)   # learned trust in the prior, (B,1) (ablation: 1)
            logits = logits + beta[:, :, None, None] * torch.log(init.float() + self.prior_eps)
        return torch.softmax(logits.flatten(1), 1).view(B, 1, C, C)


def load_matching(model, path):
    """Load every tensor of a checkpoint whose name AND shape match (the other tensors keep their initial values)."""
    sd, own, n = torch.load(path, map_location="cpu"), model.state_dict(), 0
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape: own[k] = v; n += 1
    model.load_state_dict(own)
    return n, len(own)
