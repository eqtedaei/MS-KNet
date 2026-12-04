"""Batched GPU/CPU port of Deblur_L1_frequency_ADMM.m (TV-L1 prior on the gradients, L2 data term, ADMM in the Fourier domain).

Same algorithm as the MATLAB code (checked against a line-by-line NumPy port in selftest.py), with these deliberate differences:
  * origin-centred filters (all filters of the MATLAB code are shifted by the same amount, so the phases cancel; verified numerically),
  * a small replicate border (default K//2) and NO edgetaper: fast, and only ~0.1-0.4 dB worse as a latent image estimate,
  * float32, batched over images with per-image kernels, no gradient (used for network inputs).
b: (B,1,H,W) blurry image in [0,1]; k: (B,1,K,K) kernel (K odd). Returns the latent image (B,1,H,W), not clamped."""
import torch, torch.nn.functional as F


def _otf(f, P):
    z = f.new_zeros(*f.shape[:2], *P)
    z[..., :f.shape[-2], :f.shape[-1]] = f
    return torch.fft.rfft2(torch.roll(z, (-(f.shape[-2] // 2), -(f.shape[-1] // 2)), (2, 3)))


def _soft(t, thr): return torch.sign(t) * torch.clamp(t.abs() - thr, min=0)


@torch.no_grad()
def tv_admm(b, k, mu=0.003, gamma=0.05, iters=8, border=None):
    with torch.autocast(device_type=b.device.type, enabled=False):
        b, k = b.float(), k.float()
        k = k + 1e-6; k = k / k.sum((2, 3), keepdim=True)                       # as in the MATLAB code
        K = k.shape[-1]; bd = K // 2 if border is None else int(border)
        xp = F.pad(b, (bd,) * 4, mode="replicate"); Hp, Wp = xp.shape[-2:]
        P = (Hp + 2 * K - 2, Wp + 2 * K - 2)                                    # = S + I - 1 with S = 2K - 1
        Kf = _otf(k, P)
        dw = _otf(torch.tensor([[[[1.0, -1.0, 0.0]]]], device=b.device), P)     # forward differences (V), centre = middle tap
        dh = _otf(torch.tensor([[[[1.0], [-1.0], [0.0]]]], device=b.device), P)
        den = Kf.abs() ** 2 + gamma * (dw.abs() ** 2 + dh.abs() ** 2)
        Fb = torch.fft.rfft2(xp, s=P)
        zh = torch.zeros_like(xp); zw = zh.clone(); yh = zh.clone(); yw = zh.clone()
        thr = mu / gamma
        for _ in range(iters):
            num = torch.conj(Kf) * Fb + gamma * torch.conj(dh) * torch.fft.rfft2(zh + yh, s=P) + gamma * torch.conj(dw) * torch.fft.rfft2(zw + yw, s=P)
            x = torch.fft.irfft2(num / den, s=P)[..., :Hp, :Wp]
            Vh = torch.zeros_like(x); Vh[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
            Vw = torch.zeros_like(x); Vw[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
            zh, zw = _soft(Vh - yh, thr), _soft(Vw - yw, thr)
            yh, yw = yh - (Vh - zh), yw - (Vw - zw)
        return x[..., bd:Hp - bd, bd:Wp - bd]
