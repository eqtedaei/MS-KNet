"""FFT convolution on the GPU (float32): blurring and Wiener deconvolution with an (odd) kernel canvas.
The kernel centre (index K//2) is the origin; image borders are handled by reflect padding of K//2 pixels,
so blur_fft(x, k) equals the true convolution used in data synthesis of the single-scale project."""
import torch, torch.nn.functional as F


def _otf(k, H, W):
    B, _, K, _ = k.shape
    z = k.new_zeros(B, 1, H, W)
    z[..., :K, :K] = k
    z = torch.roll(z, (-(K // 2), -(K // 2)), (2, 3))
    return torch.fft.rfft2(z)


def blur_fft(img, k):
    """img (B,1,H,W), k (B,1,K,K) -> (B,1,H,W). Differentiable w.r.t. both."""
    with torch.autocast(device_type=img.device.type, enabled=False):
        img, k = img.float(), k.float()
        P, (H, W) = k.shape[-1] // 2, img.shape[-2:]
        xp = F.pad(img, (P,) * 4, mode="reflect"); Hp, Wp = xp.shape[-2:]
        y = torch.fft.irfft2(torch.fft.rfft2(xp) * _otf(k, Hp, Wp), s=(Hp, Wp))
        return y[..., P:P + H, P:P + W]


@torch.no_grad()
def wiener(img, k, eps=1e-2):
    """Wiener deconvolution of img (B,1,H,W) with kernel k (B,1,K,K). A delta kernel returns ~img."""
    with torch.autocast(device_type=img.device.type, enabled=False):
        img, k = img.float(), k.float()
        P, (H, W) = k.shape[-1] // 2, img.shape[-2:]
        xp = F.pad(img, (P,) * 4, mode="reflect"); Hp, Wp = xp.shape[-2:]
        Kf = _otf(k, Hp, Wp)
        x = torch.fft.irfft2(torch.conj(Kf) * torch.fft.rfft2(xp) / (Kf.abs() ** 2 + eps), s=(Hp, Wp))
        return x[..., P:P + H, P:P + W]
