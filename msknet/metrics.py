import torch

from kernels import CANVAS

M = CANVAS // 2  # border (half kernel canvas) excluded when comparing re-blurred vs blurry images


def aligned_scores(pred, gt, max_shift=10):
    """Shift-invariant kernel scores (kernel position is ambiguous). pred, gt: (B,1,K,K).
    Returns (min-over-shifts MSE, max-over-shifts overlap). Overlap = sum(min(p, k)) in [0,1]:
    1 = identical kernels, 0 = no shared mass (an accuracy-like score)."""
    best_mse = best_ov = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            r = torch.roll(pred, (dy, dx), (2, 3))
            mse = ((r - gt) ** 2).flatten(1).mean(1)
            ov = torch.minimum(r, gt).flatten(1).sum(1)
            best_mse = mse if best_mse is None else torch.minimum(best_mse, mse)
            best_ov = ov if best_ov is None else torch.maximum(best_ov, ov)
    return best_mse, best_ov


def aligned_kernel_mse(pred, gt, max_shift=10):
    return aligned_scores(pred, gt, max_shift)[0]


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2)[..., M:-M, M:-M].flatten(1).mean(1) + 1e-10)


def align_shifts(pred, gt, max_shift=10):
    """Best circular shift (sy, sx) per sample such that roll(pred, (sy, sx)) best matches gt.
    Found from the cross-correlation peak (FFT); no gradient flows through the choice."""
    with torch.no_grad():
        B, _, K, _ = pred.shape
        c = torch.fft.irfft2(torch.conj(torch.fft.rfft2(pred.float())) * torch.fft.rfft2(gt.float()), s=(K, K))[:, 0]
        idx = torch.arange(K, device=pred.device)
        allowed = (idx <= max_shift) | (idx >= K - max_shift)
        c = c.masked_fill(~(allowed[:, None] & allowed[None, :]), float("-inf")).flatten(1)
        a = c.argmax(1)
        return a // K, a % K


def apply_shift(x, sy, sx):
    """Differentiable per-sample torch.roll of x (B,1,K,K) by (sy, sx)."""
    B, _, K, _ = x.shape
    ar = torch.arange(K, device=x.device)
    iy = (ar[None, :] - sy[:, None]) % K
    ix = (ar[None, :] - sx[:, None]) % K
    return x[torch.arange(B, device=x.device)[:, None, None], 0, iy[:, :, None], ix[:, None, :]].unsqueeze(1)


def kernel_similarity(pred, gt, max_shift=10):
    """Normalized cross-correlation (cosine form, no mean subtraction) at the best shift.
    Returns (KS per sample in [0,1], shift-aligned prediction)."""
    sy, sx = align_shifts(pred, gt, max_shift)
    pa = apply_shift(pred, sy, sx)
    ks = (pa * gt).flatten(1).sum(1) / (pa.flatten(1).norm(dim=1) * gt.flatten(1).norm(dim=1) + 1e-12)
    return ks, pa
