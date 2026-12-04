"""Pyramid helpers with a DIFFERENT kernel canvas per level: C_0 = c0 (odd), C_{j+1} = (C_j + 1) / 2, e.g. 113 -> 57 -> 29.
down2 / up2 map exactly between neighbouring canvases (no cropping / truncation). Kernels are kept centred by centre of mass."""
import numpy as np, torch, torch.nn.functional as F
from metrics import apply_shift


def canvas_sizes(c0, L):
    cs = [c0]
    for _ in range(L - 1):
        assert cs[-1] % 2 == 1, "canvas sizes must stay odd (use c0 = 4k+1 ... e.g. 113, 97, 129)"
        cs.append((cs[-1] + 1) // 2)
    return cs


def normalize(k):
    k = k.clamp(min=0)
    return k / k.flatten(1).sum(1).clamp(min=1e-12)[:, None, None, None]


def delta(B, K, device):
    k = torch.zeros(B, 1, K, K, device=device); k[..., K // 2, K // 2] = 1
    return k


def center_com(k):
    B, _, K, _ = k.shape
    ar = torch.arange(K, device=k.device, dtype=k.dtype)
    m = k / k.flatten(1).sum(1).clamp(min=1e-12)[:, None, None, None]
    cy = (m.sum(3) * ar).sum(2).flatten(); cx = (m.sum(2) * ar).sum(2).flatten()
    return apply_shift(k, torch.round(K // 2 - cy).long(), torch.round(K // 2 - cx).long())


def down2(k):
    """(B,1,K,K) -> (B,1,(K+1)/2,(K+1)/2): kernel of the half-resolution image (2x2 block sums)."""
    return center_com(normalize(F.avg_pool2d(F.pad(k, (0, 1, 0, 1)), 2)))


def up2(k):
    """(B,1,K,K) -> (B,1,2K-1,2K-1): kernel at the next finer level."""
    K = k.shape[-1]
    x = F.interpolate(k, scale_factor=2, mode="bilinear", align_corners=False)[..., :2 * K - 1, :2 * K - 1]
    return center_com(normalize(x))


def perturb(k, max_sigma=1.5, max_shift=2):
    B = k.shape[0]
    sig = float(torch.rand(()) * max_sigma)
    if sig > 0.2:
        r = int(3 * sig + 1)
        g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=k.device, dtype=k.dtype) / sig) ** 2); g = g / g.sum()
        k = F.conv2d(F.pad(k, (r, r, 0, 0)), g.view(1, 1, 1, -1))
        k = F.conv2d(F.pad(k, (0, 0, r, r)), g.view(1, 1, -1, 1))
    sy = torch.randint(-max_shift, max_shift + 1, (B,), device=k.device)
    sx = torch.randint(-max_shift, max_shift + 1, (B,), device=k.device)
    return normalize(apply_shift(k, sy, sx))


def border(C, j):
    """Pixels excluded at the image border when comparing a re-blurred image with the blurry one (kernel half-width)."""
    return C // 2 + (2 if j > 0 else 0)


FY = [0.5, 0.25, 0.75, 0.25, 0.75]
FX = [0.5, 0.25, 0.25, 0.75, 0.75]


def build_levels(b, s, k, L, sizes, ncrops, rng, fixed=False):
    """b, s: base-resolution blurry / sharp (B,1,N,N); k: centred full-res kernel (B,1,C0,C0).
    Level j image = 2^j-times downscaled base. Per level, n crops of size sizes[j] (random positions in training,
    a fixed grid when fixed=True). Returns [dict(b=(B,n,1,S,S), s=(B,n,1,S,S), k=(B,1,C_j,C_j)) for each level]."""
    out, bj, sj, kj = [], b, s, k
    for j in range(L):
        if j > 0: bj, sj, kj = F.avg_pool2d(bj, 2), F.avg_pool2d(sj, 2), down2(kj)
        N, S = bj.shape[-1], sizes[j]
        n = 1 if S >= N else ncrops[j]
        if S >= N: pos = [(0, 0)]
        elif fixed: pos = [(int(round(FY[c] * (N - S))), int(round(FX[c] * (N - S)))) for c in range(n)]
        else: pos = [(int(rng.integers(0, N - S + 1)), int(rng.integers(0, N - S + 1))) for _ in range(n)]
        cut = lambda x: torch.stack([x[..., y:y + S, x0:x0 + S] for (y, x0) in pos], 1)
        out.append(dict(b=cut(bj), s=cut(sj), k=kj))
    return out
