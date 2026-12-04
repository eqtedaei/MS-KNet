"""NumPy reference ports of Deblur_L1_frequency_ADMM.m
  deblur_literal : line-by-line port (filters placed exactly as in the MATLAB code, 1-based indices converted)
  deblur_centered: same algorithm with origin-centred filters (what the torch version uses); must give identical results."""
import numpy as np
from scipy.signal import convolve2d
import scipy.fft as sf
from deblur import edgetaper

fft2 = lambda x: sf.fft2(x, workers=-1); ifft2 = lambda x: sf.ifft2(x, workers=-1)


def copy_enlarge(I, hsize):
    s_h, s_w = hsize
    s_h += (s_h % 2 == 0); s_w += (s_w % 2 == 0)
    border = (s_h - 1, s_w - 1)
    h, w = I.shape
    I2 = np.concatenate([np.repeat(I[:, :1], border[1], 1), I, np.repeat(I[:, -1:], border[1], 1)], 1)
    I2 = np.concatenate([np.repeat(I2[:1], border[0], 0), I2, np.repeat(I2[-1:], border[0], 0)], 0)
    return I2, border


def _soft(t, thr): return np.sign(t) * np.maximum(np.abs(t) - thr, 0)


def _diffs(x):
    Vh = np.zeros_like(x); Vh[:-1, :] = x[1:, :] - x[:-1, :]
    Vw = np.zeros_like(x); Vw[:, :-1] = x[:, 1:] - x[:, :-1]
    return Vh, Vw


def deblur_literal(I, h, mu, gamma, max_it, border_mult=3, edge=True):
    h = h + 1e-6; h = h / h.sum()
    s_h, s_w = h.shape
    I_sym, border = copy_enlarge(I, (s_h * border_mult, s_w * border_mult))
    if edge: I_sym = edgetaper(I_sym, h)
    I_h, I_w = I_sym.shape
    B, Bt = h, np.rot90(h, 2)
    BtB = convolve2d(Bt, B, "full")
    S_h, S_w = 2 * s_h - 1, 2 * s_w - 1
    VtV_w = np.zeros((S_h, S_w)); VtV_w[s_h - 1, s_w - 3:s_w + 2] = [0, -1, 2, -1, 0]
    VtV_h = np.zeros((S_h, S_w)); VtV_h[s_h - 3:s_h + 2, s_w - 1] = [0, -1, 2, -1, 0]
    Bt_tmp = np.zeros((S_h, S_w)); a, b_ = (s_h - 1) // 2, (s_w - 1) // 2
    Bt_tmp[s_h - 1 - a:s_h + a, s_w - 1 - b_:s_w + b_] = Bt
    Vt_w = np.zeros((S_h, S_w)); Vt_w[s_h - 1, s_w - 2:s_w + 1] = [0, -1, 1]
    Vt_h = np.zeros((S_h, S_w)); Vt_h[s_h - 2:s_h + 1, s_w - 1] = [0, -1, 1]
    P = (S_h + I_h - 1, S_w + I_w - 1)
    emb = lambda a_: fft2(np.pad(a_, ((0, P[0] - a_.shape[0]), (0, P[1] - a_.shape[1]))))
    FBtB, FBt, FVtV_w, FVtV_h, Fb, FVt_w, FVt_h = emb(BtB), emb(Bt_tmp), emb(VtV_w), emb(VtV_h), emb(I_sym), emb(Vt_w), emb(Vt_h)
    z_h = np.zeros((I_h, I_w)); z_w = z_h.copy(); y_h = z_h.copy(); y_w = z_h.copy()
    for _ in range(max_it):
        Fz_h, Fz_w, Fy_h, Fy_w = emb(z_h), emb(z_w), emb(y_h), emb(y_w)
        x = ifft2((Fb * FBt + gamma * FVt_h * Fz_h + gamma * FVt_w * Fz_w + gamma * FVt_h * Fy_h + gamma * FVt_w * Fy_w)
                  / (FBtB + gamma * FVtV_w + gamma * FVtV_h))
        x = np.real(x[:I_h, :I_w])
        Vx_h, Vx_w = _diffs(x)
        z_h = _soft(Vx_h - y_h, mu / gamma); z_w = _soft(Vx_w - y_w, mu / gamma)
        y_h = y_h - (Vx_h - z_h); y_w = y_w - (Vx_w - z_w)
    return x[border[0]:I_h - border[0], border[1]:I_w - border[1]]


def deblur_centered(I, h, mu, gamma, max_it, border_mult=3, edge=True, border=None):
    h = h + 1e-6; h = h / h.sum()
    s_h, s_w = h.shape
    I_sym, border = copy_enlarge(I, (s_h * border_mult, s_w * border_mult) if border is None else (border + 1, border + 1))
    if edge: I_sym = edgetaper(I_sym, h)
    I_h, I_w = I_sym.shape
    P = (2 * s_h - 1 + I_h - 1, 2 * s_w - 1 + I_w - 1)
    def otf(f):
        z = np.zeros(P); z[:f.shape[0], :f.shape[1]] = f
        return fft2(np.roll(z, (-(f.shape[0] // 2), -(f.shape[1] // 2)), (0, 1)))
    K = otf(h); Kc = np.conj(K)
    D_w = otf(np.array([[1.0, -1.0, 0.0]])); D_h = otf(np.array([[1.0], [-1.0], [0.0]]))
    den = np.abs(K) ** 2 + gamma * (np.abs(D_w) ** 2 + np.abs(D_h) ** 2)
    pad = lambda a_: fft2(np.pad(a_, ((0, P[0] - I_h), (0, P[1] - I_w))))
    Fb = pad(I_sym)
    z_h = np.zeros((I_h, I_w)); z_w = z_h.copy(); y_h = z_h.copy(); y_w = z_h.copy()
    for _ in range(max_it):
        x = np.real(ifft2((Kc * Fb + gamma * np.conj(D_h) * pad(z_h + y_h) + gamma * np.conj(D_w) * pad(z_w + y_w)) / den))[:I_h, :I_w]
        Vx_h, Vx_w = _diffs(x)
        z_h = _soft(Vx_h - y_h, mu / gamma); z_w = _soft(Vx_w - y_w, mu / gamma)
        y_h = y_h - (Vx_h - z_h); y_w = y_w - (Vx_w - z_w)
    return x[border[0]:I_h - border[0], border[1]:I_w - border[1]]


def deconv_image_tv(img, kernel, mu=0.003, gamma=0.05, iters=30, border_mult=3):
    """Gray (H,W) or colour (H,W,C) image in [0,1]; every channel deblurred with the same kernel (MATLAB-faithful: 3K border + edgetaper)."""
    k = np.asarray(kernel, np.float64)
    if k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0: raise ValueError("kernel size must be odd")
    f = lambda ch: deblur_centered(ch.astype(np.float64), k, mu, gamma, iters, border_mult=border_mult, edge=True)
    x = f(img) if img.ndim == 2 else np.stack([f(img[..., c]) for c in range(img.shape[2])], 2)
    return np.clip(x, 0, 1)
