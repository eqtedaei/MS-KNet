"""Non-blind deconvolution = python port of the MATLAB code
  Deconvolution_FHLP.m  (wrapper)      -> deconvolution_fhlp()
  fast_deconv.m + solve_image.m        -> fast_deconv(), solve_image()
  D. Krishnan, R. Fergus, "Fast Image Deconvolution using Hyper-Laplacian Priors", NIPS 2009.
plus shift-compensated PSNR / SSIM used by test_benchmarks.py.

Notes on fidelity
 * fast_deconv / solve_image / psf2otf / the wrapper are line-by-line ports (same continuation schedule
   beta = 1, x2*sqrt(2) ... while beta < 2^8, one inner iteration, same circular gradients, same LUT
   (range 10, step 1e-4, linear interpolation, alpha = 1/2 solved with the cubic root formula)).
 * edgetaper is a MATLAB Image Processing Toolbox function whose source was not provided; it is re-implemented
   from its documented behaviour (blend of the image and its circularly blurred version, weights from the
   autocorrelation of the PSF projections). It only changes the border band of the padded image.
   Use tools/matlab_check.m + tools/compare_with_matlab.py to measure the difference on your machine."""
import numpy as np

try:                                   # scipy's FFT is faster and can use several threads
    import scipy.fft as _sfft

    def fft2(x): return _sfft.fft2(x, workers=-1)

    def ifft2(x): return _sfft.ifft2(x, workers=-1)
except Exception:                      # pragma: no cover
    fft2, ifft2 = np.fft.fft2, np.fft.ifft2


# ----------------------------------------------------------------------------- MATLAB helpers
def psf2otf(psf, shape):
    """MATLAB psf2otf: zero-pad to `shape`, circularly shift the centre to (0,0), 2-D FFT."""
    psf = np.asarray(psf, dtype=np.float64)
    if psf.ndim == 1:
        psf = psf[:, None]
    out = np.zeros(shape, np.float64)
    out[:psf.shape[0], :psf.shape[1]] = psf
    out = np.roll(out, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), (0, 1))
    return fft2(out)


def edgetaper(img, psf):
    """Re-implementation of MATLAB edgetaper (see module docstring)."""
    H, W = img.shape
    psf = psf / psf.sum()
    if psf.shape[0] > H / 2 or psf.shape[1] > W / 2 or psf.size == 1:
        return img
    alphas = []
    for dim, N in ((0, H), (1, W)):
        proj = psf.sum(axis=1 - dim)                                   # 1-D projection of the PSF
        z = np.real(np.fft.ifft(np.abs(np.fft.fft(proj, N)) ** 2))     # circular autocorrelation
        alphas.append(1.0 - z / z.max())
    alpha = np.outer(alphas[0], alphas[1])                             # 1 inside, ->0 at the borders
    blurred = np.real(ifft2(fft2(img) * psf2otf(psf, img.shape)))
    return alpha * img + (1.0 - alpha) * blurred


# ----------------------------------------------------------------------------- solve_image.m
_RANGE, _STEP = 10.0, 0.0001
_XX = np.arange(-_RANGE, _RANGE + _STEP / 2, _STEP)
_LUT = {}


def _compute_w1(v, beta):
    return np.maximum(np.abs(v) - 1.0 / beta, 0) * np.sign(v)


def _compute_w12(v, beta):
    """alpha = 1/2: roots of a cubic (port of compute_w12)."""
    eps = 1e-6
    m = np.ones_like(v) * (-0.25 / beta ** 2) * np.sign(v)
    t1 = (2.0 / 3.0) * v
    v2 = v * v
    v3 = v2 * v
    with np.errstate(all="ignore"):
        arg = (-27 * m - 2 * v3 + (3 * np.sqrt(3)) * np.sqrt((27 * m ** 2 + 4 * m * v3).astype(complex)))
        t2 = np.exp(np.log(arg) / 3)
        t3 = v2 / t2
        s3 = np.sqrt(3)
        roots = np.stack([
            t1 + (2 ** (1 / 3)) / 3 * t3 + (t2 / (3 * 2 ** (1 / 3))),
            t1 - ((1 + 1j * s3) / (3 * 2 ** (2 / 3))) * t3 - ((1 - 1j * s3) / (6 * 2 ** (1 / 3))) * t2,
            t1 - ((1 - 1j * s3) / (3 * 2 ** (2 / 3))) * t3 - ((1 + 1j * s3) / (6 * 2 ** (1 / 3))) * t2])
        roots[np.isnan(roots) | np.isinf(roots)] = 0                    # catch the 0/0 case
        sv = np.sign(v)[None]
        rsv = roots.real * sv
        av = np.abs(v)[None]
        ok = (np.abs(roots.imag) < eps) & (rsv > 2 * av / 3) & (rsv < av)
        w = np.max(np.where(ok, rsv, 0.0), axis=0) * np.sign(v)
    return w


def _newton_w(v, beta, alpha):
    x = v.copy()
    with np.errstate(all="ignore"):
        for _ in range(4):
            fd = alpha * np.sign(x) * np.abs(x) ** (alpha - 1) + beta * (x - v)
            fdd = alpha * (alpha - 1) * np.abs(x) ** (alpha - 2) + beta
            x = x - fd / fdd
        x[np.isnan(x)] = 0
        z = beta / 2 * v ** 2
        f = np.abs(x) ** alpha + beta / 2 * (x - v) ** 2
    return (f < z) * x


def _compute_w(v, beta, alpha):
    if abs(alpha - 1) < 1e-9: return _compute_w1(v, beta)
    if abs(alpha - 1 / 2) < 1e-9: return _compute_w12(v, beta)
    return _newton_w(v, beta, alpha)        # (the MATLAB code has a closed form for alpha = 2/3 as well)


def solve_image(v, beta, alpha):
    """min |w|^alpha + beta/2 (w - v)^2 element-wise, through a look-up table with linear interpolation/extrapolation."""
    key = (float(beta), float(alpha))
    if key not in _LUT:
        _LUT[key] = _compute_w(_XX, beta, alpha)
    lut = _LUT[key]
    out = np.interp(v, _XX, lut)
    lo, hi = v < _XX[0], v > _XX[-1]
    if lo.any(): out[lo] = lut[0] + (v[lo] - _XX[0]) * (lut[1] - lut[0]) / _STEP
    if hi.any(): out[hi] = lut[-1] + (v[hi] - _XX[-1]) * (lut[-1] - lut[-2]) / _STEP
    return out


# ----------------------------------------------------------------------------- fast_deconv.m
def fast_deconv(yin, k, lam, alpha):
    beta, beta_rate, beta_max, mit_inn = 1.0, 2 * np.sqrt(2), 2.0 ** 8, 1
    yout = yin.copy()
    if k.shape[0] % 2 != 1 or k.shape[1] % 2 != 1:
        raise ValueError("blur kernel k must be odd-sized")
    otfk = psf2otf(k, yin.shape)
    nomin1 = np.conj(otfk) * fft2(yin)
    denom1 = np.abs(otfk) ** 2
    denom2 = np.abs(psf2otf(np.array([[1.0, -1.0]]), yin.shape)) ** 2 + np.abs(psf2otf(np.array([[1.0], [-1.0]]), yin.shape)) ** 2
    dx = lambda a: np.roll(a, -1, 1) - a          # [diff(a,1,2), a(:,1) - a(:,n)]
    dy = lambda a: np.roll(a, -1, 0) - a          # [diff(a,1,1); a(1,:) - a(m,:)]
    youtx, youty = dx(yout), dy(yout)
    while beta < beta_max:
        gamma = beta / lam
        denom = denom1 + gamma * denom2
        for _ in range(mit_inn):
            wx = solve_image(youtx, beta, alpha)
            wy = solve_image(youty, beta, alpha)
            wxx = (np.roll(wx, 1, 1) - wx) + (np.roll(wy, 1, 0) - wy)     # transpose of the gradient operators
            yout = np.real(ifft2((nomin1 + gamma * fft2(wxx)) / denom))
            youtx, youty = dx(yout), dy(yout)
        beta *= beta_rate
    return yout


# ----------------------------------------------------------------------------- Deconvolution_FHLP.m
def deconvolution_fhlp(y, kernel, lam=2e3, alpha=0.5):
    """y: (H,W) float image (0..1); kernel: odd-sized 2-D array. Returns the deblurred image (not clipped)."""
    kernel = np.array(kernel, dtype=np.float64)
    kernel[kernel == 0] = 1e-10
    kernel = kernel / kernel.sum()
    ks = (kernel.shape[0] - 1) // 2
    y = np.pad(np.asarray(y, dtype=np.float64), ks, mode="edge")     # padarray(..., 'replicate')
    for _ in range(4):
        y = edgetaper(y, kernel)
    x = fast_deconv(y, kernel, lam, alpha)
    return x[ks:-ks, ks:-ks] if ks > 0 else x


def deconv_image(img, kernel, lam=2e3, alpha=0.5, clip=True):
    """Gray (H,W) or colour (H,W,C) image; every channel is deblurred separately with the same kernel."""
    if img.ndim == 2:
        x = deconvolution_fhlp(img, kernel, lam, alpha)
    else:
        x = np.stack([deconvolution_fhlp(img[..., c], kernel, lam, alpha) for c in range(img.shape[2])], 2)
    return np.clip(x, 0, 1) if clip else x


# ----------------------------------------------------------------------------- metrics
def center_crop(x, h, w):
    H, W = x.shape[:2]
    y0, x0 = (H - h) // 2, (W - w) // 2
    return x[y0:y0 + h, x0:x0 + w]


def _gray(x):
    return x if x.ndim == 2 else x.mean(2)


def best_shift(est, ref, max_shift=10):
    """Integer shift (sy, sx) such that np.roll(est, (sy, sx), (0, 1)) best matches ref (cross-correlation peak)."""
    a, b = _gray(est), _gray(ref)
    a, b = a - a.mean(), b - b.mean()
    H, W = a.shape
    c = np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    iy, ix = np.arange(H), np.arange(W)
    ok = ((iy <= max_shift) | (iy >= H - max_shift))[:, None] & ((ix <= max_shift) | (ix >= W - max_shift))[None, :]
    i = np.argmax(np.where(ok, c, -np.inf))
    return divmod(int(i), W)


def psnr_ssim_shift(est, ref, max_shift=10, border=45):
    """Shift-compensated PSNR (dB) and SSIM of est against ref; both float in [0,1]."""
    h, w = min(est.shape[0], ref.shape[0]), min(est.shape[1], ref.shape[1])
    est, ref = center_crop(est, h, w), center_crop(ref, h, w)
    sy, sx = best_shift(est, ref, max_shift)
    est = np.roll(est, (sy, sx), (0, 1))
    b = min(border, h // 6, w // 6)
    e, r = est[b:h - b, b:w - b], ref[b:h - b, b:w - b]
    psnr = 10 * np.log10(1.0 / max(float(np.mean((e - r) ** 2)), 1e-12))
    try:
        from skimage.metrics import structural_similarity
        ssim = float(structural_similarity(e, r, data_range=1.0, channel_axis=2 if e.ndim == 3 else None))
    except Exception:
        ssim = float("nan")
    return psnr, ssim
