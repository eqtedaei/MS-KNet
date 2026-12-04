"""Random blur-kernel generators. All kernels live on a fixed CANVAS x CANVAS grid
(odd size, so the center pixel is well defined), are >= 0 and sum to 1."""
import numpy as np, cv2

CANVAS = 85


def _normalize(k):
    k = np.clip(k, 0, None)
    s = k.sum()
    if s < 1e-8:                       # degenerate -> delta
        k = np.zeros_like(k); k[k.shape[0] // 2, k.shape[1] // 2] = 1; return k
    return (k / s).astype(np.float32)


def camera_shake(rng, canvas=CANVAS, min_len=9, max_len=65):
    n_pts = rng.integers(6, 30)
    length = rng.integers(min_len, max_len + 1)
    v = rng.standard_normal(2)
    inertia = rng.uniform(0.6, 0.95)
    pos = np.zeros((n_pts, 2))
    for t in range(1, n_pts):
        v = inertia * v + 0.6 * rng.standard_normal(2)   # inertia + jitter
        pos[t] = pos[t - 1] + v
    pos -= pos.mean(0)
    pos *= length / (np.abs(pos).max() * 2 + 1e-8)       # fit target extent
    t, tt = np.linspace(0, 1, n_pts), np.linspace(0, 1, 1000)
    xs, ys = np.interp(tt, t, pos[:, 0]), np.interp(tt, t, pos[:, 1])
    w = rng.uniform(0.5, 1.5, 1000)                       # dwell-time weights
    c = canvas // 2
    k = np.zeros((canvas, canvas), np.float32)
    x0, y0 = np.floor(c + xs).astype(int), np.floor(c + ys).astype(int)
    dx, dy = c + xs - x0, c + ys - y0
    for ox, oy, ww in [(0, 0, (1 - dx) * (1 - dy)), (1, 0, dx * (1 - dy)),
                       (0, 1, (1 - dx) * dy), (1, 1, dx * dy)]:
        xi, yi = x0 + ox, y0 + oy
        m = (xi >= 0) & (xi < canvas) & (yi >= 0) & (yi < canvas)
        np.add.at(k, (yi[m], xi[m]), (w * ww)[m])
    if rng.random() > 0.4:                               # 40%: keep thin 1-px paths like real kernels
        k = cv2.GaussianBlur(k, (0, 0), rng.uniform(0.3, 0.8))
    return _normalize(k)


def gaussian(rng, canvas=CANVAS):
    s1, s2 = rng.uniform(0.8, 8.0, 2)
    th = rng.uniform(0, np.pi)
    c = canvas // 2
    y, x = np.mgrid[-c:c + 1, -c:c + 1].astype(np.float32)
    xr, yr = x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)
    return _normalize(np.exp(-0.5 * ((xr / s1) ** 2 + (yr / s2) ** 2)))


def disk(rng, canvas=CANVAS):
    r = rng.uniform(2.0, 20.0)
    c = canvas // 2
    y, x = np.mgrid[-c:c + 1, -c:c + 1].astype(np.float32)
    k = np.clip(r + 0.5 - np.sqrt(x ** 2 + y ** 2), 0, 1)    # anti-aliased edge
    return _normalize(k)


def linear_motion(rng, canvas=CANVAS):
    length = rng.uniform(5, 65)
    th = rng.uniform(0, np.pi)
    c = canvas // 2
    k = np.zeros((canvas, canvas), np.float32)
    p1 = (c + 0.5 * length * np.cos(th), c + 0.5 * length * np.sin(th))
    p2 = (c - 0.5 * length * np.cos(th), c - 0.5 * length * np.sin(th))
    cv2.line(k, (int(round(p1[0] * 16)), int(round(p1[1] * 16))),
             (int(round(p2[0] * 16)), int(round(p2[1] * 16))), 1.0,
             thickness=1, lineType=cv2.LINE_AA, shift=4)
    k = cv2.GaussianBlur(k, (0, 0), rng.uniform(0.3, 0.8))
    return _normalize(k)


def random_kernel(rng, canvas=CANVAS):
    """70% camera shake, 10% each gaussian / disk / linear."""
    u = rng.random()
    if u < 0.7: return camera_shake(rng, canvas)
    if u < 0.8: return gaussian(rng, canvas)
    if u < 0.9: return disk(rng, canvas)
    return linear_motion(rng, canvas)


def load_real_kernel(path, canvas=CANVAS):
    """Load a real kernel (e.g. Lai / Kohler, .png or .npy/.mat-extracted array),
    center it on the canvas by center of mass, normalize. For TEST use only."""
    if path.endswith(".npy"):
        k = np.load(path)
    elif path.endswith(".mat"):
        from scipy.io import loadmat
        d = loadmat(path)
        k = next(v for kk, v in d.items() if not kk.startswith("__") and np.ndim(v) == 2)
    else:
        k = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    k = _normalize(k.astype(np.float32))
    h, w = k.shape
    assert h <= canvas and w <= canvas, "kernel larger than canvas"
    out = np.zeros((canvas, canvas), np.float32)
    out[:h, :w] = k
    ys, xs = np.mgrid[:canvas, :canvas]
    cy, cx = (out * ys).sum(), (out * xs).sum()
    out = np.roll(out, (canvas // 2 - int(round(cy)), canvas // 2 - int(round(cx))), (0, 1))
    return _normalize(out)
