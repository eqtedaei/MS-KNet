import cv2, numpy as np


def read_img(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(path)
    if im.ndim == 3 and im.shape[2] == 4: im = im[..., :3]
    return im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0 if im.dtype == np.uint8 else 1.0)


def to_gray(im): return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
def match_channels(a, b): return (to_gray(a), to_gray(b)) if a.ndim != b.ndim else (a, b)


def u8(x):
    x = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x


def rh(x, h=256): return cv2.resize(x, (max(1, int(round(x.shape[1] * h / x.shape[0]))), h))


def kvis(k, s=256):
    k = (k / (k.max() + 1e-12)) ** 0.5
    return cv2.cvtColor(cv2.resize((k * 255).astype(np.uint8), (s, s), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def lab(p, t):
    p = p.copy(); cv2.rectangle(p, (0, 0), (p.shape[1], 18), (255,) * 3 if p.ndim == 3 else 255, -1)
    cv2.putText(p, t, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,) * 3 if p.ndim == 3 else 0, 1, cv2.LINE_AA); return p


def select_crops(g, n, S):
    """n crops (S x S) of the gray image with the largest gradient energy, at most ~50 % overlapping. Returns a list of arrays."""
    h, w = g.shape
    if (h - S < S // 4 and w - S < S // 4) or n <= 1:           # no room for separate crops
        y = max(0, (h - S) // 2); x = max(0, (w - S) // 2); return [g[y:y + S, x:x + S]]
    gy, gx = np.gradient(g.astype(np.float32)); e = np.sqrt(gx ** 2 + gy ** 2)
    I = cv2.integral(e)
    step = max(8, S // 8)
    ys = np.unique(np.append(np.arange(0, h - S + 1, step), h - S)); xs = np.unique(np.append(np.arange(0, w - S + 1, step), w - S))
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    sc = I[Y + S, X + S] - I[Y, X + S] - I[Y + S, X] + I[Y, X]
    order = np.dstack(np.unravel_index(np.argsort(-sc, axis=None), sc.shape))[0]
    picked = []
    for iy, ix in order:
        y, x = int(ys[iy]), int(xs[ix])
        if all(abs(y - y0) >= S // 2 or abs(x - x0) >= S // 2 for y0, x0 in picked): picked.append((y, x))
        if len(picked) == n: break
    for iy, ix in order:                                     # fill up if the image is too small for n separate crops
        if len(picked) == n: break
        p = (int(ys[iy]), int(xs[ix]))
        if p not in picked: picked.append(p)
    return [g[y:y + S, x:x + S] for y, x in picked]


def usable_levels(shape, max_levels, min_crop):
    n = 1
    for j in range(1, max_levels):
        if min(round(shape[0] / 2 ** j), round(shape[1] / 2 ** j)) // 16 * 16 >= min_crop: n += 1
        else: break
    return n


def clean_kernel(k, rel=0.03, comp=0.15):
    """Remove haze: zero everything below rel * max, drop isolated components with < comp of the main component's mass, renormalise."""
    from scipy import ndimage
    k = np.where(k >= rel * k.max(), k, 0)
    lab, n = ndimage.label(k > 0, structure=np.ones((3, 3)))
    if n > 1:
        mass = np.array(ndimage.sum(k, lab, range(1, n + 1)))
        k = np.where(np.isin(lab, [i + 1 for i, m in enumerate(mass) if m >= comp * mass.max()]), k, 0)
    return k / k.sum()


def best_shift(a, ref, max_shift=15):
    """Integer circular shift (dy, dx), |d| <= max_shift, that maximises the correlation of roll(a) with ref."""
    c = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(ref), s=a.shape)
    S = a.shape[0]; idx = np.arange(S); ok = (idx <= max_shift) | (idx >= S - max_shift)
    c = np.where(ok[:, None] & ok[None, :], c, -np.inf)
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    return (dy - S if dy > S // 2 else dy), (dx - S if dx > S // 2 else dx)


def fuse_kernels(ks, mode="median", max_shift=15):
    """Align kernels (list of equal-size 2-D arrays) to the first one by cross-correlation and combine them (mean / median), renormalised."""
    ref = ks[0]; al = [ref]
    for k in ks[1:]:
        dy, dx = best_shift(k, ref, max_shift); al.append(np.roll(k, (dy, dx), (0, 1)))
    f = np.mean(al, 0) if mode == "mean" else np.median(al, 0)
    f = np.clip(f, 0, None)
    return f / f.sum()
