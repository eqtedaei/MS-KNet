"""Kernel generators on a larger canvas (default 113 x 113, kernels up to ~100 px extent)."""
import numpy as np, cv2
from kernels import camera_shake, gaussian, disk, _normalize, load_real_kernel   # noqa: F401  (load_real_kernel re-exported)


def linear_motion_len(rng, canvas, max_len):
    length = rng.uniform(5, max_len)
    th = rng.uniform(0, np.pi)
    c = canvas // 2
    k = np.zeros((canvas, canvas), np.float32)
    p1 = (c + 0.5 * length * np.cos(th), c + 0.5 * length * np.sin(th))
    p2 = (c - 0.5 * length * np.cos(th), c - 0.5 * length * np.sin(th))
    cv2.line(k, (int(round(p1[0] * 16)), int(round(p1[1] * 16))), (int(round(p2[0] * 16)), int(round(p2[1] * 16))), 1.0,
             thickness=1, lineType=cv2.LINE_AA, shift=4)
    return _normalize(cv2.GaussianBlur(k, (0, 0), rng.uniform(0.3, 0.8)))


def random_kernel_big(rng, canvas=113, max_len=100):
    """70% camera shake (extent 9..max_len), 10% each gaussian / disk / linear motion (5..max_len)."""
    u = rng.random()
    if u < 0.7: return camera_shake(rng, canvas, 9, max_len)
    if u < 0.8: return gaussian(rng, canvas)
    if u < 0.9: return disk(rng, canvas)
    return linear_motion_len(rng, canvas, max_len)
