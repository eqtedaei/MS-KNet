import cv2, numpy as np, torch
from torch.utils.data import Dataset
import os, glob
from kernels2 import random_kernel_big


class SharpKernels(Dataset):
    """(sharp base crop (1,base,base), random full-resolution kernel (1,C0,C0)). Blur / noise / pyramid are made on the GPU."""

    def __init__(self, root, base=512, length=None, fixed=False, seed=0, lap=100.0, c0=113, max_len=100):
        self.paths = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                            if p.lower().endswith((".jpg", ".jpeg", ".png")))
        assert self.paths, f"no images in {root}"
        self.base, self.fixed, self.seed, self.lap, self.c0, self.max_len = base, fixed, seed, lap, c0, max_len
        self.length = length or len(self.paths)

    def __len__(self): return self.length

    def _crop(self, rng, idx):
        c = None
        for _ in range(10):
            p = self.paths[(idx if self.fixed else rng.integers(len(self.paths))) % len(self.paths)]
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            h, w = img.shape
            if min(h, w) < self.base:
                s = self.base / min(h, w); img = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_CUBIC)
                h, w = img.shape
            y, x = rng.integers(0, h - self.base + 1), rng.integers(0, w - self.base + 1)
            c = img[y:y + self.base, x:x + self.base]
            m = self.base // 2
            if cv2.Laplacian(c[m - 128:m + 128, m - 128:m + 128], cv2.CV_64F).var() >= self.lap: break
            idx += 1
        return c.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + idx) if self.fixed else np.random.default_rng()
        c = self._crop(rng, idx)
        if not self.fixed and rng.random() < 0.5: c = c[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(c))[None], torch.from_numpy(random_kernel_big(rng, self.c0, self.max_len))[None]
