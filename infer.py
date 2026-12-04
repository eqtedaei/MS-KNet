"""MS-KNet: blind blur-kernel estimation + non-blind deblurring (FHLP) for your own images.

  python infer.py --input my_photo.jpg                 # file or folder
  python infer.py --input imgs/ --out results --ckpt weights/msknet_ms4.pt
Writes <out>/<name>_kernel.png, <name>_kernel.npy, <name>_deblurred.png and <name>_panel.png (blurry | deblurred | kernel)."""
import argparse, glob, os, sys, time, urllib.request
import cv2, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "msknet"))
from msknet.net import build, estimate_kernel
import deblur
from utils_test import read_img, to_gray, u8, kvis, rh, lab

DEFAULT_URL = "https://github.com/YOUR_USER/MS-KNet/releases/download/v1.0/msknet_ms4.pt"


def get_ckpt(path, url):
    if os.path.exists(path): return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    print("downloading weights ->", path); urllib.request.urlretrieve(url, path); return path


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True, help="image file or folder")
    a.add_argument("--out", default="results"); a.add_argument("--ckpt", default="weights/msknet_ms4.pt")
    a.add_argument("--ckpt_url", default=os.environ.get("MSKNET_CKPT_URL", DEFAULT_URL))
    a.add_argument("--max_side", type=int, default=1024, help="downscale larger images (FHLP is slow on big images); 0 = off")
    a.add_argument("--lam", type=float, default=2e3); a.add_argument("--alpha", type=float, default=0.5)
    a.add_argument("--clean", type=float, default=0.0, help="optional kernel clean-up threshold, e.g. 0.03")
    a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(get_ckpt(a.ckpt, a.ckpt_url), dev)
    files = sorted(sum([glob.glob(os.path.join(a.input, e)) for e in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")], [])) \
        if os.path.isdir(a.input) else [a.input]
    os.makedirs(a.out, exist_ok=True); print(f"{len(files)} image(s) | device {dev}")
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img = read_img(f)
        if a.max_side and max(img.shape[:2]) > a.max_side:
            s = a.max_side / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if min(img.shape[:2]) < 96: print("skip (too small):", f); continue
        t0 = time.time(); k, nl = estimate_kernel(model, to_gray(img), dev); t1 = time.time()
        if a.clean > 0:
            from utils_test import clean_kernel; k = clean_kernel(k, a.clean)
        x = deblur.deconv_image(img, k, a.lam, a.alpha); t2 = time.time()
        np.save(os.path.join(a.out, name + "_kernel.npy"), k)
        cv2.imwrite(os.path.join(a.out, name + "_kernel.png"), kvis(k))
        cv2.imwrite(os.path.join(a.out, name + "_deblurred.png"), u8(x))
        pan = np.concatenate([lab(u8(rh(img)), "blurry"), lab(u8(rh(x)), "MS-KNet + FHLP"), lab(kvis(k), "estimated kernel")], 1)
        cv2.imwrite(os.path.join(a.out, name + "_panel.png"), pan)
        print(f"{name}: {nl} levels, kernel {t1 - t0:.2f}s, deblur {t2 - t1:.1f}s")
    print("saved to", a.out)


if __name__ == "__main__":
    main()
