"""Build the final MS-KNet (arch ms4, Wiener latent) and run the coarse-to-fine cascade on one image."""
import os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_ms4 import MSNet4
from pyramid2 import delta, up2
from utils_test import select_crops, usable_levels

CFG = dict(canvases=[113, 57, 29], dim=256, enc_layers=3, dec_layers=3, ncrops=[2, 2, 3], levels=3)
CKPT_URL = os.environ.get("MSKNET_CKPT_URL", "")   # set by the README / notebook (GitHub release asset)


def build(ckpt, dev):
    m = MSNet4(CFG["canvases"], CFG["dim"], CFG["enc_layers"], CFG["dec_layers"], True, True, True, "gn", latent="wiener")
    m.load_state_dict(torch.load(ckpt, map_location=dev)); return m.to(dev).eval()


@torch.no_grad()
def estimate_kernel(model, gray, dev, min_crop=96):
    """gray: float32 (H,W) in [0,1]. Returns the 113x113 blur kernel (sum 1)."""
    h, w = gray.shape
    nl = usable_levels(gray.shape, CFG["levels"], min_crop)
    init, amp = delta(1, model.canvases[nl - 1], dev), dev == "cuda"
    for j in range(nl - 1, -1, -1):
        gj = gray if j == 0 else cv2.resize(gray, (round(w / 2 ** j), round(h / 2 ** j)), interpolation=cv2.INTER_AREA)
        S = min(256, (min(gj.shape) // 16) * 16)
        x = torch.from_numpy(np.stack(select_crops(gj, CFG["ncrops"][j], S)).astype(np.float32))[None, :, None].to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            p = model(x, init, j, has_prior=j < nl - 1)
        p = p.float()
        if j > 0: init = up2(p)
    return p[0, 0].cpu().numpy().astype(np.float64), nl
