"""Benchmark evaluation of MSNet2 (same manifest / metrics / solver as the single-scale test_benchmarks.py).

  python test_ms2.py --run runs/ms2 --manifest ../KernelEstimator85/data/benchmarks/manifest.csv
  python test_ms2.py --run runs/ms2 --datasets lai --limit 5            # smoke test

Per image: levels while the downscaled image still allows a crop >= --min_crop px; at every level --ncrops crops are chosen by
GRADIENT ENERGY (non-overlapping) and encoded jointly (no per-crop kernels are averaged); the up-sampled kernel of a level is the
prior of the next finer one; the level-0 kernel (canvas c0) deblurs the colour image with FHLP (lambda 2e3, alpha 0.5).
Also reported: the same network started at level 0 only ("fine-only"), the blurry input, the true kernel, and seconds per image
for the kernel estimation (GPU time, without the FHLP deblurring).
Output: results_ms2/<run>/{results.csv, summary.json, summary.png, vis/, deblurred/, kernels/}"""
import argparse, csv, json, os, time
import cv2, numpy as np, torch
from kernels2 import load_real_kernel
from metrics import aligned_scores, kernel_similarity
from model_ms2 import MSNet2
from model_ms4 import MSNet4
from pyramid2 import delta, up2
from utils_test import read_img, to_gray, match_channels, u8, rh, kvis, lab, select_crops, usable_levels, clean_kernel, fuse_kernels
import deblur
from tv_admm_ref import deconv_image_tv

COLS = ["dataset", "group", "name", "n_levels", "sec_ms", "sec_fine", "psnr_blur", "psnr_ms", "psnr_fine", "psnr_gt", "ssim_blur", "ssim_ms",
        "ssim_fine", "ssim_gt", "ks_ms", "ks_fine", "overlap_ms", "overlap_fine", "kmse_ms", "kmse_fine"]
NUM = COLS[3:]


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


@torch.no_grad()
def estimate(model, gray, start, ncrops, dev, amp):
    """Cascade from `start` (no prior) to level 0 on one gray image. Returns {level: kernel (1,1,C,C)}."""
    h, w = gray.shape
    init, ks = delta(1, model.canvases[start], dev), {}
    for j in range(start, -1, -1):
        gj = gray if j == 0 else cv2.resize(gray, (round(w / 2 ** j), round(h / 2 ** j)), interpolation=cv2.INTER_AREA)
        S = min(256, (min(gj.shape) // 16) * 16)
        x = torch.from_numpy(np.stack(select_crops(gj, ncrops[j], S)).astype(np.float32))[None, :, None].to(dev)   # (1,n,1,S,S)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            p = model(x, init, j, has_prior=j < start)
        ks[j] = p.float()
        if j > 0: init = up2(ks[j])
    return ks


@torch.no_grad()
def estimate_ens(model, gray, start, ncrops, M, fuse, dev, amp):
    """Crop ensemble: M independent cascades, each with its own group of crops (the M*n_j most informative crops of a level are split into M groups);
    the finest kernels are aligned, fused (mean / median) and renormalised. Level kernels other than level 0 come from the first group."""
    h, w = gray.shape
    chains = [(delta(1, model.canvases[start], dev), {}) for _ in range(M)]
    for j in range(start, -1, -1):
        gj = gray if j == 0 else cv2.resize(gray, (round(w / 2 ** j), round(h / 2 ** j)), interpolation=cv2.INTER_AREA)
        S = min(256, (min(gj.shape) // 16) * 16); n = ncrops[j]
        crops = select_crops(gj, n * M, S)
        for m in range(M):
            grp = [crops[(m * n + i) % len(crops)] for i in range(n)]
            x = torch.from_numpy(np.stack(grp).astype(np.float32))[None, :, None].to(dev)
            init, ks = chains[m]
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                p = model(x, init, j, has_prior=j < start)
            ks[j] = p.float()
            if j > 0: chains[m] = (up2(ks[j]), ks)
    out = dict(chains[0][1])
    fused = fuse_kernels([c[1][0][0, 0].cpu().numpy().astype(np.float64) for c in chains], fuse)
    out[0] = torch.from_numpy(fused)[None, None].float().to(dev)
    return out


def kmetrics(k, kgt):
    mse, ov = aligned_scores(k, kgt)
    return mse.item(), ov.item(), kernel_similarity(k, kgt)[0].item()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True); a.add_argument("--ckpt", default=None)
    a.add_argument("--manifest", default="data/benchmarks/manifest.csv"); a.add_argument("--root", default=None)
    a.add_argument("--datasets", nargs="*", default=None); a.add_argument("--limit", type=int, default=None)
    a.add_argument("--levels", type=int, default=None); a.add_argument("--min_crop", type=int, default=96)
    a.add_argument("--ncrops", type=int, nargs="+", default=None, help="crops per level, level 0 first (default: as trained)")
    a.add_argument("--lam", type=float, default=2e3); a.add_argument("--alpha", type=float, default=0.5)
    a.add_argument("--max_shift", type=int, default=10); a.add_argument("--max_vis", type=int, default=1000)
    a.add_argument("--skip_gt", action="store_true"); a.add_argument("--no_fine", action="store_true")
    a.add_argument("--overwrite", action="store_true", help="allow writing into an output folder that already contains results.csv (off by default: protects finished results)")
    a.add_argument("--ensemble", type=int, default=1, help="crop ensemble: number of independent cascades with different crop groups whose finest kernels are fused (1 = off)")
    a.add_argument("--fuse", choices=["mean", "median"], default="median")
    a.add_argument("--clean", type=float, default=0.0, help="kernel clean-up before deblurring: zero values below CLEAN x max and drop small isolated components (e.g. 0.03); 0 = off")
    a.add_argument("--solver", choices=["fhlp", "tvadmm"], default="fhlp", help="non-blind solver of the final deblurred images")
    a.add_argument("--tv_mu", type=float, default=0.003); a.add_argument("--tv_gamma", type=float, default=0.05); a.add_argument("--tv_iters", type=int, default=30)
    a.add_argument("--out", default=None)
    a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    model = (MSNet4 if cfg.get("arch", "ms2") == "ms4" else MSNet2)(cfg["canvases"], cfg["dim"], cfg["enc_layers"], cfg["dec_layers"], not cfg["no_wiener"], not cfg["no_ac"], not cfg["no_ktok"], cfg["norm"],
                   latent=cfg.get("latent", "wiener"), admm_mu=cfg.get("admm_mu", 0.003), admm_gamma=cfg.get("admm_gamma", 0.05),
                   admm_iters=cfg.get("admm_iters", 8), admm_border=cfg.get("admm_border", None), head=cfg.get("head", "plain"),
                   **(dict(use_lag=not cfg.get("no_lag", False), use_gate=not cfg.get("no_gate", False)) if cfg.get("arch", "ms2") == "ms4" else {}))
    model.load_state_dict(torch.load(a.ckpt or os.path.join(a.run, "best.pt"), map_location=dev)); model.to(dev).eval()
    L = min(a.levels or cfg["levels"], cfg["levels"]); ncrops = a.ncrops or cfg["ncrops"]; ncrops = (ncrops + [ncrops[-1]] * 8)[:cfg["levels"]]
    C0 = cfg["canvases"][0]
    out = a.out or os.path.join("results_ms2", os.path.basename(a.run.rstrip("/")))
    if os.path.exists(os.path.join(out, "results.csv")) and not a.overwrite:
        raise SystemExit(f"REFUSING to overwrite existing results in {out}. Use --out <new folder> (or --overwrite if you really want to replace them).")
    root = a.root or os.path.dirname(os.path.abspath(a.manifest))
    P = lambda p: os.path.expanduser(p) if os.path.isabs(os.path.expanduser(p)) else os.path.join(root, p)
    items = [r for r in csv.DictReader(open(a.manifest)) if not a.datasets or r["dataset"] in a.datasets][:a.limit]
    print(f"{len(items)} images | up to {L} levels | crops/level {ncrops} | kernel canvas {C0} | saving to {out}")

    solve = (lambda img, k: deblur.deconv_image(img, k, a.lam, a.alpha)) if a.solver == "fhlp" else \
            (lambda img, k: deconv_image_tv(img, k, a.tv_mu, a.tv_gamma, a.tv_iters))
    print("final solver:", a.solver)
    rows, nvis = [], {}
    for it in items:
        ds, nm = it["dataset"], it["name"]
        for sub in ("kernels", "deblurred", "vis"): os.makedirs(os.path.join(out, sub, ds), exist_ok=True)
        r = {c: float("nan") for c in NUM}; r.update(dataset=ds, group=it.get("group", "") or "all", name=nm)
        try:
            blur = read_img(P(it["blur"])); g = to_gray(blur)
            nl = usable_levels(g.shape, L, a.min_crop); r["n_levels"] = nl
            sync(dev); t0 = time.time(); ks = (estimate(model, g, nl - 1, ncrops, dev, amp) if a.ensemble <= 1 else estimate_ens(model, g, nl - 1, ncrops, a.ensemble, a.fuse, dev, amp)); sync(dev); r["sec_ms"] = time.time() - t0
            k_ms = ks[0][0, 0].cpu().numpy().astype(np.float64)
            if a.clean > 0: k_ms = clean_kernel(k_ms, a.clean)
            if nl == 1 or a.no_fine: k_fine, r["sec_fine"] = k_ms, r["sec_ms"]
            else:
                sync(dev); t0 = time.time(); kf = (estimate(model, g, 0, ncrops, dev, amp) if a.ensemble <= 1 else estimate_ens(model, g, 0, ncrops, a.ensemble, a.fuse, dev, amp)); sync(dev); r["sec_fine"] = time.time() - t0
                k_fine = kf[0][0, 0].cpu().numpy().astype(np.float64)
                if a.clean > 0: k_fine = clean_kernel(k_fine, a.clean)
            np.savez(os.path.join(out, "kernels", ds, nm + ".npz"), **{f"level{j}": v[0, 0].cpu().numpy() for j, v in ks.items()}, fine_only=k_fine)

            kgt = None
            if it.get("kernel"):
                try:
                    kgt = load_real_kernel(P(it["kernel"]), canvas=C0).astype(np.float64)
                    tg = torch.from_numpy(kgt)[None, None].float().to(dev)
                    r["kmse_ms"], r["overlap_ms"], r["ks_ms"] = kmetrics(torch.from_numpy(k_ms)[None, None].float().to(dev), tg)
                    r["kmse_fine"], r["overlap_fine"], r["ks_fine"] = kmetrics(torch.from_numpy(k_fine)[None, None].float().to(dev), tg)
                except Exception as e: print("  ! true kernel skipped:", e)

            x_ms = solve(blur, k_ms)
            x_fine = x_ms if (nl == 1 or a.no_fine) else solve(blur, k_fine)
            x_gt = solve(blur, kgt) if (kgt is not None and not a.skip_gt) else None
            for tag, x in (("ms", x_ms), ("fine", x_fine)): cv2.imwrite(os.path.join(out, "deblurred", ds, f"{nm}_{tag}.png"), u8(x))
            sharp = read_img(P(it["sharp"])) if it.get("sharp") else None
            if sharp is not None:
                for tag, x in (("blur", blur), ("ms", x_ms), ("fine", x_fine), ("gt", x_gt)):
                    if x is None: continue
                    x2, s2 = match_channels(x, sharp)
                    r[f"psnr_{tag}"], r[f"ssim_{tag}"] = deblur.psnr_ssim_shift(x2, s2, a.max_shift)
            if nvis.get(ds, 0) < a.max_vis:
                nvis[ds] = nvis.get(ds, 0) + 1
                pan = [lab(u8(rh(blur)), "blurry"), lab(u8(rh(x_ms)), f"deblur cascade ({nl} lv)"), lab(u8(rh(x_fine)), "deblur fine-only")]
                if x_gt is not None: pan.append(lab(u8(rh(x_gt)), "deblur true kernel"))
                if sharp is not None: pan.append(lab(u8(rh(sharp)), "sharp"))
                if kgt is not None: pan.append(lab(kvis(kgt), "true kernel"))
                pan += [lab(kvis(ks[j][0, 0].cpu().numpy()), f"kernel level {j} (scale 1/{2 ** j})") for j in sorted(ks, reverse=True)]
                pan.append(lab(kvis(k_fine), "kernel fine-only"))
                cv2.imwrite(os.path.join(out, "vis", ds, nm + ".png"), np.concatenate(pan, 1))
        except Exception as e:
            print(f"  ! {ds}/{nm} failed: {e}"); continue
        rows.append(r)
        print(f"{ds:9s} {nm:22s} lv={r['n_levels']} {r['sec_ms']:.2f}s | PSNR blur {r['psnr_blur']:.2f} cascade {r['psnr_ms']:.2f} fine-only {r['psnr_fine']:.2f} true-k {r['psnr_gt']:.2f}", flush=True)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows: by.setdefault(r["dataset"], []).append(r)
    summ = {d: dict(n=len(rs), n_levels=float(np.mean([x["n_levels"] for x in rs])),
                    **{c: (None if all(np.isnan(x[c]) for x in rs) else float(np.nanmean([x[c] for x in rs]))) for c in NUM[1:]}) for d, rs in by.items()}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    f2 = lambda v: "   -  " if v is None else f"{v:6.2f}"; f3 = lambda v: "  -  " if v is None else f"{v:.3f}"
    print("\n=== means per dataset ===\ndataset      n  #lv | PSNR: blur  cascade fine-only true-k | KS cascade fine-only | SSIM cascade | sec/img cascade")
    for d, s in summ.items():
        print(f"{d:10s} {s['n']:4d} {s['n_levels']:4.1f} | {f2(s['psnr_blur'])} {f2(s['psnr_ms'])}  {f2(s['psnr_fine'])}  {f2(s['psnr_gt'])} | {f3(s['ks_ms'])}   {f3(s['ks_fine'])} | {f3(s['ssim_ms'])} | {s['sec_ms']:.2f}")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        dsl = [d for d, s in summ.items() if s["psnr_ms"] is not None]; x, wd = np.arange(len(dsl)), 0.2
        fig, ax = plt.subplots(figsize=(max(7, 2 * len(dsl)), 4.5))
        for i, (key, lb) in enumerate([("psnr_blur", "blurry input"), ("psnr_fine", "fine-only"), ("psnr_ms", "coarse-to-fine cascade"), ("psnr_gt", "true kernel")]):
            ax.bar(x + (i - 1.5) * wd, [summ[d][key] or 0 for d in dsl], wd, label=lb)
        ax.set_xticks(x); ax.set_xticklabels(dsl); ax.set_ylabel("PSNR (dB, shift-compensated)"); ax.grid(alpha=.3, axis="y"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(out, "summary.png"), dpi=130)
    except Exception as e: print("plot skipped:", e)
    print("saved to", out)


if __name__ == "__main__":
    main()
