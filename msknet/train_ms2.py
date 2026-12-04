"""Train MSNet2 (efficient coarse-to-fine kernel estimator).

  python train_ms2.py --train_dir <coco/train2017 (subset)> --val_dir <coco/val2017> --run ms2
  python train_ms2.py ... --init_from ../KernelEstimator85/runs/v3/best.pt --lr 1e-4 --epochs 25     # partial warm start

Per step: sharp base crop (512) + random kernel (canvas c0, extent up to --max_len) -> blur / noise on the GPU -> pyramid
(level j = scale 2^-j, kernel canvas C_j = 113 / 57 / 29) -> n crops per level (--ncrops, level 0 first) -> cascade from a
random start level (delta prior there) down to level 0; each level predicts a RESIDUAL correction of the up-sampled estimate
of the coarser level. Loss per level: kernel L1 + image / gradient re-blur L1 over all crops of that level.
Backward is done per level (hand-over is detached), so memory stays near single-scale."""
import argparse, csv, json, math, os, time
import numpy as np, torch
from torch.utils.data import DataLoader
from data_ms2 import SharpKernels
from model_ms2 import MSNet2, warm_start
from model_ms4 import MSNet4, load_matching
from fftconv import blur_fft
from pyramid2 import canvas_sizes, center_com, build_levels, delta, up2, perturb, border
from metrics import aligned_scores, kernel_similarity


def synth(sharp, k, noise_max=0.01):
    k = center_com(k)
    b = blur_fft(sharp, k)
    b = b + torch.randn_like(b) * torch.rand(len(b), 1, 1, 1, device=b.device) * noise_max
    return torch.round(b.clamp(0, 1) * 255) / 255, k


def pick_sizes(L, base, rng):
    out = []
    for j in range(L):
        mx = min(256, base >> j); lo = min(192 if j == 0 else 96, mx)
        out.append(int(rng.choice(list(range(lo, mx + 1, 16)))))
    return out


def kgrad_l1(p, k):
    """L1 distance of the kernel gradients (sum over pixels, mean over batch): penalises a smeared kernel more than the plain L1."""
    dx = (p[..., :, 1:] - p[..., :, :-1]) - (k[..., :, 1:] - k[..., :, :-1]); dy = (p[..., 1:, :] - p[..., :-1, :]) - (k[..., 1:, :] - k[..., :-1, :])
    return dx.abs().flatten(1).sum(1).mean() + dy.abs().flatten(1).sum(1).mean()


def kfreq_l1(p, k, eps=1e-3):
    """L1 of the log-magnitude frequency responses (shift invariant, sensitive to missing high frequencies = blur)."""
    n = 2 * p.shape[-1]
    mag = lambda X: torch.sqrt(X.real ** 2 + X.imag ** 2 + eps ** 2)
    return (torch.log(mag(torch.fft.rfft2(p.float(), s=(n, n)))) - torch.log(mag(torch.fft.rfft2(k.float(), s=(n, n))))).abs().mean()


def level_loss(p, d, j, a):
    n = d["b"].shape[1]
    b, s = d["b"].flatten(0, 1), d["s"].flatten(0, 1)
    r, M = blur_fft(s, p.repeat_interleave(n, 0)), border(p.shape[-1], j)
    kl = (p - d["k"]).abs().flatten(1).sum(1).mean()
    li = (r - b)[..., M:-M, M:-M].abs().mean()
    lg = ((r[..., :, 1:] - r[..., :, :-1]) - (b[..., :, 1:] - b[..., :, :-1]))[..., M:-M, M:-M].abs().mean() + \
         ((r[..., 1:, :] - r[..., :-1, :]) - (b[..., 1:, :] - b[..., :-1, :]))[..., M:-M, M:-M].abs().mean()
    tot = kl + a.lam_img * li + a.lam_grad * lg
    if getattr(a, "lam_kgrad", 0) > 0: tot = tot + a.lam_kgrad * kgrad_l1(p, d["k"])
    if getattr(a, "lam_freq", 0) > 0: tot = tot + a.lam_freq * kfreq_l1(p, d["k"])
    return tot, kl, li


def cascade(model, lv, start, dev):
    """Cascade from level `start` (no prior) down to 0. Returns {level: kernel}."""
    B, init, outs = lv[0]["b"].shape[0], None, {}
    init = delta(B, model.canvases[start], dev)
    for j in range(start, -1, -1):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = model(lv[j]["b"], init, j, has_prior=j < start)
        p = p.float(); outs[j] = p
        if j > 0: init = up2(p.detach())
    return outs


def psnr_lv(p, d, j):
    M = border(p.shape[-1], j)
    return -10 * torch.log10(((blur_fft(d["s"][:, 0], p) - d["b"][:, 0]) ** 2)[..., M:-M, M:-M].flatten(1).mean(1) + 1e-10)


@torch.no_grad()
def evaluate(model, loader, dev, a):
    model.eval(); L = a.levels; tot, n = {}, 0
    add = lambda k, v: tot.__setitem__(k, tot.get(k, 0.0) + float(v.sum()))
    rng = np.random.default_rng(0)
    for sharp, k in loader:
        sharp, k = sharp.to(dev), k.to(dev)
        b, k = synth(sharp, k)
        sizes = [256] + [(a.base >> j) * 3 // 4 // 16 * 16 for j in range(1, L)]          # < image size, so several crops fit
        lv = build_levels(b, sharp, k, L, sizes, a.ncrops, rng, fixed=True)
        for name, outs in (("", cascade(model, lv, L - 1, dev)), ("fine_only_", cascade(model, lv, 0, dev))):
            for j, p in outs.items():
                mse, ov = aligned_scores(p, lv[j]["k"])
                add(f"{name}L{j}_mse", mse); add(f"{name}L{j}_ov", ov)
                add(f"{name}L{j}_ks", kernel_similarity(p, lv[j]["k"])[0]); add(f"{name}L{j}_psnr", psnr_lv(p, lv[j], j))
        n += len(b)
    return {k: v / n for k, v in tot.items()}


def plot_curves(run_dir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    ep = [int(r["epoch"]) + 1 for r in rows]; g = lambda k: [float(r[k]) for r in rows]
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    ax[0].plot(ep, g("train_loss")); ax[0].set_title("train loss")
    for key in rows[0]:
        if key.startswith("L") and key.endswith("_ks"): ax[1].plot(ep, g(key), label=key[:-3] + " (cascade)")
    ax[1].plot(ep, g("fine_only_L0_ks"), "k--", label="L0 fine-only"); ax[1].set_title("val kernel similarity"); ax[1].legend(fontsize=7)
    ax[2].semilogy(ep, g("L0_mse"), label="cascade"); ax[2].semilogy(ep, g("fine_only_L0_mse"), "k--", label="fine-only")
    ax[2].set_title("val finest kernel MSE"); ax[2].legend()
    ax[3].plot(ep, g("L0_psnr"), label="cascade"); ax[3].plot(ep, g("fine_only_L0_psnr"), "k--", label="fine-only")
    ax[3].set_title("val finest re-blur PSNR"); ax[3].legend()
    for x in ax: x.set_xlabel("epoch"); x.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(run_dir, "curves.png"), dpi=110); plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--train_dir", required=True); a.add_argument("--val_dir", required=True)
    a.add_argument("--run", default="ms2"); a.add_argument("--runs_dir", default="runs")
    a.add_argument("--levels", type=int, default=3); a.add_argument("--base", type=int, default=512)
    a.add_argument("--c0", type=int, default=113, help="full-resolution kernel canvas (odd); level canvases are (C+1)/2 ...")
    a.add_argument("--max_len", type=int, default=100, help="largest kernel extent in training (px)")
    a.add_argument("--ncrops", type=int, nargs="+", default=[1, 2, 3], help="crops per level, level 0 (finest) first")
    a.add_argument("--level_w", type=float, nargs="+", default=[1.0, 0.7, 0.5])
    a.add_argument("--epochs", type=int, default=40); a.add_argument("--iters", type=int, default=1500)
    a.add_argument("--bs", type=int, default=32); a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--workers", type=int, default=6); a.add_argument("--val_size", type=int, default=300)
    a.add_argument("--lam_img", type=float, default=10.0); a.add_argument("--lam_grad", type=float, default=20.0)
    a.add_argument("--gt_init_max", type=float, default=0.5)
    a.add_argument("--dim", type=int, default=256); a.add_argument("--enc_layers", type=int, default=3); a.add_argument("--dec_layers", type=int, default=3)
    a.add_argument("--norm", choices=["gn", "bn"], default="gn")
    a.add_argument("--no_wiener", action="store_true"); a.add_argument("--no_ac", action="store_true"); a.add_argument("--no_ktok", action="store_true")
    a.add_argument("--init_from", default=None, help="single-scale (v3) checkpoint: partial warm start")
    a.add_argument("--resume", default=None, help="continue a run: runs/<run>/state.pt (full state) or last.pt (weights only, needs --start_epoch)")
    a.add_argument("--start_epoch", type=int, default=0, help="with a weights-only --resume: epochs already done")
    a.add_argument("--init_full", default=None, help="checkpoint of THIS architecture (e.g. runs/ms2/best.pt): load all weights")
    a.add_argument("--arch", choices=["ms2", "ms4"], default="ms2", help="ms4 = redesigned network (high-resolution decoder, physics maps, trust gate)")
    a.add_argument("--no_lag", action="store_true", help="ms4 ablation: no physics maps (zeros)"); a.add_argument("--no_gate", action="store_true", help="ms4 ablation: no trust gate (beta = 1)")
    a.add_argument("--lam_kgrad", type=float, default=0.0, help="weight of the kernel-gradient L1 loss (sharpness), e.g. 0.5")
    a.add_argument("--lam_freq", type=float, default=0.0, help="weight of the kernel log-spectrum L1 loss (optional)")
    a.add_argument("--head", choices=["plain", "refine"], default="plain", help="refine = full-resolution refinement head (processes the prior kernel at canvas resolution)")
    a.add_argument("--latent", choices=["wiener", "admm"], default="wiener", help="latent-image estimator used as network input")
    a.add_argument("--admm_mu", type=float, default=0.003); a.add_argument("--admm_gamma", type=float, default=0.05)
    a.add_argument("--admm_iters", type=int, default=8); a.add_argument("--admm_border", type=int, default=None)
    a = a.parse_args()
    assert a.base >= 256 and (a.base >> (a.levels - 1)) >= 96, "base too small for this many levels"
    a.ncrops = (a.ncrops + [a.ncrops[-1]] * 8)[:a.levels]
    a.level_w = (a.level_w + [a.level_w[-1] * 0.7 ** i for i in range(1, 8)])[:a.levels]
    canv = canvas_sizes(a.c0, a.levels)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(a.runs_dir, a.run)
    if os.path.exists(os.path.join(run_dir, "metrics.csv")) and not a.resume: run_dir += "_" + time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(run_dir, exist_ok=True)

    model = (MSNet4 if a.arch == "ms4" else MSNet2)(canv, a.dim, a.enc_layers, a.dec_layers, not a.no_wiener, not a.no_ac, not a.no_ktok, a.norm,
                   latent=a.latent, admm_mu=a.admm_mu, admm_gamma=a.admm_gamma, admm_iters=a.admm_iters, admm_border=a.admm_border, head=a.head,
                   **(dict(use_lag=not a.no_lag, use_gate=not a.no_gate) if a.arch == "ms4" else {})).to(dev)
    if a.init_full:
        if a.arch == "ms4" or a.head != "plain": n, tot = load_matching(model, a.init_full); print(f"loaded {n}/{tot} matching tensors from {a.init_full} (new modules keep their initial values)")
        else: model.load_state_dict(torch.load(a.init_full, map_location="cpu")); print(f"loaded all weights from {a.init_full}")
    if a.init_from:
        n, tot = warm_start(model, a.init_from); print(f"partial warm start: {n}/{tot} tensors from {a.init_from}")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    cfg = dict(vars(a)); cfg.update(run_dir=run_dir, canvases=canv, params_M=params, device=dev, torch=torch.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    cfg["resumed_from"] = a.resume
    if a.resume and os.path.exists(os.path.join(run_dir, "config.json")):
        cfg["started"] = json.load(open(os.path.join(run_dir, "config.json"))).get("started", cfg["started"])
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"run dir {run_dir} | params {params:.2f} M | canvases {canv} | crops/level {a.ncrops} | level weights {a.level_w}", flush=True)

    mk = lambda **kw: SharpKernels(a.train_dir if "train" in kw.pop("split") else a.val_dir, a.base, c0=a.c0, max_len=a.max_len, **kw)
    tl = DataLoader(mk(split="train", length=a.iters * a.bs), a.bs, shuffle=False, num_workers=a.workers, drop_last=True,
                    persistent_workers=a.workers > 0, pin_memory=dev == "cuda")
    vl = DataLoader(mk(split="val", length=a.val_size, fixed=True, seed=12345), 16, num_workers=a.workers)
    start_ep, step0, best, header, ck, full = 0, 0, 1e9, None, None, False
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        full = isinstance(ck, dict) and "model" in ck
        if full: model.load_state_dict(ck["model"]); start_ep, step0, best = ck["epoch"] + 1, ck["step"], ck["best"]
        else: model.load_state_dict(ck); start_ep = a.start_epoch; step0 = start_ep * a.iters
        mp = os.path.join(run_dir, "metrics.csv")
        if os.path.exists(mp):
            rows_old = list(csv.DictReader(open(mp))); header = list(rows_old[0].keys()) if rows_old else None
            if not full and rows_old: best = min(float(r["L0_mse"]) for r in rows_old)
        print(f"resume: {'full state' if full else 'weights only'} from {a.resume} | next epoch {start_ep} of {a.epochs} | step {step0} | best L0_mse {best:.3e}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    total = a.epochs * a.iters

    def lr_f(s_):                                                           # cosine schedule continues at the right place
        g = s_ + step0
        warm = min(1.0, (g + 1) / 500) if step0 == 0 else (1.0 if full else min(1.0, (s_ + 1) / 100))
        return warm * 0.5 * (1 + math.cos(math.pi * min(g, total) / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_f)
    if full: opt.load_state_dict(ck["opt"])
    rng, step = np.random.default_rng(step0), step0

    for ep in range(start_ep, a.epochs):
        model.train(); t0 = time.time(); acc, cnt = {}, 0
        for it, (sharp, k) in enumerate(tl):
            sharp, k = sharp.to(dev, non_blocking=True), k.to(dev, non_blocking=True)
            b, k = synth(sharp, k)
            lv = build_levels(b, sharp, k, a.levels, pick_sizes(a.levels, a.base, rng), a.ncrops, rng)
            start = a.levels - 1 if (a.levels == 1 or rng.random() < 0.5) else int(rng.integers(0, a.levels - 1))
            gt_p = a.gt_init_max * max(0.0, 1 - step / (0.3 * total))
            wsum, logs, tot_loss, B = sum(a.level_w[:start + 1]), {}, 0.0, len(b)
            init = delta(B, canv[start], dev)
            opt.zero_grad(set_to_none=True)
            for j in range(start, -1, -1):                       # coarse -> fine; separate graphs, backward per level
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    p = model(lv[j]["b"], init, j, has_prior=j < start)
                p = p.float()
                lj, kl, li = level_loss(p, lv[j], j, a)
                (a.level_w[j] / wsum * lj).backward()
                tot_loss += a.level_w[j] / wsum * lj.item()
                logs[f"train_L{j}_kernel_l1"], logs[f"train_L{j}_img"] = kl.item(), li.item()
                if j > 0:
                    init = up2(p.detach())
                    if gt_p > 0:
                        m = (torch.rand(B, device=dev) < gt_p)[:, None, None, None]
                        init = torch.where(m, perturb(up2(lv[j]["k"])), init)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            logs["train_loss"] = tot_loss; cnt += 1
            for kk, v in logs.items(): acc[kk] = acc.get(kk, 0.0) + v
            if it % 100 == 0:
                print(f"ep {ep} it {it} loss {tot_loss:.4f} start L{start} gt_init {gt_p:.2f} | " +
                      " ".join(f"L{j} kl {logs[f'train_L{j}_kernel_l1']:.3f}" for j in range(start, -1, -1)), flush=True)
        ev = evaluate(model, vl, dev, a)
        row = dict(epoch=ep, lr=opt.param_groups[0]["lr"], epoch_time_s=time.time() - t0, **{k: v / cnt for k, v in acc.items()}, **ev)
        if header is None:
            header = list(row)
            with open(os.path.join(run_dir, "metrics.csv"), "w", newline="") as f: csv.DictWriter(f, header).writeheader()
        with open(os.path.join(run_dir, "metrics.csv"), "a", newline="") as f: csv.DictWriter(f, header, extrasaction="ignore").writerow(row)
        print(f"== ep {ep} | finest: cascade KS {ev['L0_ks']:.3f} MSE {ev['L0_mse']:.2e} PSNR {ev['L0_psnr']:.2f} | "
              f"fine-only KS {ev['fine_only_L0_ks']:.3f} MSE {ev['fine_only_L0_mse']:.2e} PSNR {ev['fine_only_L0_psnr']:.2f} ({row['epoch_time_s']:.0f}s)", flush=True)
        torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
        if ev["L0_mse"] < best: best = ev["L0_mse"]; torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, step=step, best=best), os.path.join(run_dir, "state.pt"))   # full state for --resume
        try: plot_curves(run_dir)
        except Exception as e: print("plot skipped:", e)
    print("done. best checkpoint:", os.path.join(run_dir, "best.pt"))


if __name__ == "__main__":
    main()
