"""Stage A: cache frozen-codec reconstructions, screen beta, train the knob-conditioned refiner, select checkpoint."""
import argparse
import itertools
import random

import torch
import torch.nn.functional as F

from common import (DATA, OUT, SEED, Refiner, Timer, decode, encode, load_codec, load_json, load_rgb, lpips_fn, lpips_model,
                    save_json, seed_all, to_tensor)

ALPHAS = [0.25, 0.5, 1.0]
BETAS = [0.001, 0.01, 0.1]
CACHE = OUT / "cache"
CKPT = OUT / "checkpoints"
ARCHIVE = CKPT / "archive"


def build_cache():
    path = CACHE / "recons.pt"
    if path.exists():
        return torch.load(path)
    net = load_codec(CKPT / "baseline_frozen.pth")
    man = load_json(DATA / "manifest_div2k.json")
    cache = {}
    for split, sub in [("refiner_train", "refiner_train"), ("valid", "valid")]:
        xs, x0s = [], []
        for c in man[split]:
            x = to_tensor(load_rgb(DATA / "crops" / sub / c["crop"]))
            x0s.append(decode(net, encode(net, x)[0]))
            xs.append(x)
        cache[split] = (torch.cat(xs), torch.cat(x0s))
        print(split, cache[split][0].shape)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    return cache


@torch.no_grad()
def validate(model, val, alpha=1.0):
    xs, x0s = val
    p, l, p0 = 0.0, 0.0, 0.0
    for i in range(len(xs)):
        x, x0 = xs[i : i + 1], x0s[i : i + 1]
        y = model(x0, alpha)
        p += 10 * torch.log10(1 / F.mse_loss(y, x)).item()
        p0 += 10 * torch.log10(1 / F.mse_loss(x0, x)).item()
        l += lpips_fn(y, x).item()
    n = len(xs)
    return dict(psnr=p / n, lpips=l / n, psnr_base=p0 / n, psnr_drop=(p0 - p) / n)


def train(cache, beta, epochs, tag, use_knob=True, batch=2, lr=1e-4, s=0.10, alpha_mode="discrete", hidden=32, depth=3):
    """alpha_mode: 'discrete' samples from ALPHAS; 'uniform' samples alpha ~ U(0, 1]."""
    seed_all()
    xs, x0s = cache["refiner_train"]
    model = Refiner(use_knob=use_knob, s=s, hidden=hidden, depth=depth)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(SEED)
    hist = []
    for ep in range(1, epochs + 1):
        idx = list(range(len(xs)))
        rng.shuffle(idx)
        model.train()
        tot = 0.0
        with Timer() as t:
            for b in range(0, len(idx), batch):
                ii = idx[b : b + batch]
                x, x0 = xs[ii], x0s[ii]
                if alpha_mode == "uniform":
                    a = torch.tensor([1.0 - rng.random() for _ in ii])
                else:
                    a = torch.tensor([rng.choice(ALPHAS) for _ in ii])
                y = model(x0, a)
                # per-sample loss so each sample uses its own alpha
                mse = ((y - x) ** 2).mean(dim=(1, 2, 3))
                lp = lpips_model()(y * 2 - 1, x * 2 - 1).view(-1)
                loss = (mse + beta * a * lp).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(ii)
        model.eval()
        v = validate(model, cache["valid"], 1.0)
        rec = dict(epoch=ep, train_loss=tot / len(idx), epoch_seconds=t.dt, **{f"val_{k}": v[k] for k in v})
        hist.append(rec)
        print(tag, rec)
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ARCHIVE / f"refiner_{tag}_ep{ep}.pth")
    return hist


def select(records):
    """Lowest val LPIPS at alpha=1 subject to <=1 dB mean PSNR drop; else least PSNR drop."""
    ok = [r for r in records if r["val_psnr_drop"] <= 1.0]
    if ok:
        return min(ok, key=lambda r: r["val_lpips"]), True
    return min(records, key=lambda r: r["val_psnr_drop"]), False


def grid_screen(args, cache):
    path = OUT / "improve_screen.json"
    runs = load_json(path) if path.exists() else []
    for r in runs:
        r.setdefault("hidden", 32)
        r.setdefault("depth", 3)

    def key(r):
        return (r["beta"], r["s"], r["alpha_mode"], r["hidden"], r["depth"])

    done = {key(r) for r in runs}
    for s, beta, hidden, depth in itertools.product(args.grid_s, args.grid_betas, args.grid_hidden, args.grid_depth):
        cfg = dict(beta=beta, s=s, alpha_mode=args.alpha_mode, hidden=hidden, depth=depth)
        if key(cfg) in done:
            continue
        tag = f"improve_b{beta}_s{s}_h{hidden}_d{depth}_{args.alpha_mode}"
        history = train(cache, beta, 1, tag, s=s, alpha_mode=args.alpha_mode, hidden=hidden, depth=depth)
        runs.append(dict(**cfg, **history[-1]))
        save_json(runs, path)

    best, ok = select(runs)
    print("\n beta   s     hidden depth mode      PSNR-drop  LPIPS@a=1  s/epoch")
    for r in sorted(runs, key=lambda r: (r["hidden"], r["depth"], r["s"], r["beta"])):
        print(f" {r['beta']:<6} {r['s']:<5} {r['hidden']:<6} {r['depth']:<5} {r['alpha_mode']:<9} "
              f"{r['val_psnr_drop']:>8.3f}  {r['val_lpips']:.4f}  {r['epoch_seconds']:.0f}")
    print("selected:", {k: best[k] for k in ("beta", "s", "hidden", "depth", "alpha_mode")},
          "rule ok" if ok else "NO setting met 1 dB rule")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--skip-screen", type=float, default=None, help="use this beta without screening")
    ap.add_argument("--ablation", action="store_true", help="also train no-knob refiner with selected beta")
    ap.add_argument("--name", default="", help="run name; '' reproduces the Milestone 2 files, e.g. 'v2' writes *_v2_*")
    ap.add_argument("--s", type=float, default=0.10)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--alpha-mode", choices=["discrete", "uniform"], default="discrete")
    ap.add_argument("--grid-screen", action="store_true", help="run the one-epoch improvement grid only")
    ap.add_argument("--grid-betas", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--grid-s", type=float, nargs="+", default=[0.1, 0.25])
    ap.add_argument("--grid-hidden", type=int, nargs="+", default=[32])
    ap.add_argument("--grid-depth", type=int, nargs="+", default=[3])
    args = ap.parse_args()
    arch = dict(s=args.s, hidden=args.hidden, depth=args.depth, alpha_mode=args.alpha_mode)
    tr_arch = arch
    pre = f"{args.name}_" if args.name else ""

    cache = build_cache()
    if args.grid_screen:
        grid_screen(args, cache)
        return
    sel_path = OUT / f"refiner_{pre}selection.json"
    results = load_json(sel_path) if sel_path.exists() else {}
    results["config"] = arch

    if args.skip_screen is None:
        screen = []
        for beta in BETAS:
            h = train(cache, beta, 1, f"{pre}screen_b{beta}", **tr_arch)[-1]
            screen.append(dict(beta=beta, **h))
        best, ok = select(screen)
        beta = best["beta"]
        results["screen"] = screen
        results["screen_rule_satisfied"] = ok
    else:
        beta = args.skip_screen
    results["beta"] = beta
    cfg = dict(beta=beta, s=args.s, hidden=args.hidden, depth=args.depth)

    hist = train(cache, beta, args.epochs, f"{pre}main_b{beta}", **tr_arch)
    best, ok = select(hist)
    results["main_history"] = hist
    results["selected_epoch"] = best["epoch"]
    results["epoch_rule_satisfied"] = ok
    torch.save(torch.load(ARCHIVE / f"refiner_{pre}main_b{beta}_ep{best['epoch']}.pth"), CKPT / f"refiner_{pre}selected.pth")
    save_json(dict(cfg, use_knob=True), CKPT / f"refiner_{pre}selected.json")

    if args.ablation:
        ab = train(cache, beta, args.epochs, f"{pre}noknob_b{beta}", use_knob=False, **tr_arch)
        abest, _ = select(ab)
        torch.save(torch.load(ARCHIVE / f"refiner_{pre}noknob_b{beta}_ep{abest['epoch']}.pth"), CKPT / f"refiner_{pre}noknob_selected.pth")
        save_json(dict(cfg, use_knob=False), CKPT / f"refiner_{pre}noknob_selected.json")
        results["ablation_history"] = ab
        results["ablation_selected_epoch"] = abest["epoch"]

    save_json(results, sel_path)
    print("selected beta", beta, "epoch", best["epoch"], "rule ok" if ok else "NO setting met 1 dB rule")


if __name__ == "__main__":
    main()
