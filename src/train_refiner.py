"""Stage A: cache frozen-codec reconstructions, screen beta, train the knob-conditioned refiner, select checkpoint."""
import argparse
import random

import torch
import torch.nn.functional as F

from common import (DATA, OUT, SEED, Refiner, Timer, decode, encode, load_codec, load_json, load_rgb, lpips_fn, lpips_model,
                    save_json, seed_all, to_tensor)

ALPHAS = [0.25, 0.5, 1.0]
BETAS = [0.001, 0.01, 0.1]
CACHE = OUT / "cache"
CKPT = OUT / "checkpoints"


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


def train(cache, beta, epochs, tag, use_knob=True, batch=2, lr=1e-4):
    seed_all()
    xs, x0s = cache["refiner_train"]
    model = Refiner(use_knob=use_knob)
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
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT / f"refiner_{tag}_ep{ep}.pth")
    return hist


def select(records):
    """Lowest val LPIPS at alpha=1 subject to <=1 dB mean PSNR drop; else least PSNR drop."""
    ok = [r for r in records if r["val_psnr_drop"] <= 1.0]
    if ok:
        return min(ok, key=lambda r: r["val_lpips"]), True
    return min(records, key=lambda r: r["val_psnr_drop"]), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--skip-screen", type=float, default=None, help="use this beta without screening")
    ap.add_argument("--ablation", action="store_true", help="also train no-knob refiner with selected beta")
    args = ap.parse_args()

    cache = build_cache()
    results = load_json(OUT / "refiner_selection.json") if (OUT / "refiner_selection.json").exists() else {}

    if args.skip_screen is None:
        screen = []
        for beta in BETAS:
            h = train(cache, beta, 1, f"screen_b{beta}")[-1]
            screen.append(dict(beta=beta, **h))
        best, ok = select(screen)
        beta = best["beta"]
        results["screen"] = screen
        results["screen_rule_satisfied"] = ok
    else:
        beta = args.skip_screen
    results["beta"] = beta

    hist = train(cache, beta, args.epochs, f"main_b{beta}")
    best, ok = select(hist)
    results["main_history"] = hist
    results["selected_epoch"] = best["epoch"]
    results["epoch_rule_satisfied"] = ok
    sel = torch.load(CKPT / f"refiner_main_b{beta}_ep{best['epoch']}.pth")
    torch.save(sel, CKPT / "refiner_selected.pth")

    if args.ablation:
        ab = train(cache, beta, args.epochs, f"noknob_b{beta}", use_knob=False)
        abest, _ = select(ab)
        torch.save(torch.load(CKPT / f"refiner_noknob_b{beta}_ep{abest['epoch']}.pth"), CKPT / "refiner_noknob_selected.pth")
        results["ablation_history"] = ab
        results["ablation_selected_epoch"] = abest["epoch"]

    save_json(results, OUT / "refiner_selection.json")
    print("selected beta", beta, "epoch", best["epoch"], "rule ok" if ok else "NO setting met 1 dB rule")


if __name__ == "__main__":
    main()
