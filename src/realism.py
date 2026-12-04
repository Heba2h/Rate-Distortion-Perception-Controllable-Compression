"""Patch-based KID (Kernel Inception Distance): a distribution-level realism metric.

LPIPS compares each reconstruction with its own original (a paired distortion measure). Blau & Michaeli's
"perception" is a distance between the distribution of reconstructions and that of natural images. KID
estimates that distance from Inception-v3 features. Kodak has only 24 images, so, as is common in learned
compression work, each image is split into 128x128 patches (stride 128) to get enough samples; KID is
unbiased for small sample sizes, unlike FID.

Reads reconstructions written by evaluate.py: outputs/recons/<dataset>/<stem>_a<alpha>.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import Inception_V3_Weights, inception_v3

from common import DATA, OUT, SEED, load_rgb, save_json, to_tensor

PATCH = 128


def patches(x, size=PATCH):
    _, _, h, w = x.shape
    return torch.cat([x[..., i : i + size, j : j + size] for i in range(0, h - size + 1, size) for j in range(0, w - size + 1, size)])


@torch.no_grad()
def features(model, imgs, batch=32):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(imgs), batch):
        b = F.interpolate(imgs[i : i + batch], size=(299, 299), mode="bilinear", align_corners=False)
        out.append(model((b - mean) / std))
    return torch.cat(out).double().numpy()


def kid(fr, fg, subsets=100, subset_size=200, seed=SEED):
    """Unbiased MMD^2 with polynomial kernel (x.y/d + 1)^3, averaged over random subsets."""
    rng = np.random.default_rng(seed)
    d = fr.shape[1]
    m = min(subset_size, len(fr), len(fg))
    vals = []
    for _ in range(subsets):
        x = fr[rng.choice(len(fr), m, replace=False)]
        y = fg[rng.choice(len(fg), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--dataset", default="kodak")
    ap.add_argument("--exclude", nargs="*", default=["kodim01"], help="image stems to leave out (pilot-exposed)")
    ap.add_argument("--recons", default=str(OUT / "recons"), help="reconstruction folder from evaluate.py")
    ap.add_argument("--out", default=str(OUT / "results" / "m2" / "realism_kid.json"))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()

    src = sorted((DATA / "kodak").glob("*.png")) if args.dataset == "kodak" else sorted((DATA / "clic_crops").glob("*.png"))
    stems = [p.stem for p in src if p.stem not in args.exclude]
    load = lambda paths: torch.cat([patches(to_tensor(load_rgb(p))) for p in paths])

    real = features(model, load([p for p in src if p.stem in stems]))
    print(f"{args.dataset}: {len(stems)} images, {len(real)} patches of {PATCH}x{PATCH}")
    rows = []
    for a in args.alphas:
        fake = features(model, load([Path(args.recons) / args.dataset / f"{s}_a{a:.2f}.png" for s in stems]))
        mean, std = kid(real, fake)
        rows.append(dict(alpha=a, kid_x1000=mean * 1000, kid_std_x1000=std * 1000))
        print(f"alpha={a:.2f}  KID x1000 = {mean * 1000:.3f} +/- {std * 1000:.3f}")
    save_json(dict(dataset=args.dataset, images=stems, patch=PATCH, n_patches=len(real), results=rows), args.out)


if __name__ == "__main__":
    main()
