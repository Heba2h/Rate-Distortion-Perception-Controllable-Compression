"""Paired bootstrap 95% confidence intervals for per-image metric differences (resampling images)."""
import numpy as np
import pandas as pd

from common import OUT, SEED, save_json

RES = OUT / "results"
N_BOOT = 10000


def load(path, dataset, exclude=("kodim01.png",)):
    df = pd.read_csv(path)
    return df[(df.dataset == dataset) & ~df.image.isin(exclude)]


def pick(df, variant, alpha):
    if alpha == 0:
        variant = "refiner"
    return df[(df.variant == variant) & (df.alpha == alpha)].set_index("image").sort_index()


def bootstrap(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(label, df, a, b):
    """Difference a - b for PSNR and LPIPS, paired by image."""
    rng = np.random.default_rng(SEED)
    x, y = pick(df, *a), pick(df, *b)
    assert list(x.index) == list(y.index) and len(x) > 1, label
    row = dict(comparison=label, n=len(x))
    for m in ("psnr", "lpips"):
        d = (x[m] - y[m]).to_numpy()
        lo, hi = bootstrap(d, rng)
        row.update({f"{m}_diff": float(d.mean()), f"{m}_lo": lo, f"{m}_hi": hi})
    row["lpips_better"] = int(((x.lpips - y.lpips) < 0).sum())
    return row


def main():
    rows = []
    kodak_v2 = load(RES / "v2" / "per_image.csv", "kodak")
    kodak_m2 = load(RES / "m2" / "per_image.csv", "kodak")
    clic = load(RES / "v2" / "per_image.csv", "clic8_512crop")
    hold = load(RES / "m3_holdout" / "per_image.csv", "clic_holdout8_512crop")
    rows += [
        compare("Kodak 02-24: M2 a=1 vs baseline", kodak_m2, ("refiner", 1.0), ("refiner", 0.0)),
        compare("Kodak 02-24: v2 a=1 vs baseline", kodak_v2, ("refiner", 1.0), ("refiner", 0.0)),
        compare("Kodak 02-24: v2 no-knob a=1 vs baseline", kodak_v2, ("noknob", 1.0), ("refiner", 0.0)),
        compare("CLIC 8: v2 a=1 vs baseline", clic, ("refiner", 1.0), ("refiner", 0.0)),
        compare("CLIC holdout 8: v2 a=1 vs baseline", hold, ("refiner", 1.0), ("refiner", 0.0)),
        compare("CLIC holdout 8: blend 0.5 vs no-knob 0.5", hold, ("blend", 0.5), ("noknob", 0.5)),
    ]
    for q in (1, 3, 5):
        path = RES / "rates" / f"per_image_q{q}.csv"
        if path.exists():
            df = load(path, "kodak")
            rows.append(compare(f"Kodak 02-24 q{q}: v2 a=1 vs baseline", df, ("refiner", 1.0), ("refiner", 0.0)))
            rows.append(compare(f"Kodak 02-24 q{q}: blend 0.5 vs baseline", df, ("blend", 0.5), ("refiner", 0.0)))

    out = pd.DataFrame(rows)
    (RES / "stats").mkdir(parents=True, exist_ok=True)
    save_json(dict(method="paired percentile bootstrap over images", resamples=N_BOOT, seed=SEED,
                   rows=rows), RES / "stats" / "bootstrap.json")
    with open(RES / "stats" / "bootstrap.md", "w", encoding="utf-8") as f:
        f.write(out.to_markdown(index=False, floatfmt=".4f"))
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
