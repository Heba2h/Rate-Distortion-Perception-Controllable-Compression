"""Report figures: model comparison on the PSNR-LPIPS plane and KID vs alpha (Kodak 02-24)."""
import json

from common import OUT, ROOT  # first: sets cache dirs

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG = ROOT / "report" / "figures"

MODELS = [  # (label, results dir, variant, style)
    ("M2 refiner (11k params)", "m2", "refiner", "o:"),
    ("v2 refiner (152k)", "v2", "refiner", "o-"),
    ("v2u refiner (continuous $\\alpha$)", "v2u", "refiner", "^-"),
    ("v2 no-knob ablation", "v2", "noknob", "s--"),
]
PRIMARY = "kodak_02-24 (primary)"


def rows(res, variant):
    s = pd.read_csv(OUT / "results" / res / "summary.csv")
    s = s[s.group == PRIMARY]
    base = s[(s.variant == "refiner") & (s.alpha == 0)]
    return pd.concat([base, s[(s.variant == variant) & (s.alpha > 0)]]).sort_values("alpha")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, res, variant, style in MODELS:
        s = rows(res, variant)
        ax1.plot(s.psnr, s.lpips, style, label=label, ms=5)
        for _, r in s.iterrows():
            if r.alpha in (0.5, 1.0) or (r.alpha == 0 and res == "m2"):
                ax1.annotate(f"{r.alpha:g}", (r.psnr, r.lpips), textcoords="offset points", xytext=(4, 3), fontsize=7)
    ax1.set_xlabel("PSNR (dB) $\\rightarrow$")
    ax1.set_ylabel("LPIPS-Alex $\\downarrow$")
    ax1.set_title("Kodak 02-24, fixed rate 0.311 bpp (labels: $\\alpha$)", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    for label, res, _, style in MODELS[:3]:
        k = json.load(open(OUT / "results" / res / "realism_kid.json"))["results"]
        a = [r["alpha"] for r in k]
        ax2.errorbar(a, [r["kid_x1000"] for r in k], yerr=[r["kid_std_x1000"] for r in k], fmt=style, capsize=3, label=label, ms=5)
    ax2.set_xlabel("knob $\\alpha$")
    ax2.set_ylabel("KID $\\times 10^3$ $\\downarrow$ (128$^2$ patches)")
    ax2.set_title("Distribution-level realism, Kodak 02-24", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=200)
    print("wrote", FIG / "model_comparison.png")


if __name__ == "__main__":
    main()
