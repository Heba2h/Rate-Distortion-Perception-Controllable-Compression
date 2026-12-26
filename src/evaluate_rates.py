"""Evaluate the quality-3-trained v2 refiner and endpoint blend at three codec rates on Kodak (no retraining)."""
import platform

import torch

from common import DATA, OUT, QUALITY, save_json
from evaluate import plt, run, summarize

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
QUALITIES = [1, QUALITY, 5]
PRIMARY = "kodak_02-24 (primary)"


def main():
    res = OUT / "results" / "rates"
    res.mkdir(parents=True, exist_ok=True)
    kodak = sorted((DATA / "kodak").glob("kodim*.png"))
    frames = []
    for q in QUALITIES:
        print(f"--- quality {q} ---", flush=True)
        df = run(ALPHAS, False, "v2", OUT / "recons_rates" / f"q{q}", image_sets={"kodak": kodak}, with_blend=True,
                 quality=None if q == QUALITY else q)
        df["quality"] = q
        df.to_csv(res / f"per_image_q{q}.csv", index=False)
        s = summarize(df)
        s["quality"] = q
        frames.append(s)
    import pandas as pd

    summary = pd.concat(frames)
    summary.to_csv(res / "summary.csv", index=False)
    with open(res / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary[summary.group == PRIMARY].to_markdown(index=False, floatfmt=".4f"))
    save_json(dict(device="cpu", torch=torch.__version__, threads=torch.get_num_threads(),
                   python=platform.python_version(), qualities=QUALITIES), res / "environment.json")

    p = summary[summary.group == PRIMARY]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for q, d in p.groupby("quality"):
        for v, style, label in [("refiner", "o-", "conditioned"), ("blend", "^--", "blend")]:
            s = d[(d.variant == v) | ((d.variant == "refiner") & (d.alpha == 0))].drop_duplicates("alpha").sort_values("alpha")
            ax.plot(s.psnr, s.lpips, style, ms=4, label=f"q{q} ({s.bpp_file.iloc[0]:.3f} bpp) {label}")
    ax.set_xlabel("PSNR (dB)")
    ax.set_ylabel("LPIPS-Alex (lower is better)")
    ax.set_title("Kodak 02-24: v2 at three codec rates (trained at q3 only)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(res / "rates.png", dpi=180)
    fig.savefig(OUT.parent / "report" / "figures" / "m3_rates.png", dpi=180)
    print(p[["quality", "variant", "alpha", "bpp_file", "psnr", "ms_ssim", "lpips", "frac_lpips_improved"]].to_string(index=False))


if __name__ == "__main__":
    main()
