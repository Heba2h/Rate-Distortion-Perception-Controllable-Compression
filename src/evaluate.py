"""Milestone 2 evaluation: encode once per image, decode once, apply refiner at several alphas on the same bitstream."""
import argparse
import platform

from common import (DATA, OUT, Timer, blend_refinement, load_refiner, decode, encode, load_codec, load_json, load_rgb,
                    lpips_fn, ms_ssim, psnr, save_json, to_pil, to_tensor)  # first: sets cache dirs

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageDraw

KNOB_BYTES = 1  # stored alpha metadata


def datasets():
    sets = {"kodak": sorted((DATA / "kodak").glob("kodim*.png"))}
    clic = sorted((DATA / "clic_crops").glob("*.png"))
    if clic:
        sets["clic8_512crop"] = clic
    return sets


@torch.no_grad()
def run(alphas, with_ablation, name, recon_dir, image_sets=None, with_blend=False, quality=None):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if quality is None:
        net = load_codec(OUT / "checkpoints" / "baseline_frozen.pth")
    else:
        net = load_codec(quality=quality)
    ref = load_refiner(name)
    variants = [("refiner", ref, a) for a in alphas]
    if with_ablation:
        ab = load_refiner(name, noknob=True)
        variants += [("noknob", ab, a) for a in alphas if a > 0]
    if with_blend:
        variants += [("blend", ref, a) for a in alphas if a > 0]

    rows = []
    for ds, files in (datasets() if image_sets is None else image_sets).items():
        for f in files:
            x = to_tensor(load_rgb(f))
            H, W = x.shape[-2:]
            with Timer() as te:
                blob, hdr, payload = encode(net, x)
            with Timer() as td:
                x0 = decode(net, blob)
            assert x0.shape == x.shape
            # round-trip check: decoding the same bitstream again is bit-exact
            assert torch.equal(decode(net, blob), x0)
            for name, model, a in variants:
                with Timer() as tr:
                    if name == "blend":
                        y = blend_refinement(x0, model(x0, 1.0), a)
                    else:
                        y = model(x0, a) if a > 0 else x0
                rows.append(dict(
                    dataset=ds, image=f.name, variant=name, alpha=a, H=H, W=W,
                    bytes_payload=payload, bytes_header=hdr, bytes_knob=KNOB_BYTES,
                    bpp_payload=8 * payload / (H * W), bpp_file=8 * len(blob) / (H * W),
                    psnr=psnr(y, x), ms_ssim=ms_ssim(y, x), lpips=lpips_fn(y, x).item(),
                    mean_abs_delta=(y - x0).abs().mean().item(),
                    encode_s=te.dt, decode_s=td.dt, refine_s=tr.dt, total_decode_s=td.dt + tr.dt,
                ))
                if name == "refiner":
                    d = recon_dir / ds
                    d.mkdir(parents=True, exist_ok=True)
                    to_pil(y).save(d / f"{f.stem}_a{a:.2f}.png")
                elif name == "blend":
                    d = recon_dir.with_name(recon_dir.name + "_blend") / ds
                    d.mkdir(parents=True, exist_ok=True)
                    to_pil(y).save(d / f"{f.stem}_a{a:.2f}.png")
            print(ds, f.name, "bpp=%.4f" % rows[-1]["bpp_file"], " ".join(
                f"a{r['alpha']}:{r['psnr']:.2f}/{r['lpips']:.4f}" for r in rows if r["image"] == f.name and r["variant"] == "refiner"))
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    groups = {
        "kodak_02-24 (primary)": df[(df.dataset == "kodak") & (df.image != "kodim01.png")],
        "kodak_01 (pilot-exposed)": df[(df.dataset == "kodak") & (df.image == "kodim01.png")],
        "kodak_all24 (secondary, includes pilot-exposed 01)": df[df.dataset == "kodak"],
        "clic8_512crop": df[df.dataset == "clic8_512crop"],
    }
    for dataset in df.dataset.unique():
        if dataset not in ("kodak", "clic8_512crop"):
            groups[dataset] = df[df.dataset == dataset]
    for g, d in groups.items():
        if d.empty:
            continue
        base = d[(d.variant == "refiner") & (d.alpha == 0)].set_index("image")
        for (v, a), s in d.groupby(["variant", "alpha"]):
            m = s.mean(numeric_only=True)
            improved = (s.set_index("image").lpips < base.lpips.reindex(s.image)).mean() if a > 0 else float("nan")
            out.append(dict(group=g, variant=v, alpha=a, n=len(s), bpp_file=m.bpp_file, bpp_payload=m.bpp_payload,
                            psnr=m.psnr, ms_ssim=m.ms_ssim, lpips=m.lpips, frac_lpips_improved=improved,
                            mean_abs_delta=m.mean_abs_delta,
                            decode_s=m.decode_s, refine_s=m.refine_s, total_decode_s=m.total_decode_s))
    return pd.DataFrame(out)


def plot(summary, path):
    groups = [g for g in summary.group.unique() if "all24" not in g and "kodak_01" not in g]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.2), squeeze=False)
    for ax, g in zip(axes[0], groups):
        for v, mk in [("refiner", "o-"), ("noknob", "s--"), ("blend", "^-.")]:
            s = summary[(summary.group == g) & ((summary.variant == v) | ((summary.alpha == 0) & (v != "refiner")))].sort_values("alpha")
            if v != "refiner" and len(s) <= 1:
                continue
            label = {"refiner": "conditioned refiner", "noknob": "no-knob ablation", "blend": "endpoint blend"}[v]
            ax.plot(s.psnr, s.lpips, mk, label=label)
            for _, r in s.iterrows():
                ax.annotate(f"α={r.alpha:g}", (r.psnr, r.lpips), textcoords="offset points", xytext=(5, 4), fontsize=8)
        bpp = summary[summary.group == g].bpp_file.iloc[0]
        ax.set_title(f"{g}\n(fixed rate, {bpp:.3f} bpp)", fontsize=10)
        ax.set_xlabel("PSNR (dB) →")
        ax.set_ylabel("LPIPS-Alex ↓")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def crops_figure(alphas, path, recon_dir, items=(("kodim05.png", 300, 150), ("kodim15.png", 260, 120), ("kodim23.png", 200, 80)), size=160):
    """Matched crops: original vs each alpha on the same bitstream."""
    cols = ["original"] + [f"a{a:.2f}" for a in alphas]
    scale = 2
    tile = size * scale
    canvas = Image.new("RGB", (tile * len(cols), (tile + 20) * len(items)), "white")
    dr = ImageDraw.Draw(canvas)
    for r, (name, x, y) in enumerate(items):
        stem = name[:-4]
        for c, col in enumerate(cols):
            p = DATA / "kodak" / name if col == "original" else recon_dir / "kodak" / f"{stem}_{col}.png"
            im = Image.open(p).convert("RGB").crop((x, y, x + size, y + size)).resize((tile, tile), Image.NEAREST)
            canvas.paste(im, (c * tile, r * (tile + 20) + 20))
            label = col if col == "original" else f"alpha={float(col[1:]):g}"
            dr.text((c * tile + 5, r * (tile + 20) + 4), f"{stem} {label}", fill="black")
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--name", default="", help="refiner run name ('' = Milestone 2)")
    args = ap.parse_args()

    sfx = f"_{args.name}" if args.name else ""
    res, recon_dir = OUT / "results" / (args.name or "m2"), OUT / f"recons{sfx}"
    res.mkdir(parents=True, exist_ok=True)
    df = run(args.alphas, args.ablation, args.name, recon_dir)
    df.to_csv(res / "per_image.csv", index=False)
    summary = summarize(df)
    summary.to_csv(res / "summary.csv", index=False)
    with open(res / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary.to_markdown(index=False, floatfmt=".4f"))
    save_json(dict(device="cpu", torch=torch.__version__, threads=torch.get_num_threads(), python=platform.python_version(),
                   processor=platform.machine()), res / "environment.json")
    plot(summary, res / "tradeoff.png")
    crops_figure(args.alphas, res / "qualitative_crops.png", recon_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
