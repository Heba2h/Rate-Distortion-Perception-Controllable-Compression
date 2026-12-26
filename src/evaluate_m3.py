"""Evaluate v2, its no-knob ablation and endpoint blending on eight held-out CLIC crops."""
import platform

import torch

from common import DATA, OUT, ROOT, center_crop, load_json, load_rgb, save_json, sha256
from evaluate import plot, plt, run, summarize

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
DATASET = "clic_holdout8_512crop"


def prepare_holdout():
    raw = DATA / "clic_raw"
    original = load_json(DATA / "manifest_clic.json")
    seen_paths = {row["relative_path"] for row in original}
    seen_hashes = {row["sha256"] for row in original}
    sources = sorted(raw.rglob("*.png"), key=lambda p: p.relative_to(raw).as_posix())
    if len(original) != 8 or len(sources) < 16:
        raise ValueError("Expected the M2 CLIC manifest and at least 16 original CLIC images.")
    if {p.relative_to(raw).as_posix() for p in sources[:8]} != seen_paths:
        raise ValueError("CLIC source order does not match the M2 manifest.")

    selected = sources[8:16]
    crops = DATA / "clic_m3_holdout"
    crops.mkdir(parents=True, exist_ok=True)
    manifest = []
    for src in selected:
        relative = src.relative_to(raw).as_posix()
        digest = sha256(src)
        if relative in seen_paths or digest in seen_hashes:
            raise ValueError(f"Holdout image overlaps the M2 subset: {relative}")
        image = load_rgb(src)
        if image.width < 512 or image.height < 512:
            raise ValueError(f"Image is smaller than the 512x512 crop: {relative}")
        crop = crops / src.name
        center_crop(image, 512).save(crop)
        manifest.append(dict(relative_path=relative, sha256=digest, crop="center 512x512"))
    save_json(manifest, DATA / "manifest_clic_m3_holdout.json")
    return [crops / src.name for src in selected]


def main():
    images = prepare_holdout()
    result_dir = OUT / "results" / "m3_holdout"
    result_dir.mkdir(parents=True, exist_ok=True)
    df = run(ALPHAS, True, "v2", OUT / "recons_m3", image_sets={DATASET: images}, with_blend=True)
    df.to_csv(result_dir / "per_image.csv", index=False)
    summary = summarize(df)
    summary.to_csv(result_dir / "summary.csv", index=False)
    with open(result_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary.to_markdown(index=False, floatfmt=".4f"))
    plot(summary, result_dir / "tradeoff.png")
    save_json(dict(device="cpu", torch=torch.__version__, threads=torch.get_num_threads(),
                   python=platform.python_version(), processor=platform.processor(),
                   checkpoints={p.name: sha256(p) for p in [
                       OUT / "checkpoints" / "baseline_frozen.pth",
                       OUT / "checkpoints" / "refiner_v2_selected.pth",
                       OUT / "checkpoints" / "refiner_v2_noknob_selected.pth",
                   ] if p.exists()}), result_dir / "environment.json")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for variant, label in [("refiner", "v2 conditioned"), ("noknob", "v2 no-knob"),
                           ("blend", "v2 endpoint blend")]:
        rows = summary[(summary.variant == variant) | ((summary.variant == "refiner") & (summary.alpha == 0))]
        rows = rows.drop_duplicates("alpha").sort_values("alpha")
        axes[0].plot(rows.alpha, rows.lpips, "o-", label=label)
        axes[1].plot(rows.alpha, rows.mean_abs_delta * 255, "o-", label=label)
    axes[0].set_ylabel("LPIPS (lower is better)")
    axes[1].set_ylabel("Mean absolute change from baseline (1/255)")
    for ax in axes:
        ax.set_xlabel("slider position")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(result_dir / "control_response.png", dpi=180)
    fig.savefig(ROOT / "report" / "figures" / "m3_control_response.png", dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
