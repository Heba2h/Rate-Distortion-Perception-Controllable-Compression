"""Demo: compress one image once, then decode it at any knob value alpha.

  python demo.py --image ../data/kodak/kodim23.png --alpha 0.7      # saves PNGs + prints metrics
  python demo.py --image ../data/kodak/kodim23.png --interactive    # window with an alpha slider
"""
import argparse
from pathlib import Path

import torch

from common import (OUT, blend_refinement, decode, encode, load_codec, load_refiner, load_rgb, lpips_fn, ms_ssim, psnr,
                    to_pil, to_tensor)


def load_models(name="", noknob=False):
    return load_codec(OUT / "checkpoints" / "baseline_frozen.pth"), load_refiner(name, noknob)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 0.5, 1.0], help="knob value(s) in [0, 1]")
    ap.add_argument("--interactive", action="store_true", help="open a window with an alpha slider")
    ap.add_argument("--crop", type=int, nargs=2, metavar=("X", "Y"), help="top-left of the zoomed crop (default: centre)")
    ap.add_argument("--crop-size", type=int, default=128, help="zoomed crop size in pixels")
    ap.add_argument("--full", action="store_true", help="show the whole image instead of a zoomed crop")
    ap.add_argument("--gain", type=float, default=10, help="amplification of the difference map")
    ap.add_argument("--out", default=str(OUT / "demo"))
    ap.add_argument("--model", default="", choices=["", "v2", "v2u"], help="refiner: '' = Milestone 2, 'v2' = larger refiner (best), 'v2u' = v2 trained with continuous alpha")
    ap.add_argument("--noknob", action="store_true", help="use the no-knob ablation of the chosen model ('' or 'v2')")
    ap.add_argument("--linear-blend", action="store_true",
                    help="linearly blend the baseline with the model's alpha=1 output")
    ap.add_argument("--snapshot", metavar="DIR",
                    help="with --interactive: save the demo window at each --alpha value instead of opening it")
    args = ap.parse_args()

    net, ref = load_models(args.model, args.noknob)
    x = to_tensor(load_rgb(args.image))
    H, W = x.shape[-2:]

    # Sender: encode once and write the real bitstream file.
    blob, _, _ = encode(net, x)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    (out / f"{stem}.bin").write_bytes(blob)
    print(f"{stem}: {W}x{H}, bitstream {len(blob)} bytes = {8 * len(blob) / (H * W):.4f} bpp -> {out / (stem + '.bin')}")

    # Receiver: decode the same file once; the knob only affects the refiner.
    x0 = decode(net, (out / f"{stem}.bin").read_bytes())
    endpoint = ref(x0, 1.0) if args.linear_blend else None

    def refine(a):
        if a == 0:
            return x0
        if endpoint is not None:
            return blend_refinement(x0, endpoint, a)
        return ref(x0, a)

    if args.interactive:
        if args.snapshot:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.widgets import Slider

        # Zoomed crop so texture changes are visible (the knob changes pixels by ~1/255 on average).
        cs = min(args.crop_size, H, W)
        cw = ch = cs
        if args.full:
            cx, cy, cw, ch = 0, 0, W, H
        elif args.crop:
            cx, cy = args.crop
        else:
            # default: the crop where alpha=1 changes the image most
            d1 = (refine(1.0) - x0).abs().mean(1, keepdim=True)
            pooled = torch.nn.functional.avg_pool2d(d1, cs, stride=max(1, cs // 4))
            iy, ix = divmod(int(pooled.flatten().argmax()), pooled.shape[-1])
            cx, cy = ix * max(1, cs // 4), iy * max(1, cs // 4)
        crop = lambda t: np.asarray(to_pil(t[..., cy : cy + ch, cx : cx + cw]))
        view = "full image" if args.full else f"zoom {cw}x{ch} at {cx},{cy}"

        fig, axes = plt.subplots(2, 2, figsize=(12, 11))
        fig.subplots_adjust(bottom=0.08, top=0.95, hspace=0.12, wspace=0.05)
        (a_org, a_base), (a_cur, a_diff) = axes
        for ax in axes.flat:
            ax.axis("off")
        a_org.imshow(crop(x), interpolation="nearest"), a_org.set_title(f"original ({view})")
        a_base.imshow(crop(x0), interpolation="nearest"), a_base.set_title("α = 0 (baseline, same bitstream)")
        im_cur = a_cur.imshow(crop(x0), interpolation="nearest")
        im_diff = a_diff.imshow(np.zeros((H, W)), cmap="magma", vmin=0, vmax=1)
        if not args.full:
            a_diff.add_patch(plt.Rectangle((cx, cy), cw, ch, fill=False, ec="cyan", lw=1))
        slider = Slider(fig.add_axes([0.25, 0.03, 0.5, 0.025]), "knob α", 0.0, 1.0, valinit=0.0, valstep=0.05)

        def update(a):
            with torch.no_grad():
                y = refine(a)
                a_cur.set_title(f"α = {a:.2f}   PSNR {psnr(y, x):.2f} dB   LPIPS {lpips_fn(y, x).item():.4f}")
            d = (y - x0).abs().mean(1)[0].numpy() * 255
            a_diff.set_title(f"|α-image − baseline| ×{args.gain} (mean {d.mean():.2f}/255, max {d.max():.0f}/255)")
            im_cur.set_data(crop(y))
            im_diff.set_data(np.clip(d * args.gain / 255, 0, 1))
            fig.canvas.draw_idle()

        slider.on_changed(update)
        update(0.0)
        if args.snapshot:
            snap = Path(args.snapshot)
            snap.mkdir(parents=True, exist_ok=True)
            mode = "blend" if args.linear_blend else ("noknob" if args.noknob else "conditioned")
            for a in args.alpha:
                slider.set_val(a)
                path = snap / f"{stem}_{args.model or 'm2'}_{mode}_alpha{a:.2f}.png"
                fig.savefig(path, dpi=80)
                print("saved", path)
            plt.close(fig)
            return
        plt.show()
        return

    for a in args.alpha:
        assert 0.0 <= a <= 1.0, "alpha must be in [0, 1]"
        y = refine(a)
        path = out / f"{stem}_alpha{a:.2f}.png"
        to_pil(y).save(path)
        print(f"  alpha={a:.2f}  PSNR {psnr(y, x):.2f} dB  MS-SSIM {ms_ssim(y, x):.4f}  LPIPS {lpips_fn(y, x).item():.4f}  -> {path}")


if __name__ == "__main__":
    main()
