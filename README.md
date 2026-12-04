# Rate–Distortion–Perception Controllable Image Compression (CSE 681, Milestone 2)

A frozen `bmshj2018_hyperprior` (quality 3, MSE) codec plus a tiny knob-conditioned residual refiner (Stage A).
One bitstream is decoded once; the receiver picks α ∈ [0, 1] to move between fidelity (α = 0, exact baseline) and
perceptual similarity (α = 1).

```
x̂_α = clip[0,1]( x̂0 + s·α·tanh F_θ([x̂0, α·1]) ),  s = 0.10,  F_θ: Conv 4→32→32→3 (11.3k params)
L    = MSE(x, x̂_α) + β·α·LPIPS_alex(x, x̂_α),       α ∈ {0.25, 0.5, 1} during training
```

## Setup (Windows, CPU is enough)

```bash
python -m venv .venv
.venv/Scripts/activate            # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt   # pinned environment used for the reported results
```

**macOS/Linux (Terminal):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS/Linux, activation scripts are in `.venv/bin`, not `.venv/Scripts`.

## Data (not redistributed)

| Set | What we use | How to get it |
|---|---|---|
| DIV2K train | IDs 0001–0200 → 1,600 random 128² crops (refiner) + 400 separate 128² crops (baseline fine-tune) | `python src/download_div2k.py` (fetches only the needed files via HTTP range requests) |
| DIV2K valid | IDs 0801–0820 → 40 random 256² crops (β/epoch/baseline selection) | same script |
| Kodak | 24 images, full resolution → `data/kodak/kodimNN.png` | https://r0k.us/graphics/kodak/ |
| CLIC 2025 valid (= CLIC 2024 image test, 32 PNGs) | first 8 PNGs (lexicographic) → 512² centre crops | extract `clic2024_image_test.zip` (SHA-256 `F61A2EE3646D010F1ABCFD090AE3403546499B6E95924DEF4A34ECE76DBA0379`) into `data/clic_raw/` |

Crop coordinates, source filenames and SHA-256 hashes are written to `data/manifest_*.json` (seed 0).

## Run (in order)

```bash
cd src
python prepare_data.py             # crops + manifests                      (~2 min)
python finetune_baseline.py        # 200-step fine-tune, pick by val R+λ·255²·MSE (~2 min)
python train_refiner.py --epochs 5 --ablation   # β screen, Stage A, no-knob ablation (~25 min CPU)
python evaluate.py --ablation      # Kodak (+CLIC if present), α ∈ {0, 0.5, 1}   (~3 min)
```

Outputs: `outputs/baseline_selection.json`, `outputs/refiner_selection.json`, selected models in
`outputs/checkpoints/`, and intermediate epoch and screening checkpoints in `outputs/checkpoints/archive/`.
Evaluation tables and figures are grouped by model in `outputs/results/m2/`, `outputs/results/v2/`, and
`outputs/results/v2u/`; reconstructions remain in `outputs/recons/`, `outputs/recons_v2/`, and
`outputs/recons_v2u/`.

To repeat the improvement grid, or evaluate a named model:

```bash
python train_refiner.py --grid-screen
python train_refiner.py --grid-screen --grid-betas 0.1 --grid-s 0.25 --grid-hidden 64 --grid-depth 3 6
python evaluate.py --name v2 --ablation --alphas 0 0.25 0.5 0.75 1
python realism.py --recons ../outputs/recons_v2 --alphas 0 0.25 0.5 0.75 1 --out ../outputs/results/v2/realism_kid.json
python make_figures.py
```

## Implementation notes

- **Actual rate**: each image is encoded once into a real file (header: size, quality, knob byte, stream lengths;
  payload: main + hyper-latent strings). `bpp_file` counts header + payload + 1 knob byte over the *unpadded* H·W;
  `bpp_payload` counts strings only. Inputs are replicate-padded to a multiple of 64 and cropped back before metrics.
- **Same bitstream for all α**: the decoded x̂0 is reused for every α, so all α settings have identical rate.
  The decoder is re-run once to check that decoding is deterministic.
- **Metrics**: RGB in [0,1]; PSNR = 10·log10(1/MSE); 5-scale MS-SSIM (`pytorch-msssim`); LPIPS-Alex with inputs in [−1,1].
- **Selection rules** (DIV2K valid only): baseline = original vs fine-tuned by rate–MSE loss; β and epoch = lowest
  LPIPS at α = 1 subject to ≤ 1 dB mean PSNR drop.
- **Ablation**: same refiner without the knob input channel but keeping the outer α multiplier.
- Kodak 01 was used in an earlier pilot, so it is reported separately; the primary aggregate is Kodak 02–24.

## Demo: try the knob on any image

```bash
cd src
python demo.py --image ../data/kodak/kodim23.png --alpha 0 0.5 1   # saves outputs/demo/*_alphaX.png + .bin, prints metrics
python demo.py --image ../data/kodak/kodim23.png --interactive      # window with an alpha slider (0 = baseline, 1 = most perceptual)
python demo.py --image ../data/kodak/kodim23.png --interactive --full  # same, but whole image instead of a zoomed crop
python demo.py --image ../data/kodak/kodim23.png --interactive --model v2
python demo.py --image ../data/kodak/kodim23.png --interactive --model v2 --noknob
python demo.py --image ../data/kodak/kodim23.png --interactive --model v2u
```

The image is encoded once into `outputs/demo/<name>.bin`; alpha is applied only at decode time.
