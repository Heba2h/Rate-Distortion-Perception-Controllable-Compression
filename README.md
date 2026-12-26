# Rate–Distortion–Perception Controllable Image Compression (CSE 681, Milestone 2)

A frozen `bmshj2018_hyperprior` (quality 3, MSE) codec plus a tiny knob-conditioned residual refiner (Stage A).
One bitstream is decoded once; the receiver picks α ∈ [0, 1] to move between fidelity (α = 0, exact baseline) and
perceptual similarity (α = 1).

```
x̂_α = clip[0,1]( x̂0 + s·α·tanh F_θ([x̂0, α·1]) ),  s = 0.10,  F_θ: Conv 4→32→32→3 (11.3k params)
L    = MSE(x, x̂_α) + β·α·LPIPS_alex(x, x̂_α),       α ∈ {0.25, 0.5, 1} during training
```

## Setup (Windows/Linux/macOS, CPU is enough)

Run these commands from the cloned project root. The improvements are on
`feature/controllable-refiner-improvements`; switch to that branch if your clone opened on `main`:

```bash
git switch feature/controllable-refiner-improvements
```

The `.venv` virtual environment is not included in Git. Create it on each computer rather than
copying it between Windows and macOS. Project scripts are in `src/`, not inside `.venv`.
The reported environment used Python 3.12.5; installation on macOS has not been validated.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**macOS/Linux (Terminal):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS/Linux, activation scripts are in `.venv/bin`, not `.venv/Scripts`.
On macOS, use the standard package index above rather than the Windows/Linux CPU wheel index.
The current implementation runs on CPU.

## Test without training

You do not need DIV2K or the training steps below to try the demo:

1. Complete setup above.
2. Obtain `baseline_frozen.pth` from the project owner and place it in `outputs/checkpoints/`.
   This selected codec checkpoint is excluded from Git, so a fresh clone does not contain it.
3. Keep the selected refiner `.pth` files and accompanying `.json` configurations in
   `outputs/checkpoints/`; these are included on the feature branch.
4. Supply your own image and run from the project root:

```bash
python src/demo.py --image "path/to/image.png" --interactive --model v2
```

Replace the example image path with a real path on your computer. On Windows, use a Windows path
such as `"C:\Images\photo.png"`. The first run may download pretrained codec and LPIPS/AlexNet
weights, so internet access may be required. No training is performed by this command.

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

For the M3 holdout evaluation, first put all 32 CLIC source PNGs in `data/clic_raw/` and prepare
the M2 CLIC manifest with `prepare_data.py`. Then run `python src/evaluate_m3.py` from the project
root. It evaluates the next eight lexicographically ordered images as 512×512 center crops and
writes a manifest, per-image scores, summaries, checkpoint hashes and plots. These are new images
from the same CLIC collection, not an independent dataset.

Further M3 analyses (run from `src/`, after the holdout evaluation):

```bash
python evaluate_rates.py   # Kodak at codec qualities 1, 3, 5 with the q3-trained v2 refiner (~15 min CPU)
python stats.py            # paired bootstrap 95% intervals -> outputs/results/stats/
python realism.py --recons ../outputs/recons_rates/q3_blend --alphas 0.25 0.5 0.75 1 --out ../outputs/results/rates/kid_blend_q3.json
```

Quality 1 and 5 use the pretrained CompressAI weights (downloaded on first use); nothing is retrained.

## Implementation notes

- **Actual rate**: each image is encoded once into a real file (header: size, quality, reserved knob byte, stream
  lengths; payload: main + hyper-latent strings). `bpp_file` counts all file bytes once over the *unpadded* H·W;
  `bpp_payload` counts strings only. Historical M2 CSVs counted the reserved knob byte twice in `bpp_file`;
  the M2 report corrected that overcount. Inputs are replicate-padded to a multiple of 64 and cropped back before metrics.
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
python demo.py --image ../data/kodak/kodim23.png --interactive --model v2 --linear-blend
python demo.py --image ../data/kodak/kodim23.png --interactive --model v2 --alpha 0.5 --snapshot ../outputs/demo/snapshots
```

The image is encoded once into `outputs/demo/<name>.bin`; alpha is applied only at decode time.
The optional `--linear-blend` mode interpolates between the baseline and the selected model's
alpha=1 output. It requires no retraining and gives linearly scaled pixel changes, but does not
guarantee linear or monotonic perceptual metrics. The default conditioned mode is unchanged.
`--snapshot DIR` saves the slider window at each `--alpha` value instead of opening it (used for the report figures).
