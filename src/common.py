import hashlib
import json
import os
import random
import struct
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Keep pretrained weights and tool caches inside the project folder, not the user profile.
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DATA = ROOT / "data"
OUT = ROOT / "outputs"
SEED = 0
QUALITY = 3
LMBDA = 0.0067  # CompressAI lambda for bmshj2018_hyperprior quality 3
PAD_MULT = 64
DEVICE = torch.device("cpu")


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def to_tensor(img):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def to_pil(x):
    arr = (x.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def center_crop(img, size):
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def pad(x, mult=PAD_MULT):
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    return (F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x), (h, w)


def unpad(x, hw):
    return x[..., : hw[0], : hw[1]]


def load_codec(state_path=None, quality=QUALITY):
    from compressai.zoo import bmshj2018_hyperprior

    net = bmshj2018_hyperprior(quality=quality, metric="mse", pretrained=True)
    if state_path is not None:
        net.load_state_dict(torch.load(state_path, map_location="cpu"))
    net.update(force=True)
    net.quality = quality
    return net.eval().to(DEVICE)


BASELINE = OUT / "checkpoints" / "baseline_frozen.pth"


def load_baseline():
    """Load the selected frozen codec.

    The selection step chose the original pretrained weights, so if the (Git-ignored) checkpoint
    is missing, the identical CompressAI weights are downloaded instead.
    """
    if BASELINE.exists():
        return load_codec(BASELINE)
    selection = OUT / "baseline_selection.json"
    if selection.exists() and load_json(selection).get("chosen") == "original":
        return load_codec()
    raise FileNotFoundError(f"{BASELINE} is missing; run finetune_baseline.py to recreate it.")


# ---------- Bitstream container ----------
# Header: magic(2) H(2) W(2) quality(1) knob(1) nstreams(1) zshape(4) + len(4) per stream
MAGIC = b"RD"


def pack_bitstream(strings, zshape, hw, alpha_byte=0, quality=QUALITY):
    header = MAGIC + struct.pack(">HHBBB", hw[0], hw[1], quality, alpha_byte, len(strings))
    header += struct.pack(">HH", *zshape)
    header += b"".join(struct.pack(">I", len(s[0])) for s in strings)
    payload = b"".join(s[0] for s in strings)
    return header + payload, len(header), len(payload)


def unpack_bitstream(blob):
    assert blob[:2] == MAGIC
    h, w, _, a, n = struct.unpack(">HHBBB", blob[2:9])
    zs = struct.unpack(">HH", blob[9:13])
    off = 13
    lens = []
    for _ in range(n):
        lens.append(struct.unpack(">I", blob[off : off + 4])[0])
        off += 4
    strings = []
    for L in lens:
        strings.append([blob[off : off + L]])
        off += L
    return strings, zs, (h, w), a


@torch.no_grad()
def encode(net, x):
    xp, hw = pad(x)
    out = net.compress(xp)
    return pack_bitstream(out["strings"], tuple(out["shape"]), hw, quality=getattr(net, "quality", QUALITY))


@torch.no_grad()
def decode(net, blob):
    strings, zs, hw, _ = unpack_bitstream(blob)
    x = net.decompress(strings, list(zs))["x_hat"]
    return unpad(x, hw).clamp(0, 1)


# ---------- Stage A refiner ----------
class Refiner(nn.Module):
    """x_alpha = clip(x0 + s*alpha*tanh(F([x0, alpha*1]))). use_knob=False is the no-conditioning ablation."""

    def __init__(self, hidden=32, s=0.10, use_knob=True, depth=3):
        super().__init__()
        self.s = s
        self.use_knob = use_knob
        self.c1 = nn.Conv2d(4 if use_knob else 3, hidden, 3, padding=1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        # extra hidden layers for depth > 3 (empty by default, so 3-layer checkpoints load unchanged)
        self.extra = nn.ModuleList(nn.Conv2d(hidden, hidden, 3, padding=1) for _ in range(depth - 3))
        self.c3 = nn.Conv2d(hidden, 3, 3, padding=1)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, x0, alpha):
        if not torch.is_tensor(alpha):
            alpha = torch.full((x0.shape[0],), float(alpha), device=x0.device)
        a = alpha.view(-1, 1, 1, 1).to(x0)
        inp = torch.cat([x0, a.expand(-1, 1, *x0.shape[-2:])], 1) if self.use_knob else x0
        h = F.relu(self.c1(inp))
        h = F.relu(self.c2(h))
        for conv in self.extra:
            h = h + F.relu(conv(h))
        return (x0 + self.s * a * torch.tanh(self.c3(h))).clamp(0, 1)


def blend_refinement(x0, refined, alpha):
    """Interpolate between the baseline and a fully refined reconstruction."""
    if alpha == 0:
        return x0
    if alpha == 1:
        return refined
    return x0 + alpha * (refined - x0)


def load_refiner(name="", noknob=False):
    """Load refiner_<name>_[noknob_]selected.pth with its saved config ('' = Milestone 2 model)."""
    stem = f"refiner_{name + '_' if name else ''}{'noknob_' if noknob else ''}selected"
    cfg_path = OUT / "checkpoints" / f"{stem}.json"
    cfg = load_json(cfg_path) if cfg_path.exists() else {}
    model = Refiner(hidden=cfg.get("hidden", 32), s=cfg.get("s", 0.10), depth=cfg.get("depth", 3), use_knob=not noknob)
    model.load_state_dict(torch.load(OUT / "checkpoints" / f"{stem}.pth"))
    return model.eval()


# ---------- Metrics ----------
_lpips = None


def lpips_model():
    global _lpips
    if _lpips is None:
        import lpips

        _lpips = lpips.LPIPS(net="alex", verbose=False).eval().to(DEVICE)
        for p in _lpips.parameters():
            p.requires_grad_(False)
    return _lpips


def lpips_fn(x, y):
    """x, y in [0,1]; LPIPS expects [-1,1]."""
    return lpips_model()(x * 2 - 1, y * 2 - 1).mean()


def psnr(x, y):
    mse = F.mse_loss(x, y).item()
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def ms_ssim(x, y):
    from pytorch_msssim import ms_ssim as _m

    return _m(x, y, data_range=1.0).item()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
