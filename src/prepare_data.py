"""Extract the DIV2K subsets, sample deterministic crops and write manifests (filenames, coords, hashes)."""
import zipfile

import numpy as np

from common import DATA, SEED, center_crop, load_rgb, save_json, sha256

TRAIN_IDS = range(1, 201)
VALID_IDS = range(801, 821)


def extract(zip_path, ids, dst):
    dst.mkdir(parents=True, exist_ok=True)
    wanted = {f"{i:04d}.png" for i in ids}
    if all((dst / w).exists() for w in wanted):
        return
    if not zip_path.exists():
        raise SystemExit(f"DIV2K images are missing from {dst}. Run `python download_div2k.py` first.")
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.rsplit("/", 1)[-1]
            if name in wanted and not (dst / name).exists():
                (dst / name).write_bytes(z.read(info))
    missing = [w for w in wanted if not (dst / w).exists()]
    assert not missing, f"missing from {zip_path.name}: {missing[:5]}"


def random_crops(src_dir, ids, n, size, rng, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in ids:
        src = src_dir / f"{i:04d}.png"
        img = load_rgb(src)
        w, h = img.size
        src_hash = sha256(src)
        for k in range(n):
            x, y = int(rng.integers(0, w - size + 1)), int(rng.integers(0, h - size + 1))
            name = f"{tag}_{i:04d}_{k}.png"
            img.crop((x, y, x + size, y + size)).save(out_dir / name)
            rows.append(dict(crop=name, source=src.name, source_sha256=src_hash, x=x, y=y, size=size))
    return rows


def main():
    zips = DATA / "zips"
    tr_dir, va_dir = DATA / "div2k" / "train", DATA / "div2k" / "valid"
    extract(zips / "DIV2K_train_HR.zip", TRAIN_IDS, tr_dir)
    extract(zips / "DIV2K_valid_HR.zip", VALID_IDS, va_dir)

    rng = np.random.default_rng(SEED)
    crops = DATA / "crops"
    refiner = random_crops(tr_dir, TRAIN_IDS, 8, 128, rng, crops / "refiner_train", "rt")
    baseline = random_crops(tr_dir, TRAIN_IDS, 2, 128, rng, crops / "baseline_ft", "bf")
    valid = random_crops(va_dir, VALID_IDS, 2, 256, rng, crops / "valid", "va")
    save_json(dict(seed=SEED, refiner_train=refiner, baseline_ft=baseline, valid=valid), DATA / "manifest_div2k.json")

    kodak = sorted((DATA / "kodak").glob("kodim*.png"))
    if len(kodak) != 24:
        raise SystemExit(f"Expected 24 Kodak images, found {len(kodak)}. Run `python download_div2k.py` first.")
    save_json([dict(file=p.name, sha256=sha256(p)) for p in kodak], DATA / "manifest_kodak.json")

    clic_src = sorted((DATA / "clic_raw").rglob("*.png"), key=lambda p: p.relative_to(DATA / "clic_raw").as_posix())[:8]
    clic_dir = DATA / "clic_crops"
    clic_dir.mkdir(parents=True, exist_ok=True)
    clic = []
    for p in clic_src:
        center_crop(load_rgb(p), 512).save(clic_dir / p.name)
        clic.append(dict(relative_path=p.relative_to(DATA / "clic_raw").as_posix(), sha256=sha256(p), crop="center 512x512"))
    if clic:  # CLIC is optional; keep the committed manifest when it is not downloaded
        save_json(clic, DATA / "manifest_clic.json")
    print(f"refiner crops {len(refiner)}, baseline crops {len(baseline)}, valid crops {len(valid)}, kodak {len(kodak)}, clic {len(clic)}")


if __name__ == "__main__":
    main()
