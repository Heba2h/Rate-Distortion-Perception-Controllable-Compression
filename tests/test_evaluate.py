import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate
import evaluate_m3
import pandas as pd
import prepare_data
import stats
import common
from common import blend_refinement, sha256


class EvaluateTests(unittest.TestCase):
    def test_prepare_data_says_how_to_get_missing_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, "download_div2k.py"):
                prepare_data.extract(Path(tmp) / "missing.zip", range(1, 3), Path(tmp) / "train")

    def test_missing_baseline_falls_back_only_when_original_was_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "checkpoints").mkdir()
            selection = out / "baseline_selection.json"
            with (
                patch.object(common, "OUT", out),
                patch.object(common, "BASELINE", out / "checkpoints" / "baseline_frozen.pth"),
                patch.object(common, "load_codec", return_value="pretrained") as load,
            ):
                selection.write_text(json.dumps({"chosen": "original"}), encoding="utf-8")
                self.assertEqual(common.load_baseline(), "pretrained")
                load.assert_called_once_with()
                selection.write_text(json.dumps({"chosen": "finetuned"}), encoding="utf-8")
                with self.assertRaises(FileNotFoundError):
                    common.load_baseline()

    def test_bootstrap_pairs_by_image_not_row_order(self):
        base = pd.DataFrame(dict(image=["a", "b", "c"], variant="refiner", alpha=0.0,
                                 psnr=[30.0, 31.0, 32.0], lpips=[0.3, 0.2, 0.1]))
        refined = pd.DataFrame(dict(image=["c", "a", "b"], variant="refiner", alpha=1.0,
                                    psnr=[31.5, 29.5, 30.5], lpips=[0.08, 0.28, 0.18]))
        row = stats.compare("test", pd.concat([refined, base]), ("refiner", 1.0), ("refiner", 0.0))
        self.assertAlmostEqual(row["psnr_diff"], -0.5)
        self.assertAlmostEqual(row["psnr_lo"], -0.5)
        self.assertAlmostEqual(row["psnr_hi"], -0.5)
        self.assertAlmostEqual(row["lpips_diff"], -0.02)
        self.assertEqual(row["lpips_better"], 3)

    def test_blending_endpoints_and_pixel_change(self):
        x0 = torch.tensor([0.0, 0.2, 0.8, 1.0])
        endpoint = torch.tensor([0.5, 0.7, 0.1, 0.0])
        self.assertTrue(torch.equal(blend_refinement(x0, endpoint, 0), x0))
        self.assertTrue(torch.equal(blend_refinement(x0, endpoint, 1), endpoint))
        for alpha in (0.25, 0.5, 0.75):
            output = blend_refinement(x0, endpoint, alpha)
            self.assertTrue(torch.allclose(output - x0, alpha * (endpoint - x0)))
            self.assertTrue(((output >= 0) & (output <= 1)).all())

    def test_file_rate_counts_reserved_header_byte_once(self):
        x = torch.zeros(1, 3, 2, 2)
        model = lambda image, alpha: image
        blob = b"x" * 15
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            image = path / "input.png"
            Image.new("RGB", (2, 2)).save(image)
            with (
                patch.object(evaluate, "load_baseline", return_value=object()),
                patch.object(evaluate, "load_refiner", return_value=model),
                patch.object(evaluate, "encode", return_value=(blob, 13, 2)),
                patch.object(evaluate, "decode", return_value=x),
                patch.object(evaluate, "psnr", return_value=30.0),
                patch.object(evaluate, "ms_ssim", return_value=0.9),
                patch.object(evaluate, "lpips_fn", return_value=torch.tensor(0.2)),
            ):
                result = evaluate.run([0.0, 1.0], True, "v2", path / "recons",
                                      image_sets={"holdout": [image]}, with_blend=True)
        self.assertEqual(len(result), 4)
        self.assertTrue((result.bpp_file == 8 * len(blob) / 4).all())
        self.assertTrue((result.bpp_payload == 8 * 2 / 4).all())
        self.assertTrue((result.bytes_header == 13).all())
        self.assertTrue((result.bytes_knob == 1).all())
        self.assertEqual(set(evaluate.summarize(result).group), {"holdout"})

    def test_holdout_uses_next_images_and_rejects_duplicate_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            raw = data / "clic_raw"
            raw.mkdir()
            sources = []
            for i in range(16):
                image = raw / f"{i:02}.png"
                Image.new("RGB", (512, 512), (i, 0, 0)).save(image)
                sources.append(image)
            manifest = [{"relative_path": p.name, "sha256": sha256(p)} for p in sources[:8]]
            (data / "manifest_clic.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(evaluate_m3, "DATA", data):
                selected = evaluate_m3.prepare_holdout()
                self.assertEqual([p.name for p in selected], [p.name for p in sources[8:16]])
                with Image.open(selected[0]) as crop:
                    self.assertEqual(crop.size, (512, 512))
                sources[8].write_bytes(sources[0].read_bytes())
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    evaluate_m3.prepare_holdout()


if __name__ == "__main__":
    unittest.main()
