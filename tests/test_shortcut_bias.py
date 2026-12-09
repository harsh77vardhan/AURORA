"""Unit tests for scripts/run_shortcut_bias_audit.py using synthetic data only."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_shortcut_bias_audit as audit  # noqa: E402


def _write_synthetic_png(path: Path, width: int, height: int, value: int, patterned: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((height, width, 3), value, dtype=np.uint8)
    if patterned:
        arr[::2, ::2] = (value + 60) % 256
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


class TestShortcutBiasAudit(unittest.TestCase):
    def test_extract_image_metadata_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            _write_synthetic_png(img_path, width=240, height=120, value=100, patterned=True)
            feats = audit.extract_image_metadata_features(img_path)

            self.assertEqual(feats["width"], 240.0)
            self.assertEqual(feats["height"], 120.0)
            self.assertAlmostEqual(feats["aspect_ratio"], 2.0, places=5)
            self.assertEqual(feats["min_side"], 120.0)
            self.assertEqual(feats["max_side"], 240.0)
            self.assertGreater(feats["size_bytes"], 0.0)
            self.assertGreater(feats["bytes_per_pixel"], 0.0)
            self.assertGreater(feats["brightness"], 0.0)
            self.assertGreater(feats["contrast"], 0.0)
            self.assertGreater(feats["edge_energy"], 0.0)
            self.assertEqual(feats["resolution_band"], "100_to_223px")

    def test_build_resolution_balanced_subset_matches_bands_and_is_deterministic(self) -> None:
        rows = []
        # under_100px: 4 Normal, 2 Abnormal -> keep 2 each
        for i in range(4):
            rows.append({"id": f"n_u_{i}", "resolution_band": "under_100px", "binary_label": "Normal"})
        for i in range(2):
            rows.append({"id": f"a_u_{i}", "resolution_band": "under_100px", "binary_label": "Abnormal"})
        # 100_to_223px: 0 Normal, 3 Abnormal -> keep 0
        for i in range(3):
            rows.append({"id": f"a_m_{i}", "resolution_band": "100_to_223px", "binary_label": "Abnormal"})
        # 224px_or_more: 2 Normal, 5 Abnormal -> keep 2 each
        for i in range(2):
            rows.append({"id": f"n_h_{i}", "resolution_band": "224px_or_more", "binary_label": "Normal"})
        for i in range(5):
            rows.append({"id": f"a_h_{i}", "resolution_band": "224px_or_more", "binary_label": "Abnormal"})

        bal_a = audit.build_resolution_balanced_subset(rows, seed=42)
        bal_b = audit.build_resolution_balanced_subset(rows, seed=42)
        self.assertEqual(bal_a, bal_b)
        self.assertEqual(len(bal_a), 8)

        for band, expected_per_side in (("under_100px", 2), ("100_to_223px", 0), ("224px_or_more", 2)):
            n_norm = sum(1 for r in bal_a if r["resolution_band"] == band and r["binary_label"] == "Normal")
            n_abn = sum(1 for r in bal_a if r["resolution_band"] == band and r["binary_label"] == "Abnormal")
            self.assertEqual(n_norm, expected_per_side)
            self.assertEqual(n_abn, expected_per_side)

    def test_load_v1_manifest_excludes_test_and_non_retained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            fieldnames = [
                "image_id",
                "group_id",
                "source_id",
                "label",
                "width",
                "height",
                "size_bytes",
                "brightness",
                "contrast",
                "edge_energy",
                "resolution_band",
                "status",
                "split",
            ]
            with manifest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "image_id": "1",
                        "group_id": "g1",
                        "source_id": "primary",
                        "label": "Normal",
                        "width": 64,
                        "height": 64,
                        "size_bytes": 1000,
                        "brightness": 100.0,
                        "contrast": 20.0,
                        "edge_energy": 10.0,
                        "resolution_band": "under_100px",
                        "status": "research_retained",
                        "split": "train",
                    }
                )
                writer.writerow(
                    {
                        "image_id": "2",
                        "group_id": "g2",
                        "source_id": "mobile",
                        "label": "Cataract",
                        "width": 256,
                        "height": 256,
                        "size_bytes": 5000,
                        "brightness": 120.0,
                        "contrast": 30.0,
                        "edge_energy": 50.0,
                        "resolution_band": "224px_or_more",
                        "status": "research_retained",
                        "split": "val",
                    }
                )
                writer.writerow(
                    {
                        "image_id": "3",
                        "group_id": "g3",
                        "source_id": "mobile",
                        "label": "Uveitis",
                        "width": 256,
                        "height": 256,
                        "size_bytes": 5000,
                        "brightness": 120.0,
                        "contrast": 30.0,
                        "edge_energy": 50.0,
                        "resolution_band": "224px_or_more",
                        "status": "research_retained",
                        "split": "test",
                    }
                )
                writer.writerow(
                    {
                        "image_id": "4",
                        "group_id": "g4",
                        "source_id": "primary",
                        "label": "Eyelid",
                        "width": 128,
                        "height": 128,
                        "size_bytes": 2000,
                        "brightness": 90.0,
                        "contrast": 15.0,
                        "edge_energy": 20.0,
                        "resolution_band": "100_to_223px",
                        "status": "duplicate_candidate",
                        "split": "train",
                    }
                )

            tr, va = audit.load_v1_manifest_splits(manifest)
            self.assertEqual(len(tr), 1)
            self.assertEqual(len(va), 1)
            self.assertEqual(tr[0]["image_id"], "1")
            self.assertEqual(va[0]["image_id"], "2")

    def test_end_to_end_run_audit_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            manifest_path = root / "manifest.csv"
            output_path = root / "out" / "metrics.json"

            # Synthetic disk train/val across all 5 classes
            for split_name, n_per_class in (("train", 4), ("val", 2)):
                for cls_idx, cls in enumerate(audit.CLASSES_5):
                    for i in range(n_per_class):
                        size = 64 if cls == "Normal" else 240 + cls_idx * 10
                        _write_synthetic_png(
                            data_dir / split_name / cls / f"{i}.png",
                            width=size,
                            height=size,
                            value=80 + cls_idx * 25 + i,
                            patterned=(cls != "Normal"),
                        )

            # Synthetic v1 manifest covering all bands, sources, and 5 classes
            fieldnames = [
                "image_id",
                "group_id",
                "source_id",
                "label",
                "width",
                "height",
                "size_bytes",
                "brightness",
                "contrast",
                "edge_energy",
                "resolution_band",
                "status",
                "split",
            ]
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                idx = 0
                for split_name, reps in (("train", 3), ("val", 1)):
                    for cls_idx, cls in enumerate(audit.CLASSES_5):
                        for band, side in (("under_100px", 64), ("224px_or_more", 256)):
                            for r in range(reps):
                                idx += 1
                                writer.writerow(
                                    {
                                        "image_id": f"id_{idx}",
                                        "group_id": f"grp_{idx}",
                                        "source_id": "primary" if idx % 2 == 0 else "mobile",
                                        "label": cls,
                                        "width": side + r * 4,
                                        "height": side,
                                        "size_bytes": side * 50 + cls_idx * 100,
                                        "brightness": 100.0 + cls_idx * 10,
                                        "contrast": 25.0 + r * 2,
                                        "edge_energy": 40.0 + cls_idx * 15,
                                        "resolution_band": band,
                                        "status": "research_retained",
                                        "split": split_name,
                                    }
                                )

            report = audit.run_audit(data_dir, manifest_path, output_path, seed=42)
            self.assertTrue(output_path.exists())
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertFalse(loaded["evaluation_policy"]["test_split_touched"])
            self.assertEqual(len(loaded["regimes"]), 7)
            self.assertIn("no_source_id", loaded["grouped_cv_v1_train"])
            self.assertIn("with_source_id", loaded["grouped_cv_v1_train"])
            self.assertIn(
                "binary_normal_vs_abnormal",
                report["regimes"]["1_original_baseline_disk"]["tasks"],
            )


if __name__ == "__main__":
    unittest.main()
