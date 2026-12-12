"""Unit tests for scripts/build_candidate_manifests.py using synthetic temporary CSVs."""

from __future__ import annotations

import collections
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_candidate_manifests.py"

SPEC = importlib.util.spec_from_file_location("build_candidate_manifests", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
bcm = importlib.util.module_from_spec(SPEC)
sys.modules["build_candidate_manifests"] = bcm
SPEC.loader.exec_module(bcm)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class TestCandidateManifests(unittest.TestCase):
    """Verify variant filtering, leakage checks, and resolution-balanced downsampling."""

    def _create_synthetic_inputs(self, root: Path) -> tuple[Path, Path]:
        clean_path = root / "clean_manifest.csv"
        v1_path = root / "v1_manifest.csv"

        clean_fields = [
            "class",
            "split",
            "filename",
            "raw_path",
            "clean_path",
            "split_path",
            "original_format",
            "original_mode",
            "exif_orientation",
            "width",
            "height",
            "size_bytes",
            "sha256",
            "clean_action",
        ]
        v1_fields = [
            "image_id",
            "source_id",
            "source_path",
            "original_label",
            "label",
            "label_status",
            "sha256",
            "width",
            "height",
            "resolution_band",
            "group_id",
            "status",
            "split",
            "prepared_path",
        ]

        v1_rows: list[dict[str, object]] = []
        clean_rows: list[dict[str, object]] = []
        idx = 0

        def add_v1(
            *,
            split: str,
            label: str,
            width: int,
            height: int,
            source_id: str = "mobile",
            status: str = "research_retained",
            group_id: str | None = None,
            in_clean: bool = False,
        ) -> None:
            nonlocal idx
            idx += 1
            sha = f"sha_{idx:04d}"
            gid = group_id or f"grp_{idx:04d}"
            img_id = f"img_{idx:04d}"
            _, band = bcm.compute_resolution_band(width, height)
            v1_band = "under_100px" if band == "below_100px" else band
            v1_rows.append(
                {
                    "image_id": img_id,
                    "source_id": source_id,
                    "source_path": f"src/{label}/{idx}.jpg",
                    "original_label": label,
                    "label": label,
                    "label_status": "upstream_public_label",
                    "sha256": sha,
                    "width": width,
                    "height": height,
                    "resolution_band": v1_band,
                    "group_id": gid,
                    "status": status,
                    "split": split,
                    "prepared_path": f"{split}/{label}/{img_id}.png" if status == "research_retained" else "",
                }
            )
            if in_clean:
                clean_rows.append(
                    {
                        "class": label,
                        "split": split,
                        "filename": f"{idx}.jpg",
                        "raw_path": f"raw/{label}/{idx}.jpg",
                        "clean_path": f"clean/{label}/{idx}.jpg",
                        "split_path": f"data/{split}/{label}/{idx}.jpg",
                        "original_format": "JPEG",
                        "original_mode": "RGB",
                        "exif_orientation": "1",
                        "width": width,
                        "height": height,
                        "size_bytes": 1000,
                        "sha256": sha,
                        "clean_action": "copied",
                    }
                )

        # Train: 4 Normal <100px, 2 Cataract <100px -> balanced=2+2=4
        for _ in range(4):
            add_v1(split="train", label="Normal", width=64, height=64, source_id="primary", in_clean=True)
        for _ in range(2):
            add_v1(split="train", label="Cataract", width=80, height=80, source_id="primary", in_clean=True)

        # Train: 0 Normal 100-223px, 3 Eyelid 100-223px -> balanced=0
        for _ in range(3):
            add_v1(split="train", label="Eyelid", width=150, height=150, source_id="primary", in_clean=True)

        # Train: 2 Normal >=224px, 3 Cataract >=224px, 1 Eyelid >=224px -> balanced=2+2=4
        for _ in range(2):
            add_v1(split="train", label="Normal", width=300, height=300, source_id="mobile")
        for _ in range(3):
            add_v1(split="train", label="Cataract", width=300, height=300, source_id="mobile")
        add_v1(split="train", label="Eyelid", width=256, height=256, source_id="primary")

        # Val: 2 Normal >=224px, 1 Uveitis >=224px -> balanced=1+1=2
        for _ in range(2):
            add_v1(split="val", label="Normal", width=400, height=400, source_id="mobile")
        add_v1(split="val", label="Uveitis", width=400, height=400, source_id="mobile")

        # Test: 1 Normal >=224px, 2 Conjunctivitis >=224px -> balanced=1+1=2
        add_v1(split="test", label="Normal", width=500, height=500, source_id="mobile")
        for _ in range(2):
            add_v1(split="test", label="Conjunctivitis", width=500, height=500, source_id="mobile")

        # Excluded duplicate row (must NOT appear in 02..06)
        add_v1(
            split="val",
            label="Cataract",
            width=300,
            height=300,
            status="duplicate_candidate",
            group_id="grp_0001",
        )

        # Clean-only cross-split leak simulation (share group_id with train row via duplicate sha256)
        clean_rows.append(
            {
                "class": "Normal",
                "split": "test",
                "filename": "leak.jpg",
                "raw_path": "raw/Normal/leak.jpg",
                "clean_path": "clean/Normal/leak.jpg",
                "split_path": "data/test/Normal/leak.jpg",
                "original_format": "JPEG",
                "original_mode": "RGB",
                "exif_orientation": "1",
                "width": 64,
                "height": 64,
                "size_bytes": 1000,
                "sha256": "sha_0001",
                "clean_action": "copied",
            }
        )

        _write_csv(clean_path, clean_fields, clean_rows)
        _write_csv(v1_path, v1_fields, v1_rows)
        return clean_path, v1_path

    def test_build_all_variants_filtering_and_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clean_path, v1_path = self._create_synthetic_inputs(root)
            out_dir = root / "out"

            summary = bcm.build_all_candidate_variants(
                clean_manifest_path=clean_path,
                v1_manifest_path=v1_path,
                output_dir=out_dir,
                seed=42,
            )

            variants = summary["variants"]
            self.assertEqual(variants["01_original_baseline_reference"]["total_images"], 10)
            self.assertEqual(variants["01_original_baseline_reference"]["cross_split_group_leakage_count"], 1)
            self.assertFalse(variants["01_original_baseline_reference"]["zero_cross_split_leakage_verified"])

            # 02_expanded_v1_corpus excludes duplicate_candidate (21 retained rows)
            self.assertEqual(variants["02_expanded_v1_corpus"]["total_images"], 21)
            self.assertTrue(variants["02_expanded_v1_corpus"]["zero_cross_split_leakage_verified"])

            # 03_high_resolution_v1 has min_side >= 224 (6 train + 3 val + 3 test = 12)
            self.assertEqual(variants["03_high_resolution_v1"]["total_images"], 12)
            self.assertEqual(variants["03_high_resolution_v1"]["class_counts"]["Eyelid"], 1)

            # 05_binary_normal_vs_abnormal_v1 matches 02 total with binary counts
            self.assertEqual(variants["05_binary_normal_vs_abnormal_v1"]["total_images"], 21)
            self.assertEqual(
                variants["05_binary_normal_vs_abnormal_v1"]["class_counts"],
                {"Abnormal": 12, "Normal": 9},
            )

            # 06_class_restricted_highres_v1 excludes Eyelid (12 - 1 = 11)
            self.assertEqual(variants["06_class_restricted_highres_v1"]["total_images"], 11)
            self.assertNotIn("Eyelid", variants["06_class_restricted_highres_v1"]["class_counts"])

    def test_resolution_balanced_downsampling_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clean_path, v1_path = self._create_synthetic_inputs(root)
            out1 = root / "out1"
            out2 = root / "out2"

            s1 = bcm.build_all_candidate_variants(
                clean_manifest_path=clean_path,
                v1_manifest_path=v1_path,
                output_dir=out1,
                seed=42,
            )
            s2 = bcm.build_all_candidate_variants(
                clean_manifest_path=clean_path,
                v1_manifest_path=v1_path,
                output_dir=out2,
                seed=42,
            )

            v4 = s1["variants"]["04_resolution_balanced_v1"]
            # train: 4 (<100px) + 0 (100-223px) + 4 (>=224px) = 8; val: 2; test: 2 -> total 12
            self.assertEqual(v4["total_images"], 12)
            self.assertEqual(v4["class_counts"], {"Abnormal": 6, "Normal": 6})
            self.assertEqual(v4["resolution_distribution"]["bands"]["100_to_223px"], 0)
            self.assertTrue(v4["zero_cross_split_leakage_verified"])

            csv1 = (out1 / "variants" / "04_resolution_balanced_v1.csv").read_text(encoding="utf-8")
            csv2 = (out2 / "variants" / "04_resolution_balanced_v1.csv").read_text(encoding="utf-8")
            self.assertEqual(csv1, csv2)

            # Verify no duplicate image_ids or group_ids and exact per-(split, band) balance
            with (out1 / "variants" / "04_resolution_balanced_v1.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len({r["image_id"] for r in rows}), len(rows))
            self.assertEqual(len({r["group_id"] for r in rows}), len(rows))

            counts = collections.Counter((r["split"], r["resolution_band"], r["binary_label"]) for r in rows)
            for split in bcm.SPLITS:
                for band in bcm.RESOLUTION_BANDS:
                    self.assertEqual(
                        counts[(split, band, "Normal")],
                        counts[(split, band, "Abnormal")],
                    )
            self.assertEqual(s1["variants"]["04_resolution_balanced_v1"], s2["variants"]["04_resolution_balanced_v1"])


if __name__ == "__main__":
    unittest.main()
