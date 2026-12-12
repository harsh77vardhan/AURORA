"""Unit tests for AURORA preprocessing config, transforms, and datasets."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora.data import (
    AnteriorEyeDataset,
    EnsureRGB,
    LetterboxResize,
    build_eval_transforms,
    build_train_transforms,
    create_dataloaders,
    load_preprocessing_config,
)
from scripts.prepare_dataset import cluster_near_duplicates

try:
    import pytest
except ImportError:  # pragma: no cover - fallback when pytest is not installed
    pytest = None


def _mark(name: str):
    """Apply a pytest marker when pytest is available; no-op under unittest."""
    if pytest is None:
        return lambda obj: obj
    return getattr(pytest.mark, name)


def _has_local_splits() -> bool:
    return (
        Path("data/train").exists()
        and Path("data/val").exists()
        and Path("data/test").exists()
    )

EXPECTED_CLASS_TO_IDX = {
    "Cataract": 0,
    "Conjunctivitis": 1,
    "Eyelid": 2,
    "Normal": 3,
    "Uveitis": 4,
}


def _write_synthetic_split(split_dir: Path, per_class_count: int) -> None:
    """Create a deterministic synthetic class-directory split of RGB PNGs."""
    for class_idx, class_name in enumerate(EXPECTED_CLASS_TO_IDX):
        class_dir = split_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for sample_idx in range(per_class_count):
            color = (
                (class_idx * 40 + sample_idx * 10) % 255,
                (class_idx * 25 + 60) % 255,
                (sample_idx * 50 + 90) % 255,
            )
            img = Image.new("RGB", (64, 48), color)
            img.save(class_dir / f"{class_name.lower()}_{sample_idx:02d}.png")


class PreprocessingPipelineTests(unittest.TestCase):
    @_mark("unit")
    def test_config_loads(self) -> None:
        cfg = load_preprocessing_config(Path("configs/preprocessing_config.yaml"))
        self.assertEqual(cfg.image.height, 224)
        self.assertEqual(cfg.image.width, 224)
        self.assertEqual(cfg.image.channels, 3)
        self.assertEqual(cfg.dataloader.batch_size, 32)

    @_mark("unit")
    def test_rgba_to_rgb_and_letterbox(self) -> None:
        rgba = Image.new("RGBA", (300, 150), (200, 50, 50, 255))
        rgb = EnsureRGB()(rgba)
        self.assertEqual(rgb.mode, "RGB")

        resized = LetterboxResize(224, 224)(rgb)
        self.assertEqual(resized.size, (224, 224))
        self.assertEqual(resized.mode, "RGB")

    @_mark("unit")
    def test_train_and_eval_transforms_output_shapes(self) -> None:
        cfg = load_preprocessing_config()
        sample = Image.new("RGB", (180, 120), (100, 120, 140))

        t_train = build_train_transforms(cfg)(sample)
        t_eval_a = build_eval_transforms(cfg)(sample)
        t_eval_b = build_eval_transforms(cfg)(sample)

        self.assertEqual(tuple(t_train.shape), (3, 224, 224))
        self.assertEqual(tuple(t_eval_a.shape), (3, 224, 224))
        self.assertTrue(torch.equal(t_eval_a, t_eval_b))

    @_mark("unit")
    def test_dataloaders_split_counts_and_batch_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            train_dir = tmp_root / "train"
            val_dir = tmp_root / "val"
            test_dir = tmp_root / "test"
            _write_synthetic_split(train_dir, per_class_count=3)
            _write_synthetic_split(val_dir, per_class_count=2)
            _write_synthetic_split(test_dir, per_class_count=1)

            cfg_path = tmp_root / "preprocessing_config.yaml"
            with cfg_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(
                    {
                        "paths": {
                            "train_dir": str(train_dir),
                            "val_dir": str(val_dir),
                            "test_dir": str(test_dir),
                            "metadata_dir": str(tmp_root / "metadata"),
                        },
                        "dataloader": {
                            "batch_size": 32,
                            "num_workers": 0,
                            "pin_memory": False,
                            "drop_last_train": False,
                            "seed": 42,
                        },
                    },
                    handle,
                )

            bundle_a = create_dataloaders(
                config_path=cfg_path,
                batch_size=4,
                num_workers=0,
                seed=123,
            )
            bundle_b = create_dataloaders(
                config_path=cfg_path,
                batch_size=4,
                num_workers=0,
                seed=123,
            )

            self.assertEqual(len(bundle_a.datasets["train"]), 15)
            self.assertEqual(len(bundle_a.datasets["val"]), 10)
            self.assertEqual(len(bundle_a.datasets["test"]), 5)
            self.assertEqual(bundle_a.class_to_idx, EXPECTED_CLASS_TO_IDX)
            self.assertEqual(bundle_a.dataloaders["train"].batch_size, 4)
            self.assertEqual(bundle_a.dataloaders["train"].num_workers, 0)
            self.assertEqual(
                bundle_a.datasets["val"].get_class_counts(),
                {name: 2 for name in EXPECTED_CLASS_TO_IDX},
            )

            val_images, val_labels = next(iter(bundle_a.dataloaders["val"]))
            self.assertEqual(tuple(val_images.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(val_labels.shape), (4,))

            _, train_labels_a = next(iter(bundle_a.dataloaders["train"]))
            _, train_labels_b = next(iter(bundle_b.dataloaders["train"]))
            self.assertTrue(torch.equal(train_labels_a, train_labels_b))

            # Verify aug_ prefix rejection on AnteriorEyeDataset and create_dataloaders.
            aug_file = val_dir / "Normal" / "aug_leak_sample.png"
            Image.new("RGB", (64, 48), (10, 20, 30)).save(aug_file)
            with self.assertRaises(ValueError):
                AnteriorEyeDataset(val_dir, forbid_aug_prefix=True)
            with self.assertRaises(ValueError):
                create_dataloaders(config_path=cfg_path, batch_size=4, num_workers=0, seed=123)

    @_mark("integration")
    @unittest.skipIf(
        os.environ.get("AURORA_SKIP_INTEGRATION") == "1" or not _has_local_splits(),
        "Local prepared dataset splits not present on disk or skipped via AURORA_SKIP_INTEGRATION=1",
    )
    def test_local_data_dataloaders_integration(self) -> None:
        bundle = create_dataloaders()
        self.assertEqual(len(bundle.datasets["train"]), 1321)
        self.assertEqual(len(bundle.datasets["val"]), 283)
        self.assertEqual(len(bundle.datasets["test"]), 283)
        self.assertEqual(bundle.class_to_idx, EXPECTED_CLASS_TO_IDX)

        images, labels = next(iter(bundle.dataloaders["val"]))
        self.assertEqual(tuple(images.shape), (32, 3, 224, 224))
        self.assertEqual(tuple(labels.shape), (32,))

    @_mark("unit")
    def test_cluster_near_duplicates_is_symmetric_for_mirrored_images(self) -> None:
        row_a = {"dhash": 0x0000_0000_0000_0000, "mirror_dhash": 0x1111_2222_3333_4444}
        row_b = {"dhash": 0x1111_2222_3333_4445, "mirror_dhash": 0xFFFF_FFFF_FFFF_FFFF}

        clusters_ab = cluster_near_duplicates(pd.DataFrame([row_a, row_b]), threshold=3)
        clusters_ba = cluster_near_duplicates(pd.DataFrame([row_b, row_a]), threshold=3)

        self.assertEqual([sorted(c) for c in clusters_ab], [[0, 1]])
        self.assertEqual([sorted(c) for c in clusters_ba], [[0, 1]])


if __name__ == "__main__":
    unittest.main()
