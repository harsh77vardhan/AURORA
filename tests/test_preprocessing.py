"""Unit tests for AURORA preprocessing config, transforms, and datasets."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
from PIL import Image

from aurora.data import (
    AnteriorEyeDataset,
    EnsureRGB,
    LetterboxResize,
    build_eval_transforms,
    build_train_transforms,
    create_dataloaders,
    load_preprocessing_config,
)


class PreprocessingPipelineTests(unittest.TestCase):
    def test_config_loads(self) -> None:
        cfg = load_preprocessing_config(Path("configs/preprocessing_config.yaml"))
        self.assertEqual(cfg.image.height, 224)
        self.assertEqual(cfg.image.width, 224)
        self.assertEqual(cfg.image.channels, 3)
        self.assertEqual(cfg.dataloader.batch_size, 32)

    def test_rgba_to_rgb_and_letterbox(self) -> None:
        rgba = Image.new("RGBA", (300, 150), (200, 50, 50, 255))
        rgb = EnsureRGB()(rgba)
        self.assertEqual(rgb.mode, "RGB")

        resized = LetterboxResize(224, 224)(rgb)
        self.assertEqual(resized.size, (224, 224))
        self.assertEqual(resized.mode, "RGB")

    def test_train_and_eval_transforms_output_shapes(self) -> None:
        cfg = load_preprocessing_config()
        sample = Image.new("RGB", (180, 120), (100, 120, 140))

        t_train = build_train_transforms(cfg)(sample)
        t_eval_a = build_eval_transforms(cfg)(sample)
        t_eval_b = build_eval_transforms(cfg)(sample)

        self.assertEqual(tuple(t_train.shape), (3, 224, 224))
        self.assertEqual(tuple(t_eval_a.shape), (3, 224, 224))
        self.assertTrue(torch.equal(t_eval_a, t_eval_b))

    def test_dataloaders_split_counts_and_batch_shape(self) -> None:
        bundle = create_dataloaders()
        self.assertEqual(len(bundle.datasets["train"]), 1321)
        self.assertEqual(len(bundle.datasets["val"]), 283)
        self.assertEqual(len(bundle.datasets["test"]), 283)
        self.assertEqual(
            bundle.class_to_idx,
            {"Cataract": 0, "Conjunctivitis": 1, "Eyelid": 2, "Normal": 3, "Uveitis": 4},
        )

        images, labels = next(iter(bundle.dataloaders["val"]))
        self.assertEqual(tuple(images.shape), (32, 3, 224, 224))
        self.assertEqual(tuple(labels.shape), (32,))


if __name__ == "__main__":
    unittest.main()
