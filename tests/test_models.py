"""Unit tests for AURORA Phase 4 baseline model, training, and evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from aurora.models import (
    EarlyStopping,
    EarlyStoppingConfig,
    build_model,
    compute_classification_metrics,
    count_parameters,
    load_checkpoint_for_inference,
    load_training_config,
    predict_batch,
    train_baseline,
)


class BaselineModelTests(unittest.TestCase):
    def test_training_config_loads(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        self.assertEqual(cfg.model.architecture, "mobilenet_v3_large")
        self.assertEqual(cfg.model.num_classes, 5)
        self.assertTrue(cfg.model.freeze_backbone)
        self.assertEqual(cfg.training.optimizer, "AdamW")

    def test_model_build_freeze_and_forward(self) -> None:
        model, arch = build_model(
            architecture="mobilenet_v3_large",
            num_classes=5,
            pretrained=False,
            freeze_backbone=True,
            dropout=0.2,
        )
        self.assertEqual(arch, "mobilenet_v3_large")
        total, trainable = count_parameters(model)
        self.assertGreater(total, trainable)
        self.assertGreater(trainable, 0)

        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 5))

    def test_metrics_computation(self) -> None:
        classes = ("Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis")
        y_true = np.array([0, 1, 2, 3, 4, 0, 3])
        y_pred = np.array([0, 1, 2, 3, 4, 3, 3])
        y_prob = np.eye(5, dtype=np.float32)[y_pred]
        metrics = compute_classification_metrics(y_true, y_pred, y_prob, classes)
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertEqual(len(metrics["confusion_matrix"]), 5)
        self.assertIn("Cataract", metrics["per_class"])

    def test_early_stopping(self) -> None:
        es = EarlyStopping(EarlyStoppingConfig(enabled=True, monitor="val_loss", patience=2, min_delta=1e-3))
        self.assertTrue(es.step(1.0))
        self.assertFalse(es.step(1.0))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(1.0))
        self.assertTrue(es.should_stop)

    def test_micro_training_checkpoint_and_inference(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Build minimal config pointing artifacts into tempdir
            from dataclasses import replace

            test_cfg = replace(
                cfg,
                experiment=replace(cfg.experiment, experiments_dir=tmp_path / "exp"),
                model=replace(cfg.model, pretrained=False),
                training=replace(cfg.training, epochs=1, batch_size=4, device="cpu", logging_frequency=0),
                checkpoints=replace(
                    cfg.checkpoints,
                    checkpoint_dir=tmp_path / "ckpts",
                    trained_dir=tmp_path / "trained",
                ),
            )
            x_train = torch.randn(8, 3, 224, 224)
            y_train = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.long)
            x_val = torch.randn(5, 3, 224, 224)
            y_val = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)

            train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=False)
            val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=5, shuffle=False)
            class_to_idx = {"Cataract": 0, "Conjunctivitis": 1, "Eyelid": 2, "Normal": 3, "Uveitis": 4}

            result = train_baseline(test_cfg, train_loader, val_loader, class_to_idx)
            self.assertTrue(Path(result["best_checkpoint"]).exists())
            self.assertTrue(Path(result["last_checkpoint"]).exists())
            self.assertTrue(Path(result["exported_model"]).exists())

            loaded_model, loaded_map, meta = load_checkpoint_for_inference(result["best_checkpoint"], device="cpu")
            self.assertEqual(loaded_map, class_to_idx)
            self.assertEqual(meta["architecture"], "mobilenet_v3_large")

            idx_to_class = {v: k for k, v in loaded_map.items()}
            preds = predict_batch(loaded_model, x_val[:2], idx_to_class, device="cpu")
            self.assertEqual(len(preds), 2)
            self.assertIn(preds[0]["predicted_class"], class_to_idx)


if __name__ == "__main__":
    unittest.main()
