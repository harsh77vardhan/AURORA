"""Unit tests for AURORA Phase 4 baseline model, training, and evaluation."""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from scripts.predict import resolve_checkpoint_path

try:
    import pytest
except ImportError:  # pragma: no cover - fallback when pytest is not installed
    pytest = None


def _mark(name: str):
    """Apply a pytest marker when pytest is available; no-op under unittest."""
    if pytest is None:
        return lambda obj: obj
    return getattr(pytest.mark, name)


class _UntrustedPicklePayload:
    """Custom class used to verify weights_only=True rejects arbitrary pickle objects."""

    def __init__(self, value: str = "untrusted") -> None:
        self.value = value


class BaselineModelTests(unittest.TestCase):
    @_mark("unit")
    def test_training_config_loads(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        self.assertEqual(cfg.model.architecture, "mobilenet_v3_large")
        self.assertEqual(cfg.model.num_classes, 5)
        self.assertTrue(cfg.model.freeze_backbone)
        self.assertEqual(cfg.training.optimizer, "AdamW")

    @_mark("unit")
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

    @_mark("unit")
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

    @_mark("unit")
    def test_early_stopping(self) -> None:
        es = EarlyStopping(EarlyStoppingConfig(enabled=True, monitor="val_loss", patience=2, min_delta=1e-3))
        self.assertTrue(es.step(1.0))
        self.assertFalse(es.step(1.0))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(1.0))
        self.assertTrue(es.should_stop)

    @_mark("smoke")
    @unittest.skipIf(
        os.environ.get("AURORA_SKIP_SMOKE") == "1",
        "Skipped via AURORA_SKIP_SMOKE=1",
    )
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

    @_mark("unit")
    def test_load_checkpoint_rejects_untrusted_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ckpt = Path(tmp) / "untrusted.pt"
            torch.save({"architecture": "mobilenet_v3_large", "evil": _UntrustedPicklePayload()}, bad_ckpt)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint_for_inference(bad_ckpt, device="cpu")

    @_mark("smoke")
    @unittest.skipIf(
        os.environ.get("AURORA_SKIP_SMOKE") == "1",
        "Skipped via AURORA_SKIP_SMOKE=1",
    )
    def test_resume_preserves_best_epoch_when_not_improved(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_cfg = replace(
                cfg,
                experiment=replace(cfg.experiment, experiments_dir=tmp_path / "exp"),
                model=replace(cfg.model, pretrained=False),
                training=replace(cfg.training, epochs=2, batch_size=4, device="cpu", logging_frequency=0),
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

            initial_result = train_baseline(base_cfg, train_loader, val_loader, class_to_idx)
            last_ckpt = Path(initial_result["last_checkpoint"])

            # Force best_epoch=2 and an unbeatable val_loss so epoch 3 does not improve.
            payload = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            payload["epoch"] = 2
            payload["best_epoch"] = 2
            payload["best_metric"] = 1e-6
            torch.save(payload, last_ckpt)

            resumed_cfg = replace(
                base_cfg,
                training=replace(base_cfg.training, epochs=3, resume_from=last_ckpt),
            )
            resumed_result = train_baseline(resumed_cfg, train_loader, val_loader, class_to_idx)
            self.assertEqual(resumed_result["best_epoch"], 2)

            resumed_payload = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(resumed_payload["best_epoch"], 2)

            # Also verify legacy checkpoint without "best_epoch" infers from history.
            legacy_ckpt = tmp_path / "ckpts" / "legacy_last.pt"
            legacy_payload = dict(payload)
            legacy_payload.pop("best_epoch", None)
            legacy_history = [dict(row) for row in payload["history"]]
            legacy_history[0]["is_best"] = False
            legacy_history[1]["is_best"] = True
            legacy_payload["history"] = legacy_history
            torch.save(legacy_payload, legacy_ckpt)

            legacy_cfg = replace(
                base_cfg,
                training=replace(base_cfg.training, epochs=3, resume_from=legacy_ckpt),
            )
            legacy_result = train_baseline(legacy_cfg, train_loader, val_loader, class_to_idx)
            self.assertEqual(legacy_result["best_epoch"], 2)

    @_mark("unit")
    def test_train_baseline_rejects_class_config_mismatch(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        x = torch.randn(5, 3, 224, 224)
        y = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        class_to_idx = {"Cataract": 0, "Conjunctivitis": 1, "Eyelid": 2, "Normal": 3, "Uveitis": 4}

        bad_num_classes_cfg = replace(
            cfg,
            model=replace(cfg.model, pretrained=False, num_classes=4),
        )
        with self.assertRaises(ValueError):
            train_baseline(bad_num_classes_cfg, loader, loader, class_to_idx)

        bad_names_cfg = replace(
            cfg,
            model=replace(
                cfg.model,
                pretrained=False,
                num_classes=5,
                class_names=("A", "B", "C", "D", "E"),
            ),
        )
        with self.assertRaises(ValueError):
            train_baseline(bad_names_cfg, loader, loader, class_to_idx)

    @_mark("unit")
    def test_predict_explicit_missing_checkpoint_raises(self) -> None:
        cfg = load_training_config(Path("configs/training_config.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            missing_ckpt = Path(tmp) / "does_not_exist.pt"
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_path(missing_ckpt, cfg)


if __name__ == "__main__":
    unittest.main()
