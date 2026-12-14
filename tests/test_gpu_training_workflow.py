"""End-to-end CPU smoke tests for the AURORA GPU training workflow."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_gpu_training_pipeline as gpu_pipe


class TestGpuTrainingWorkflow(unittest.TestCase):
    """Tests for configs/training_gpu_template.yaml, pipeline, and notebook."""

    def test_smoke_test_end_to_end(self) -> None:
        """Run --smoke-test end-to-end on CPU and verify Stage 1+2, binary metrics, and SHA-256."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "smoke_out"
            args = gpu_pipe.parse_args(
                [
                    "--config",
                    "configs/training_gpu_template.yaml",
                    "--smoke-test",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            result = gpu_pipe.run_pipeline(args)

            exp_dir = Path(result["experiment_dir"])
            history = json.loads((exp_dir / "training_history.json").read_text(encoding="utf-8"))
            stages_in_history = [entry["stage"] for entry in history]
            self.assertIn("stage_1", stages_in_history)
            self.assertIn("stage_2", stages_in_history)

            metadata = json.loads((exp_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["stages_completed"], ["stage_1", "stage_2"])
            self.assertTrue(metadata["smoke_test"])

            metrics_path = Path(result["reports_dir"]) / "metrics.json"
            self.assertTrue(metrics_path.exists())
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            binary = metrics["binary_abnormal_vs_normal"]
            self.assertEqual(binary["positive_class"], "Abnormal")
            self.assertEqual(binary["negative_class"], "Normal")
            self.assertIsNotNone(binary["sensitivity"])
            self.assertIsNotNone(binary["specificity"])

            checksum_path = Path(result["checksum_manifest"])
            self.assertTrue(checksum_path.exists())
            checksum_manifest = json.loads(checksum_path.read_text(encoding="utf-8"))
            artifacts = checksum_manifest["artifacts"]
            self.assertIn("exported_model", artifacts)
            self.assertIn("best_checkpoint", artifacts)
            self.assertIn("metrics_json", artifacts)

            for name, entry in artifacts.items():
                artifact_file = Path(entry["path"])
                self.assertTrue(artifact_file.exists(), f"Missing artifact: {name}")
                actual_sha = hashlib.sha256(artifact_file.read_bytes()).hexdigest()
                self.assertEqual(actual_sha, entry["sha256"], f"SHA-256 mismatch for {name}")

            best_ckpt = torch.load(
                Path(result["best_checkpoint"]), map_location="cpu", weights_only=True
            )
            self.assertIn("model_state_dict", best_ckpt)
            self.assertIn("class_to_idx", best_ckpt)

    def test_class_weights_strategies(self) -> None:
        """Verify sqrt_inverse, balanced, and none class weighting calculations."""
        class_to_idx = {"Cataract": 0, "Normal": 1}
        counts = {"Cataract": 25, "Normal": 100}

        sqrt_w = gpu_pipe.compute_class_weights(counts, class_to_idx, "sqrt_inverse")
        self.assertIsNotNone(sqrt_w)
        assert sqrt_w is not None
        self.assertAlmostEqual(float(sqrt_w.mean()), 1.0, places=5)
        self.assertGreater(float(sqrt_w[0]), float(sqrt_w[1]))

        bal_w = gpu_pipe.compute_class_weights(counts, class_to_idx, "balanced")
        self.assertIsNotNone(bal_w)
        assert bal_w is not None
        self.assertAlmostEqual(float(bal_w[0]), 2.5, places=5)
        self.assertAlmostEqual(float(bal_w[1]), 0.625, places=5)

        self.assertIsNone(gpu_pipe.compute_class_weights(counts, class_to_idx, "none"))

    def test_binary_abnormal_metrics_exact(self) -> None:
        """Verify binary Abnormal-vs-Normal sensitivity and specificity math."""
        class_names = ("Cataract", "Normal", "Uveitis")
        # 2 abnormal (0, 2) -> 1 TP, 1 FN; 2 normal (1) -> 1 TN, 1 FP
        y_true = np.array([0, 2, 1, 1])
        y_pred = np.array([2, 1, 1, 0])
        y_prob = np.array(
            [
                [0.4, 0.1, 0.5],
                [0.1, 0.8, 0.1],
                [0.1, 0.8, 0.1],
                [0.7, 0.2, 0.1],
            ]
        )
        res = gpu_pipe.compute_binary_abnormal_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            class_names=class_names,
            normal_class_name="Normal",
        )
        self.assertEqual(res["tp_abnormal"], 1)
        self.assertEqual(res["fn_abnormal"], 1)
        self.assertEqual(res["tn_normal"], 1)
        self.assertEqual(res["fp_normal"], 1)
        self.assertAlmostEqual(res["sensitivity"], 0.5, places=4)
        self.assertAlmostEqual(res["specificity"], 0.5, places=4)

    def test_notebook_is_valid_ipynb_json(self) -> None:
        """Verify notebooks/aurora_gpu_training.ipynb is valid nbformat v4 JSON."""
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "aurora_gpu_training.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 8)


if __name__ == "__main__":
    unittest.main()
