"""Freeze and approval checks for the holdout CLI without real-data training."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from aurora.quality.artifacts import ResearchApproval
from aurora.quality.detector.model import DetectorConfig


class TwoSampleDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("anchor", torch.nn.Parameter(torch.zeros(1)))
        self.config = DetectorConfig(image_size=64, presence_threshold=0.9)

    def forward(self, _images):
        return {
            "presence_logits": torch.tensor([4.0, -4.0]),
            "localization_logits": torch.tensor([4.0, -4.0]),
            "boxes": torch.tensor([[0.2, 0.2, 0.8, 0.8]] * 2),
        }


class Round5HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_eye_detector_holdout.py"
        spec = importlib.util.spec_from_file_location("round5_holdout_cli_test", script)
        assert spec is not None and spec.loader is not None
        cls.evaluator = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(script.parent), *sys.path]):
            spec.loader.exec_module(cls.evaluator)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "evaluation.json"
        self.manifest_digest = "a" * 64
        self.artifact_digest = "b" * 64
        self.review_digest = "e" * 64
        self.approval = ResearchApproval(self.artifact_digest, "fixture-v1", "mock review")
        self.artifact = {"sha256": self.artifact_digest, "model_version": "fixture-v1"}
        (self.root / "sources.json").write_text("{}", encoding="utf-8")
        (self.root / "approval.json").write_text(json.dumps({
            "artifact_sha256": self.artifact_digest,
            "model_version": "fixture-v1",
            "review_reference": "mock review",
        }), encoding="utf-8")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def cli_args(self, split, pinned_manifest):
        return [
            "evaluate_eye_detector_holdout.py",
            "--manifest", str(self.root / "annotations.jsonl"),
            "--images", str(self.root / "images"),
            "--sources", str(self.root / "sources.json"),
            "--reviews", str(self.root / "reviews.json"),
            "--checkpoint", str(self.root / "checkpoint.pt"),
            "--approval", str(self.root / "approval.json"),
            "--checkpoint-sha256", self.artifact_digest,
            "--frozen-manifest-sha256", pinned_manifest,
            "--split", split,
            "--output", str(self.output),
        ]

    def audit_result(self, split, coverage):
        return {
            "manifest_sha256": self.manifest_digest,
            "review_sha256": self.review_digest,
            "minimum_coverage_met": True,
            "splits": {split: {"coverage": coverage}},
        }, {split: [0, 1]}, {}

    def denied(self, expected_error, *, split="internal_test", pinned_manifest=None):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", self.cli_args(split, pinned_manifest or self.manifest_digest)),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            self.evaluator.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(expected_error, stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_cli_rejects_a_different_manifest_before_loading_the_model(self):
        report = self.audit_result("internal_test", {"negative": 1, "phone_box": 1})
        with (
            patch.object(self.evaluator, "validate_schema"),
            patch.object(self.evaluator, "audit_human_review", return_value=report),
            patch.object(self.evaluator, "load_research_model") as load,
        ):
            self.denied("Manifest differs from the frozen run", pinned_manifest="c" * 64)
        load.assert_not_called()

    def test_cli_rejects_checkpoint_from_another_grouped_manifest(self):
        report = self.audit_result("internal_test", {"negative": 1, "phone_box": 1})
        with (
            patch.object(self.evaluator, "validate_schema"),
            patch.object(self.evaluator, "audit_human_review", return_value=report),
            patch.object(self.evaluator, "load_research_model", return_value=(
                TwoSampleDetector(), self.artifact, {"dataset_manifest_sha256": "c" * 64},
            )),
            patch.object(self.evaluator, "EyeDetectionDataset") as dataset,
        ):
            self.denied("same grouped manifest frozen at training")
        dataset.assert_not_called()

    def test_external_holdout_requires_reviewed_phone_boxes(self):
        report = self.audit_result("external_test", {"negative": 1, "other_box": 1})
        with (
            patch.object(self.evaluator, "validate_schema"),
            patch.object(self.evaluator, "audit_human_review", return_value=report),
            patch.object(self.evaluator, "load_research_model", return_value=(
                TwoSampleDetector(), self.artifact, {
                    "dataset_manifest_sha256": self.manifest_digest,
                    "human_review_sha256": self.review_digest,
                },
            )),
            patch.object(self.evaluator, "EyeDetectionDataset"),
            patch.object(self.evaluator, "evaluate") as evaluate,
        ):
            self.denied("smartphone", split="external_test")
        evaluate.assert_not_called()

    def test_separate_external_scope_rejects_subject_overlap(self):
        original = self.root / "development.jsonl"
        original.write_text("frozen test fixture")
        external_path = self.root / "external.jsonl"
        args = SimpleNamespace(
            manifest=external_path, split="external_test", development_manifest=original,
            external_isolation_reference="fixture cross-release audit",
        )
        provenance = {"dataset_manifest_sha256": sha256(original.read_bytes()).hexdigest()}
        report = {"manifest_sha256": "9" * 64}
        common = {"patient_group": "shared-subject", "duplicate_group": None, "parent_image_id": None}
        development = SimpleNamespace(image_id="previous.png", split="train", sha256="0" * 64, **common)
        external = SimpleNamespace(image_id="new.png", split="external_test", sha256="1" * 64, **common)
        with (
            patch.object(self.evaluator, "load_records", side_effect=[[development], [external]]),
            self.assertRaisesRegex(ValueError, "patient_group .* crosses"),
        ):
            self.evaluator.check_frozen_scope(args, report, provenance)

    def test_cli_refuses_non_finite_metrics_without_leaving_output(self):
        report = self.audit_result("internal_test", {"negative": 1, "phone_box": 1})
        with (
            patch.object(self.evaluator, "validate_schema"),
            patch.object(self.evaluator, "audit_human_review", return_value=report),
            patch.object(self.evaluator, "load_research_model", return_value=(
                TwoSampleDetector(), self.artifact, {
                    "dataset_manifest_sha256": self.manifest_digest,
                    "human_review_sha256": self.review_digest,
                },
            )),
            patch.object(self.evaluator, "EyeDetectionDataset"),
            patch.object(self.evaluator, "evaluate", return_value={"invalid_metric": float("nan")}),
        ):
            self.denied("JSON compliant")

    def test_cli_runs_frozen_detector_on_audited_subset_and_keeps_output(self):
        report = self.audit_result("internal_test", {"negative": 1, "phone_box": 1})
        samples = [
            {
                "image": torch.zeros((3, 64, 64)),
                "image_id": name,
                "eye_present": torch.tensor(present),
                "localizable": torch.tensor(present),
                "box_known": torch.tensor(bool(present)),
                "bbox": torch.tensor([0.2, 0.2, 0.8, 0.8] if present else [0.0] * 4),
            }
            for name, present in (("mock-eye", 1), ("mock-non-eye", 0))
        ]
        with (
            patch.object(sys, "argv", self.cli_args("internal_test", self.manifest_digest)),
            patch.object(self.evaluator, "validate_schema"),
            patch.object(self.evaluator, "audit_human_review", return_value=report),
            patch.object(self.evaluator, "load_research_model", return_value=(
                TwoSampleDetector(), self.artifact, {
                    "dataset_manifest_sha256": self.manifest_digest,
                    "human_review_sha256": self.review_digest,
                },
            )) as load,
            patch.object(self.evaluator, "EyeDetectionDataset", return_value=samples),
        ):
            self.evaluator.main()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                self.evaluator.main()
        self.assertEqual(raised.exception.code, 2)
        load.assert_called_once_with(
            self.root / "checkpoint.pt", expected_sha256=self.artifact_digest, approval=self.approval,
        )
        evidence = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(evidence["split"], "internal_test")
        self.assertEqual(evidence["manifest_sha256"], self.manifest_digest)
        self.assertEqual(evidence["checkpoint"], self.artifact)
        self.assertEqual(evidence["frozen_detector_config"]["presence_threshold"], 0.9)
        self.assertEqual(evidence["metrics"]["samples"], 2)
        self.assertEqual(evidence["metrics"]["presence_f1"], 1.0)
        self.assertEqual(evidence["metrics"]["localization_recall_at_0_5"], 1.0)
        self.assertEqual(evidence["metrics"]["selective_presence_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
