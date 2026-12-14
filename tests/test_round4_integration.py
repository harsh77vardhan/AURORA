import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from aurora.quality.artifacts import ResearchApproval
from aurora.quality.config import QualityConfig
from aurora.quality.detector.inference import LearnedEyeDetector, save_checkpoint
from aurora.quality.detector.model import DetectorConfig, EyeLocalizationModel
from aurora.quality.detector.readiness import orient_reviewed_box
from aurora.quality.detector.training import detector_loss
from aurora.quality.eye_detection import EyeDetection
from aurora.quality.image_validation import decode_image_payload
from aurora.quality.integration import assess_capture, assess_decoded_capture
from aurora.quality.learned import (
    TechnicalQualityModel,
    load_quality_predictor,
    save_quality_checkpoint,
)


def _encoded_capture():
    buffer = BytesIO()
    Image.new("RGB", (320, 280), (120, 110, 100)).save(buffer, format="PNG")
    return buffer.getvalue()


class Round4IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_encoded_and_decoded_capture_share_research_outcomes(self):
        config = QualityConfig(min_contrast=0, min_sharpness=0)
        data = _encoded_capture()
        decoded = decode_image_payload(data, config)

        def claimed_visibility(image):
            return EyeDetection("eye_detected", (0, 0, *image.size), True)

        encoded = assess_capture(data, config, claimed_visibility)
        reused = assess_decoded_capture(decoded, config, claimed_visibility)
        self.assertEqual(encoded["schema_version"], 1)
        self.assertFalse(encoded["screening_authorized"])
        self.assertEqual(encoded["timing_scope"], "includes_decode")
        self.assertEqual(reused["timing_scope"], "excludes_decode")
        for response in (encoded, reused):
            self.assertEqual(response["capture"]["status"], "UNCERTAIN")
            self.assertEqual(response["capture"]["visibility"], "unknown")
            self.assertEqual(response["capture"]["eye_bbox"], (0, 0, 320, 280))

    def test_rejects_malformed_requests_and_abstains_on_detector_contract_errors(self):
        data = _encoded_capture()
        for payload in (None, "file.png", b"invalid"):
            self.assertEqual(assess_capture(payload)["capture"]["status"], "REJECT")
        self.assertEqual(assess_capture(data)["capture"]["eye_status"], "unavailable")
        for detection in (
            None, EyeDetection("not_eye", (0, 0, 100, 100)),
            EyeDetection("eye_detected", (-1, 0, 99, 99)),
            EyeDetection("eye_detected", (0, 0, 0, 99)),
            EyeDetection("uncertain", visibility_established=True),
        ):
            response = assess_capture(data, detector=lambda _, value=detection: value)
            self.assertEqual(response["capture"]["status"], "UNCERTAIN")
            self.assertFalse(response["screening_authorized"])

    def test_research_checkpoint_requires_independent_approval(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "detector.pt"
            model = EyeLocalizationModel(DetectorConfig(image_size=64))
            with torch.no_grad():
                model.presence_head[-1].weight.zero_()
                model.presence_head[-1].bias.fill_(-10)
                model.localization_head.weight.zero_()
                model.localization_head.bias.fill_(-10)
            metadata = {
                "experiment_id": "mock-research-artifact-for-unit-test",
                "model_version": "unit-model-v2", "dataset_manifest_sha256": "f" * 64,
                "evaluation_evidence": {"scope": "authentic_grouped_validation", "samples": 4},
            }
            digest = save_checkpoint(path, model, data_kind="reviewed_research", provenance=metadata)
            artifact_approval = ResearchApproval(digest, "unit-model-v2", "mock reviewer")
            for options in ({}, {"approval": artifact_approval, "expected_sha256": "0" * 64}):
                detector = LearnedEyeDetector(path, **({"expected_sha256": digest} | options))
                self.assertFalse(detector.available)
            with patch("aurora.quality.artifacts.torch.load") as load:
                self.assertFalse(LearnedEyeDetector(path, expected_sha256=digest).available)
                wrong_pin = ResearchApproval("0" * 64, "unit-model-v2", "mock reviewer")
                self.assertFalse(
                    LearnedEyeDetector(path, expected_sha256="0" * 64, approval=wrong_pin).available,
                )
                missing = LearnedEyeDetector(
                    path.with_name("missing.pt"), expected_sha256=digest, approval=artifact_approval,
                )
                self.assertFalse(missing.available)
                load.assert_not_called()
            approved = LearnedEyeDetector(path, expected_sha256=digest, approval=artifact_approval)
            self.assertTrue(approved.available)
            result = assess_capture(_encoded_capture(), detector=approved)
            self.assertEqual(result["capture"]["eye_status"], "not_eye")
            self.assertEqual(result["models"]["eye_localization"]["artifact"]["sha256"], digest)
            self.assertFalse(result["screening_authorized"])

    def test_nonfinite_and_conflicting_output_abstain(self):
        model = EyeLocalizationModel(DetectorConfig(image_size=64))
        detector = LearnedEyeDetector()
        detector._model = model
        detector._data_kind = "reviewed_research"
        for presence, locality, box in (
            (-10, 10, [0.2, 0.2, 0.8, 0.8]),
            (10, 10, [0.2, float("nan"), 0.8, 0.8]),
            (float("inf"), 10, [0.2, 0.2, 0.8, 0.8]),
            (10, 0, [0.2, 0.2, 0.8, 0.8]),
        ):
            model.forward = lambda _, p=presence, local=locality, bounds=box: {
                "presence_logits": torch.tensor([p], dtype=torch.float32),
                "localization_logits": torch.tensor([local], dtype=torch.float32),
                "boxes": torch.tensor([bounds]),
            }
            result = assess_capture(_encoded_capture(), detector=detector)
            self.assertEqual(result["capture"]["eye_status"], "uncertain")
            self.assertFalse(result["screening_authorized"])

    def test_quality_checkpoint_namespace_and_advisory_response(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "quality.pt"
            digest = save_quality_checkpoint(path, TechnicalQualityModel(), supported_heads={"blur"})
            with self.assertRaises(ValueError):
                load_quality_predictor(path, expected_sha256=digest)
            advisory = load_quality_predictor(path, expected_sha256=digest, allow_synthetic=True)
            self.assertFalse(LearnedEyeDetector(path, expected_sha256=digest, allow_synthetic=True).available)
            response = assess_capture(_encoded_capture(), quality_predictor=advisory)
            self.assertEqual(response["capture"]["status"], "UNCERTAIN")
            self.assertEqual(set(response["capture"]["measurements"]["learned_quality"]["scores"]), {"blur"})
            self.assertFalse(response["screening_authorized"])

    def test_invalid_supervision_and_coordinate_conversion(self):
        self.assertEqual(
            orient_reviewed_box([100, 200, 500, 300], original_size=(1200, 900),
                                exif_orientation=6, format_name="xywh"),
            (400, 100, 700, 600),
        )
        with self.assertRaises(ValueError):
            orient_reviewed_box((0, 0, 1201, 100), original_size=(1200, 900), exif_orientation=6)
        with self.assertRaisesRegex(ValueError, "Known boxes"):
            detector_loss(
                {"boxes": torch.zeros((1, 4))},
                {"box_known": torch.tensor([True]), "bbox": torch.tensor([[0.8, 0.2, 0.1, 0.3]])},
            )


if __name__ == "__main__":
    unittest.main()
