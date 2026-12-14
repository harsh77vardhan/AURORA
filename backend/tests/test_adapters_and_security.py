"""Unit and security tests for AURORA backend adapters, image decoding, and safety router."""

from __future__ import annotations

import hashlib
import io
import pickle
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.disease_adapter import DiseaseScreeningAdapter
from app.adapters.uncertainty_adapter import UncertaintyAdapter
from app.core.security import (
    InvalidImageError,
    PayloadTooLargeError,
    validate_and_decode_image,
)
from app.schemas.screening import SymptomInput
from app.services.safety_router import SafetyRouter

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_CONFIG = REPO_ROOT / "configs" / "preprocessing_config.yaml"
SAFETY_RULES = REPO_ROOT / "configs" / "safety_rules.yaml"
LOCAL_CHECKPOINT = REPO_ROOT / "models" / "checkpoints" / "best_model.pt"


def _make_image_bytes(
    fmt: str,
    size: tuple[int, int] = (64, 64),
    mode: str = "RGB",
    color: tuple[int, ...] = (120, 140, 160),
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_animated_bytes(fmt: str) -> bytes:
    buf = io.BytesIO()
    f1 = Image.new("RGB", (32, 32), (255, 0, 0))
    f2 = Image.new("RGB", (32, 32), (0, 255, 0))
    f1.save(buf, format=fmt, save_all=True, append_images=[f2], duration=50, loop=0)
    return buf.getvalue()


class _UntrustedPicklePayload:
    """Custom class that fails torch.load(..., weights_only=True)."""

    def __reduce__(self):
        return (dict, ([("malicious", 1)],))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestValidateAndDecodeImage:
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
    def test_valid_formats_decode_in_memory(self, fmt: str) -> None:
        raw = _make_image_bytes(fmt, size=(48, 36))
        decoded = validate_and_decode_image(raw)
        assert decoded.format == fmt
        assert decoded.width == 48
        assert decoded.height == 36
        assert decoded.byte_size == len(raw)
        assert decoded.image.mode == "RGB"

    def test_rgba_png_converts_to_rgb(self) -> None:
        raw = _make_image_bytes("PNG", size=(32, 32), mode="RGBA", color=(10, 20, 30, 128))
        decoded = validate_and_decode_image(raw)
        assert decoded.image.mode == "RGB"
        assert decoded.format == "PNG"

    def test_oversized_upload_raises_payload_too_large(self) -> None:
        raw = _make_image_bytes("PNG", size=(64, 64))
        with pytest.raises(PayloadTooLargeError):
            validate_and_decode_image(raw, max_bytes=len(raw) - 1)

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"not an image at all",
            b"\x89PNG\r\n\x1a\ncorrupted_tail_bytes",
            b"\xff\xd8\xff\xe0corrupted_jpeg",
        ],
    )
    def test_empty_non_image_or_corrupt_raises_invalid_image(self, payload: bytes) -> None:
        with pytest.raises(InvalidImageError):
            validate_and_decode_image(payload)

    def test_decompression_bomb_exceeding_max_pixels_rejected(self) -> None:
        raw = _make_image_bytes("PNG", size=(200, 200))
        with pytest.raises(InvalidImageError):
            validate_and_decode_image(raw, max_pixels=1000)

    @pytest.mark.parametrize("fmt", ["GIF", "WEBP"])
    def test_animated_gif_and_webp_rejected(self, fmt: str) -> None:
        raw = _make_animated_bytes(fmt)
        with pytest.raises(InvalidImageError):
            validate_and_decode_image(raw)

    def test_in_memory_decode_never_writes_to_disk(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        raw = _make_image_bytes("JPEG", size=(32, 32))
        decoded = validate_and_decode_image(raw)
        assert decoded.width == 32
        assert list(tmp_path.iterdir()) == []


class TestDiseaseScreeningAdapter:
    def test_missing_checkpoint_returns_unavailable_gracefully(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.pt"
        adapter = DiseaseScreeningAdapter(
            checkpoint_path=missing,
            preprocessing_config_path=PREPROCESSING_CONFIG,
            research_mode_enabled=True,
        )
        assert adapter.load() is False
        assert adapter.is_loaded is False

        result = adapter.predict(Image.new("RGB", (64, 64)), quality_status="ACCEPT")
        assert result.status == "unavailable"
        assert result.error_code == "checkpoint_not_found"

    def test_untrusted_pickle_checkpoint_fails_closed(self, tmp_path: Path) -> None:
        bad_ckpt = tmp_path / "untrusted.pt"
        with bad_ckpt.open("wb") as handle:
            pickle.dump(_UntrustedPicklePayload(), handle)

        adapter = DiseaseScreeningAdapter(
            checkpoint_path=bad_ckpt,
            preprocessing_config_path=PREPROCESSING_CONFIG,
            research_mode_enabled=True,
        )
        assert adapter.load() is False
        assert adapter.is_loaded is False

        result = adapter.predict(Image.new("RGB", (64, 64)), quality_status="ACCEPT")
        assert result.status == "unavailable"
        assert result.error_code == "checkpoint_load_failed"

    def test_research_mode_disabled_never_loads_or_predicts(self) -> None:
        adapter = DiseaseScreeningAdapter(
            checkpoint_path=LOCAL_CHECKPOINT,
            preprocessing_config_path=PREPROCESSING_CONFIG,
            research_mode_enabled=False,
        )
        assert adapter.load() is False
        result = adapter.predict(Image.new("RGB", (64, 64)), quality_status="ACCEPT")
        assert result.status == "skipped"
        assert result.error_code == "research_mode_disabled"

    def test_valid_checkpoint_runs_when_research_mode_enabled_without_modifying_file(
        self, tmp_path: Path
    ) -> None:
        if LOCAL_CHECKPOINT.exists():
            ckpt_path = LOCAL_CHECKPOINT
            before_hash = _sha256(ckpt_path)
            before_mtime = ckpt_path.stat().st_mtime_ns
        else:
            from aurora.models.model import build_model

            ckpt_path = tmp_path / "synthetic_model.pt"
            model, _ = build_model(
                architecture="mobilenet_v3_large",
                num_classes=3,
                pretrained=False,
                freeze_backbone=False,
                dropout=0.2,
                allow_fallback=False,
            )
            torch.save(
                {
                    "architecture": "mobilenet_v3_large",
                    "num_classes": 3,
                    "dropout": 0.2,
                    "class_to_idx": {"Normal": 0, "Cataract": 1, "Redness": 2},
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            before_hash = _sha256(ckpt_path)
            before_mtime = ckpt_path.stat().st_mtime_ns

        adapter = DiseaseScreeningAdapter(
            checkpoint_path=ckpt_path,
            preprocessing_config_path=PREPROCESSING_CONFIG,
            research_mode_enabled=True,
            expected_sha256=before_hash,
            device="cpu",
        )
        assert adapter.load() is True
        assert adapter.is_loaded is True
        assert adapter.checkpoint_sha256 == before_hash
        assert adapter.model_version is not None

        # Non-ACCEPT quality must still skip inference
        skipped = adapter.predict(Image.new("RGB", (64, 64)), quality_status="RETAKE")
        assert skipped.status == "skipped"
        assert skipped.error_code == "quality_gate_not_accepted"

        # ACCEPT runs inference
        result = adapter.predict(Image.new("RGB", (224, 224)), quality_status="ACCEPT")
        assert result.status == "completed"
        assert result.experimental_research_only is True
        assert result.clinically_validated is False
        assert result.checkpoint_sha256 == before_hash
        assert result.predicted_class is not None

        # Wrong expected_sha256 must fail closed
        bad_adapter = DiseaseScreeningAdapter(
            checkpoint_path=ckpt_path,
            preprocessing_config_path=PREPROCESSING_CONFIG,
            research_mode_enabled=True,
            expected_sha256="0" * 64,
            device="cpu",
        )
        assert bad_adapter.load() is False
        assert bad_adapter.is_loaded is False
        assert bad_adapter.checkpoint_sha256 is None
        assert result.probabilities
        assert abs(sum(result.probabilities.values()) - 1.0) < 0.02

        assert _sha256(ckpt_path) == before_hash
        assert ckpt_path.stat().st_mtime_ns == before_mtime

    def test_eye_detector_from_settings_fails_closed_when_unpinned_or_missing(self, tmp_path: Path) -> None:
        from backend.app.adapters.eye_detector_adapter import EyeDetectorAdapter
        from backend.app.core.config import Settings

        default_adapter = EyeDetectorAdapter.from_settings(Settings())
        res_default = default_adapter.detect(Image.new("RGB", (64, 64)))
        assert res_default.status == "unavailable"
        assert res_default.visibility == "unknown"

        bad_settings = Settings(
            eye_detector_checkpoint_path=tmp_path / "missing_det.pt",
            eye_detector_expected_sha256="0" * 64,
            eye_detector_model_version="det-v1",
            eye_detector_review_reference="rev-1",
        )
        bad_adapter = EyeDetectorAdapter.from_settings(bad_settings)
        res_bad = bad_adapter.detect(Image.new("RGB", (64, 64)))
        assert res_bad.status == "unavailable"
        assert res_bad.visibility == "unknown"


class TestUncertaintyAdapter:
    def test_uniform_distribution_abstains_with_high_entropy(self) -> None:
        adapter = UncertaintyAdapter()
        res = adapter.evaluate({"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}, calibrated=False)
        assert res.abstain is True
        assert res.calibrated is False
        assert res.normalized_entropy == pytest.approx(1.0, abs=1e-4)
        assert res.top_margin == pytest.approx(0.0, abs=1e-4)
        assert "model_uncalibrated" in (res.reason or "")
        assert "high_entropy" in (res.reason or "")
        assert "low_margin" in (res.reason or "")

    def test_peaked_uncalibrated_distribution_still_abstains(self) -> None:
        adapter = UncertaintyAdapter()
        res = adapter.evaluate({"a": 0.9, "b": 0.1}, calibrated=False)
        assert res.abstain is True
        assert res.calibrated is False
        assert res.top_margin == pytest.approx(0.8, abs=1e-4)
        assert res.normalized_entropy is not None and res.normalized_entropy < 0.70
        assert res.reason == "model_uncalibrated"

    def test_peaked_calibrated_distribution_does_not_abstain(self) -> None:
        adapter = UncertaintyAdapter()
        res = adapter.evaluate({"a": 0.9, "b": 0.1}, calibrated=True)
        assert res.abstain is False
        assert res.calibrated is True
        assert res.reason is None

    def test_empty_probabilities_abstain(self) -> None:
        adapter = UncertaintyAdapter()
        res = adapter.evaluate({}, calibrated=False)
        assert res.abstain is True
        assert res.calibrated is False
        assert res.reason == "no_probabilities"


class TestSafetyRouter:
    @pytest.mark.parametrize("language", ["en", "hi"])
    @pytest.mark.parametrize(
        "symptoms,expected_rule",
        [
            (SymptomInput(vision="sudden"), "sudden_vision_loss"),
            (SymptomInput(pain="strong"), "severe_eye_pain"),
            (SymptomInput(injury="yes"), "eye_injury_or_foreign_body"),
            (SymptomInput(chemical_exposure="yes"), "chemical_exposure"),
            (SymptomInput(symptoms=["light"], pain="strong"), "photophobia_with_strong_pain"),
            (
                SymptomInput(contact_lens="yes", pain="strong"),
                "contact_lens_with_strong_pain",
            ),
        ],
    )
    def test_urgent_triggers_in_en_and_hi(
        self, language: str, symptoms: SymptomInput, expected_rule: str
    ) -> None:
        router = SafetyRouter(SAFETY_RULES)
        route = router.evaluate_symptoms(symptoms, language=language)
        assert route.urgent_bypass is True
        assert route.outcome == "RED"
        assert expected_rule in route.triggered_rules
        assert route.guidance is not None
        assert route.guidance.title
        assert route.guidance.emergency_guidance
        if language == "hi":
            assert "112" in route.guidance.emergency_guidance
            assert "नेत्र" in route.guidance.title

    def test_non_urgent_symptoms_do_not_bypass(self) -> None:
        router = SafetyRouter(SAFETY_RULES)
        route = router.evaluate_symptoms(
            SymptomInput(eye="left", symptoms=["redness"], pain="mild", vision="normal"),
            language="en",
        )
        assert route.urgent_bypass is False
        assert route.outcome is None
        assert route.triggered_rules == ()
        assert route.guidance is None
