"""End-to-end FastAPI TestClient integration and security tests for AURORA."""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import DiseaseScreeningResult
from app.adapters.simulated import (
    SimulatedEyeDetectorAdapter,
    SimulatedQualityAdapter,
)
from app.adapters.uncertainty_adapter import UncertaintyAdapter
from app.api.v1 import (
    get_disease_adapter,
    get_quality_adapter,
    get_uncertainty_adapter,
)
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (100, 130, 150)).save(buf, format="PNG")
    return buf.getvalue()


def _non_urgent_symptoms_json() -> str:
    return json.dumps(
        {
            "eye": "left",
            "symptoms": ["redness"],
            "duration": "1_2_days",
            "pain": "mild",
            "vision": "normal",
            "injury": "no",
            "chemical_exposure": "no",
            "contact_lens": "no",
        }
    )


class _ErroringDiseaseAdapter:
    is_loaded = True

    def predict(self, image: Image.Image, quality_status: str) -> DiseaseScreeningResult:
        raise RuntimeError("Simulated internal model failure with sensitive_path=/tmp/secret")


class _CompletedDiseaseAdapter:
    is_loaded = True

    def predict(self, image: Image.Image, quality_status: str) -> DiseaseScreeningResult:
        assert quality_status == "ACCEPT"
        return DiseaseScreeningResult(
            status="completed",
            predicted_class="Redness",
            confidence=0.91,
            probabilities={"Redness": 0.91, "Normal": 0.06, "Cataract": 0.03},
            architecture="mobilenet_v3_large",
            experimental_research_only=True,
            clinically_validated=False,
        )


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("AURORA_RESEARCH_MODE", raising=False)
    monkeypatch.delenv("AURORA_CHECKPOINT_PATH", raising=False)
    monkeypatch.delenv("AURORA_MAX_UPLOAD_BYTES", raising=False)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


class TestSystemAndCapabilities:
    def test_health_ready_and_capabilities(self, client: TestClient) -> None:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "service": "aurora-backend"}

        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_data = ready.json()
        assert ready_data["status"] == "ready"
        assert ready_data["safety_rules_loaded"] is True
        assert ready_data["research_mode"] is False
        assert ready_data["disease_model_loaded"] is False

        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        caps_data = caps.json()
        assert caps_data["clinically_validated"] is False
        assert caps_data["experimental_research_only"] is True
        assert caps_data["research_mode"] is False
        assert caps_data["supported_languages"] == ["en", "hi"]
        assert caps_data["max_upload_bytes"] > 0
        assert caps_data["max_image_pixels"] > 0


class TestFailClosedDefaultsAndErrors:
    def test_default_image_quality_and_screening_fail_closed(self, client: TestClient) -> None:
        png = _make_png_bytes()

        q_resp = client.post(
            "/api/v1/image-quality",
            files={"image": ("eye.png", png, "image/png")},
        )
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["status"] == "UNCERTAIN"
        assert q_data["is_simulated"] is False

        s_resp = client.post(
            "/api/v1/screening",
            data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
            files={"image": ("eye.png", png, "image/png")},
        )
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        assert s_data["outcome"] == "UNABLE_TO_ASSESS"
        assert s_data["disease_inference_ran"] is False
        assert s_data["disease"] is None
        assert s_data["clinically_validated"] is False
        assert s_data["experimental_research_only"] is True

    def test_missing_checkpoint_in_research_mode_fails_closed(self, monkeypatch) -> None:
        from dataclasses import replace

        from app.api.v1 import get_settings

        monkeypatch.setenv("AURORA_RESEARCH_MODE", "true")
        monkeypatch.setenv("AURORA_CHECKPOINT_PATH", "/tmp/missing.pt")
        app = create_app()
        app.dependency_overrides[get_quality_adapter] = lambda: SimulatedQualityAdapter(
            status="ACCEPT",
            screening_authorized=True,
        )
        app.dependency_overrides[get_settings] = lambda: replace(
            app.state.settings, screening_authorized=True
        )

        with TestClient(app) as test_client:
            ready = test_client.get("/ready").json()
            assert ready["research_mode"] is True
            assert ready["disease_model_loaded"] is False

            resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes(), "image/png")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["outcome"] == "UNABLE_TO_ASSESS"
            assert data["disease_inference_ran"] is False
            assert data["disease"]["status"] == "unavailable"
            assert data["disease"]["error_code"] == "checkpoint_not_found"

    def test_invalid_corrupted_and_oversized_uploads(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("AURORA_MAX_UPLOAD_BYTES", "500")
        monkeypatch.setenv(
            "AURORA_SAFETY_RULES_PATH", str(REPO_ROOT / "configs" / "safety_rules.yaml")
        )
        monkeypatch.chdir(tmp_path)
        app = create_app()

        with TestClient(app) as test_client:
            # Invalid non-image payload -> 400
            bad = test_client.post(
                "/api/v1/image-quality",
                files={"image": ("../../etc/passwd.jpg", b"not-an-image", "image/jpeg")},
            )
            assert bad.status_code == 400

            # Corrupted PNG header -> 400
            corrupt = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("corrupt.png", b"\x89PNG\r\n\x1a\nbad", "image/png")},
            )
            assert corrupt.status_code == 400

            # Oversized upload -> 413
            oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * 600)
            too_big_q = test_client.post(
                "/api/v1/image-quality",
                files={"image": ("big.png", oversized, "image/png")},
            )
            assert too_big_q.status_code == 413

            too_big_s = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("big.png", oversized, "image/png")},
            )
            assert too_big_s.status_code == 413

        assert list(tmp_path.iterdir()) == []


class TestQualityGateAndResearchMode:
    @pytest.mark.parametrize(
        "adapter",
        [
            SimulatedQualityAdapter(
                status="REJECT",
                problems=("not_eye",),
                instructions=("Please photograph one eye clearly.",),
                eye_detector=SimulatedEyeDetectorAdapter(status="not_eye"),
            ),
            SimulatedQualityAdapter(
                status="UNCERTAIN",
                problems=("visibility_uncertain",),
                instructions=("Eye visibility could not be verified.",),
                eye_detector=SimulatedEyeDetectorAdapter(status="uncertain"),
            ),
            SimulatedQualityAdapter(
                status="RETAKE",
                problems=("too_blurry", "too_dark"),
                instructions=("Hold camera steady.", "Move to brighter lighting."),
                eye_detector=SimulatedEyeDetectorAdapter(status="eye_detected"),
            ),
        ],
    )
    def test_non_accept_quality_gates_never_run_disease_inference(
        self, client: TestClient, adapter: SimulatedQualityAdapter
    ) -> None:
        client.app.dependency_overrides[get_quality_adapter] = lambda: adapter
        resp = client.post(
            "/api/v1/screening",
            data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
            files={"image": ("eye.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["outcome"] == "UNABLE_TO_ASSESS"
        assert data["disease_inference_ran"] is False
        assert data["disease"] is None
        assert data["quality"]["status"] == adapter._status
        if adapter._status == "RETAKE":
            assert "too_blurry" in data["quality"]["problems"]
            assert len(data["quality"]["instructions"]) == 2

    def test_accept_with_inference_exception_fails_closed_without_traceback(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("AURORA_RESEARCH_MODE", "true")
        app = create_app()
        app.dependency_overrides[get_quality_adapter] = lambda: SimulatedQualityAdapter(
            status="ACCEPT",
            screening_authorized=True,
        )
        app.dependency_overrides[get_disease_adapter] = lambda: _ErroringDiseaseAdapter()
        from dataclasses import replace

        from app.api.v1 import get_settings
        app.dependency_overrides[get_settings] = lambda: replace(
            app.state.settings, screening_authorized=True
        )

        # Override ScreeningService dependency via disease_adapter exception handling:
        # DiseaseScreeningAdapter.predict catches exceptions internally; test both
        # DiseaseScreeningAdapter error result and unhandled RuntimeError if raised.
        with TestClient(app, raise_server_exceptions=False) as test_client:
            resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes(), "image/png")},
            )
            # Unhandled RuntimeError -> 500 without leaking traceback or GREEN
            assert resp.status_code == 500
            assert "Traceback" not in resp.text
            assert "sensitive_path" not in resp.text
            assert "GREEN" not in resp.text

    def test_accept_with_disease_adapter_error_status_returns_unable_to_assess(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("AURORA_RESEARCH_MODE", "true")
        app = create_app()
        app.dependency_overrides[get_quality_adapter] = lambda: SimulatedQualityAdapter(
            status="ACCEPT",
            screening_authorized=True,
        )
        from dataclasses import replace

        from app.api.v1 import get_settings
        app.dependency_overrides[get_settings] = lambda: replace(
            app.state.settings, screening_authorized=True
        )

        class _FailClosedErrorAdapter:
            is_loaded = True

            def predict(
                self, image: Image.Image, quality_status: str
            ) -> DiseaseScreeningResult:
                return DiseaseScreeningResult(
                    status="error",
                    error_code="inference_failed",
                    error_message="Inference error: RuntimeError",
                    experimental_research_only=True,
                    clinically_validated=False,
                )

        app.dependency_overrides[get_disease_adapter] = lambda: _FailClosedErrorAdapter()

        with TestClient(app) as test_client:
            resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes(), "image/png")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["outcome"] == "UNABLE_TO_ASSESS"
            assert data["disease_inference_ran"] is False
            assert data["disease"]["status"] == "error"
            assert "Traceback" not in resp.text
            assert data["outcome"] != "GREEN"

    def test_accept_with_research_mode_enabled_never_returns_green(self, monkeypatch) -> None:
        monkeypatch.setenv("AURORA_RESEARCH_MODE", "true")
        app = create_app()
        app.dependency_overrides[get_quality_adapter] = lambda: SimulatedQualityAdapter(
            status="ACCEPT",
            screening_authorized=True,
        )
        from dataclasses import replace

        from app.api.v1 import get_settings
        app.dependency_overrides[get_settings] = lambda: replace(
            app.state.settings, screening_authorized=True
        )
        app.dependency_overrides[get_disease_adapter] = lambda: _CompletedDiseaseAdapter()

        with TestClient(app) as test_client:
            # Default UncertaintyAdapter abstains because calibrated=False
            resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes(), "image/png")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["disease_inference_ran"] is True
            assert data["experimental_research_only"] is True
            assert data["clinically_validated"] is False
            assert data["outcome"] == "UNABLE_TO_ASSESS"
            assert data["uncertainty"]["abstain"] is True
            assert data["uncertainty"]["calibrated"] is False

            # Even when uncertainty does not abstain, outcome is EXPERIMENTAL_RESEARCH_ONLY (never GREEN)
            app.dependency_overrides[get_uncertainty_adapter] = lambda: UncertaintyAdapter(
                require_calibrated=False
            )
            resp2 = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes(), "image/png")},
            )
            assert resp2.status_code == 200
            data2 = resp2.json()
            assert data2["disease_inference_ran"] is True
            assert data2["experimental_research_only"] is True
            assert data2["clinically_validated"] is False
            assert data2["outcome"] == "EXPERIMENTAL_RESEARCH_ONLY"
            assert data2["outcome"] != "GREEN"

    def test_visibility_claim_with_false_authorization_never_invokes_disease_adapter(
        self, monkeypatch
    ) -> None:
        """Reproduces Codex Round 5 finding: detector visibility/ACCEPT cannot authorize disease inference."""
        from types import SimpleNamespace

        from app.adapters.eye_detector_adapter import EyeDetectorAdapter
        from app.adapters.quality_adapter import QualityAssessmentAdapter

        monkeypatch.setenv("AURORA_RESEARCH_MODE", "true")
        app = create_app()

        def _visibility_claiming_detector(image: Image.Image):
            return SimpleNamespace(
                status="eye_detected",
                bbox=(10, 10, min(50, image.width), min(50, image.height)),
                visibility_established=True,
                reason="synthetic_claim",
            )

        real_quality = QualityAssessmentAdapter(
            eye_detector=EyeDetectorAdapter(detector=_visibility_claiming_detector)
        )

        class _SpyDiseaseAdapter:
            is_loaded = True
            model_version = "spy-v1"
            checkpoint_sha256 = "0" * 64

            def __init__(self) -> None:
                self.calls = 0

            def predict(self, image: Image.Image, quality_status: str) -> DiseaseScreeningResult:
                self.calls += 1
                raise AssertionError("Disease adapter must never be called when screening_authorized=False")

        spy = _SpyDiseaseAdapter()
        app.dependency_overrides[get_quality_adapter] = lambda: real_quality
        app.dependency_overrides[get_disease_adapter] = lambda: spy

        with TestClient(app) as test_client:
            q_resp = test_client.post(
                "/api/v1/image-quality",
                files={"image": ("eye.png", _make_png_bytes((256, 256)), "image/png")},
            )
            assert q_resp.status_code == 200
            q_data = q_resp.json()
            assert q_data["screening_authorized"] is False
            assert q_data["status"] != "ACCEPT"
            assert q_data["visibility"] == "unknown"

            s_resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes((256, 256)), "image/png")},
            )
            assert s_resp.status_code == 200
            s_data = s_resp.json()
            assert s_data["outcome"] == "UNABLE_TO_ASSESS"
            assert s_data["screening_authorized"] is False
            assert s_data["disease_inference_ran"] is False
            assert s_data["disease"] is None
            assert spy.calls == 0

            # Even a simulated ACCEPT with screening_authorized=False must not call disease adapter
            app.dependency_overrides[get_quality_adapter] = lambda: SimulatedQualityAdapter(
                status="ACCEPT",
                screening_authorized=False,
            )
            s2_resp = test_client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("eye.png", _make_png_bytes((256, 256)), "image/png")},
            )
            assert s2_resp.status_code == 200
            s2_data = s2_resp.json()
            assert s2_data["outcome"] == "UNABLE_TO_ASSESS"
            assert s2_data["reason"] == "screening_not_authorized"
            assert s2_data["disease_inference_ran"] is False
            assert spy.calls == 0


class TestUrgentRoutingAndLoggingPrivacy:
    @pytest.mark.parametrize("language", ["en", "hi"])
    @pytest.mark.parametrize(
        "payload,expected_rule",
        [
            ({"vision": "sudden"}, "sudden_vision_loss"),
            ({"chemical_exposure": "yes"}, "chemical_exposure"),
            ({"pain": "strong"}, "severe_eye_pain"),
            ({"injury": "yes"}, "eye_injury_or_foreign_body"),
        ],
    )
    def test_urgent_routing_without_image_in_en_and_hi(
        self,
        client: TestClient,
        language: str,
        payload: dict[str, str],
        expected_rule: str,
    ) -> None:
        resp = client.post(
            "/api/v1/screening",
            data={"symptoms_json": json.dumps(payload), "language": language},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["outcome"] == "RED"
        assert data["urgent_bypass"] is True
        assert expected_rule in data["triggered_rules"]
        assert data["disease_inference_ran"] is False
        assert data["quality"] is None
        assert data["disease"] is None
        if language == "hi":
            assert "112" in (data["guidance"]["emergency_guidance"] or "")

    def test_logging_privacy_contains_no_image_bytes_base64_or_symptoms(
        self, client: TestClient
    ) -> None:
        records: list[str] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(self.format(record))

        backend_logger = logging.getLogger("aurora.backend")
        handler = _CaptureHandler()
        backend_logger.addHandler(handler)
        try:
            png = _make_png_bytes((40, 40))
            client.post(
                "/api/v1/image-quality",
                files={"image": ("private_patient_eye.png", png, "image/png")},
            )
            client.post(
                "/api/v1/screening",
                data={"symptoms_json": _non_urgent_symptoms_json(), "language": "en"},
                files={"image": ("private_patient_eye.png", png, "image/png")},
            )
        finally:
            backend_logger.removeHandler(handler)

        joined = "\n".join(records)
        assert len(records) == 2
        assert "private_patient_eye.png" not in joined
        assert "iVBORw0KGgo" not in joined
        assert "redness" not in joined
        assert "1_2_days" not in joined
        assert "chemical_exposure" not in joined
        assert "symptoms_json" not in joined
