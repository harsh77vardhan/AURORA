"""Environment-driven settings for the AURORA FastAPI backend."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CORS_ORIGINS = ["http://127.0.0.1:4173", "http://localhost:4173"]


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [item.strip() for item in stripped.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Backend runtime settings loaded from ``AURORA_*`` environment variables."""

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    max_upload_bytes: int = 10_000_000
    max_image_pixels: int = 16_000_000
    research_mode: bool = False
    screening_authorized: bool = False
    checkpoint_path: Path = Path("models/checkpoints/best_model.pt")
    expected_checkpoint_sha256: str | None = None
    eye_detector_checkpoint_path: Path | None = None
    eye_detector_expected_sha256: str | None = None
    eye_detector_model_version: str | None = None
    eye_detector_review_reference: str | None = None
    preprocessing_config_path: Path = Path("configs/preprocessing_config.yaml")
    safety_rules_path: Path = Path("configs/safety_rules.yaml")
    request_timeout_sec: float = 15.0
    max_concurrent_requests: int = 4

    @classmethod
    def from_env(cls) -> Settings:
        """Construct ``Settings`` from process environment variables."""
        return cls(
            api_host=os.getenv("AURORA_API_HOST", "127.0.0.1"),
            api_port=int(os.getenv("AURORA_API_PORT", "8000")),
            cors_origins=_parse_cors_origins(os.getenv("AURORA_CORS_ORIGINS")),
            max_upload_bytes=int(os.getenv("AURORA_MAX_UPLOAD_BYTES", "10000000")),
            max_image_pixels=int(os.getenv("AURORA_MAX_IMAGE_PIXELS", "16000000")),
            research_mode=_parse_bool(os.getenv("AURORA_RESEARCH_MODE"), False),
            checkpoint_path=Path(
                os.getenv("AURORA_CHECKPOINT_PATH", "models/checkpoints/best_model.pt")
            ),
            expected_checkpoint_sha256=(
                os.getenv("AURORA_EXPECTED_CHECKPOINT_SHA256", "").strip().lower() or None
            ),
            eye_detector_checkpoint_path=(
                Path(os.getenv("AURORA_EYE_DETECTOR_CHECKPOINT_PATH", "").strip())
                if os.getenv("AURORA_EYE_DETECTOR_CHECKPOINT_PATH", "").strip()
                else None
            ),
            eye_detector_expected_sha256=(
                os.getenv("AURORA_EYE_DETECTOR_SHA256", "").strip().lower() or None
            ),
            eye_detector_model_version=(
                os.getenv("AURORA_EYE_DETECTOR_MODEL_VERSION", "").strip() or None
            ),
            eye_detector_review_reference=(
                os.getenv("AURORA_EYE_DETECTOR_REVIEW_REF", "").strip() or None
            ),
            preprocessing_config_path=Path(
                os.getenv("AURORA_PREPROCESSING_CONFIG", "configs/preprocessing_config.yaml")
            ),
            safety_rules_path=Path(
                os.getenv("AURORA_SAFETY_RULES_PATH", "configs/safety_rules.yaml")
            ),
            request_timeout_sec=float(os.getenv("AURORA_REQUEST_TIMEOUT_SEC", "15.0")),
            max_concurrent_requests=max(
                1, int(os.getenv("AURORA_MAX_CONCURRENT_REQUESTS", "4"))
            ),
        )
