"""Fail-closed image quality assessment adapter wrapping ``aurora.quality`` when available."""

from __future__ import annotations

from typing import Any

from PIL import Image

from .base import QualityAssessmentResult
from .eye_detector_adapter import EyeDetectorAdapter


class QualityAssessmentAdapter:
    """Wraps ``aurora.quality`` in memory when available; otherwise fails closed."""

    def __init__(self, eye_detector: EyeDetectorAdapter | None = None) -> None:
        self._eye_detector = eye_detector or EyeDetectorAdapter()
        self._quality_available = False
        self._config: Any = None
        try:
            from pathlib import Path

            from aurora.quality.config import QualityConfig
            from aurora.quality.eligibility import FEEDBACK, quality_problems  # noqa: F401
            from aurora.quality.quality_metrics import measure  # noqa: F401

            qcfg_path = Path("configs/quality_config.yaml")
            self._config = QualityConfig.load(qcfg_path) if qcfg_path.exists() else QualityConfig()
            self._quality_available = True
        except Exception:  # noqa: BLE001 - fail closed when aurora.quality is absent
            self._quality_available = False
            self._config = None

    @property
    def available(self) -> bool:
        return self._quality_available

    @property
    def is_simulated(self) -> bool:
        return False

    def assess(self, image: Image.Image) -> QualityAssessmentResult:
        """Assess image quality in memory without writing user images to disk."""
        if not self._quality_available:
            return QualityAssessmentResult(
                status="UNCERTAIN",
                eye_status="unavailable",
                eye_bbox=None,
                visibility="unknown",
                problems=("quality_gate_unavailable",),
                instructions=(
                    "Automated image quality assessment is currently unavailable.",
                ),
                measurements={},
                available=False,
                is_simulated=False,
                uncertainty="quality_module_unavailable",
            )

        try:
            from aurora.quality.integration import assess_decoded_capture

            envelope = assess_decoded_capture(
                image,
                self._config,
                self._eye_detector.raw_detector,
            )
            cap = envelope.get("capture") or {}
            raw_bbox = cap.get("eye_bbox")
            eye_bbox = (
                (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
                if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4
                else None
            )
            status = str(cap.get("status") or "UNCERTAIN")
            if status not in {"ACCEPT", "RETAKE", "REJECT", "UNCERTAIN"}:
                status = "UNCERTAIN"
            # Defense in depth: never authorize screening from capture unless envelope explicitly grants it
            screening_auth = envelope.get("screening_authorized") is True and status == "ACCEPT"
            return QualityAssessmentResult(
                status=status,  # type: ignore[arg-type]
                eye_status=str(cap.get("eye_status") or "unavailable"),  # type: ignore[arg-type]
                eye_bbox=eye_bbox,
                visibility="unknown",
                problems=tuple(str(p) for p in (cap.get("problems") or ())),
                instructions=tuple(str(i) for i in (cap.get("instructions") or ())),
                measurements=dict(cap.get("measurements") or {}),
                available=True,
                is_simulated=False,
                uncertainty=str(cap.get("uncertainty") or ""),
                processing_ms=float(cap.get("processing_ms") or 0.0),
                screening_authorized=screening_auth,
            )
        except Exception as exc:  # noqa: BLE001, pragma: no cover - defensive fail-closed guard
            return QualityAssessmentResult(
                status="UNCERTAIN",
                eye_status="unavailable",
                eye_bbox=None,
                visibility="unknown",
                problems=("quality_assessment_error",),
                instructions=("Unable to verify image quality.",),
                measurements={},
                available=False,
                is_simulated=False,
                uncertainty=f"quality_error: {type(exc).__name__}",
            )
