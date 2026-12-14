"""Fail-closed eye detector adapter wrapping ``aurora.quality`` when available."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PIL import Image

from .base import EyeDetectionResult, EyeStatus


class EyeDetectorAdapter:
    """Wraps ``aurora.quality.eye_detection`` if installed, else fails closed."""

    def __init__(self, detector: Callable[[Image.Image], Any] | None = None) -> None:
        self._detector = detector
        self._module_available = False
        if self._detector is None:
            try:
                from aurora.quality.eye_detection import unavailable_detector

                self._detector = unavailable_detector
                self._module_available = True
            except ImportError:
                self._detector = None
                self._module_available = False
        else:
            self._module_available = True

    @classmethod
    def from_settings(cls, settings: Any) -> EyeDetectorAdapter:
        """Load an approved research eye detector if pinned in settings, else fail closed."""
        ckpt_path = getattr(settings, "eye_detector_checkpoint_path", None)
        sha = getattr(settings, "eye_detector_expected_sha256", None)
        ver = getattr(settings, "eye_detector_model_version", None)
        ref = getattr(settings, "eye_detector_review_reference", None)
        if not (ckpt_path and sha and ver and ref):
            return cls()
        try:
            from aurora.quality.artifacts import ResearchApproval
            from aurora.quality.detector.inference import load_eye_detector

            approval = ResearchApproval(
                artifact_sha256=sha,
                model_version=ver,
                review_reference=ref,
            )
            detector = load_eye_detector(
                ckpt_path,
                expected_sha256=sha,
                research_approval=approval,
            )
            return cls(detector=detector)
        except Exception:  # noqa: BLE001 - fail closed if detector load or approval fails
            return cls()

    @property
    def raw_detector(self) -> Callable[[Image.Image], Any] | None:
        return self._detector

    @property
    def available(self) -> bool:
        return self._module_available and self._detector is not None

    @property
    def is_simulated(self) -> bool:
        return False

    def detect(self, image: Image.Image) -> EyeDetectionResult:
        """Run eye detection and enforce fail-closed invariants."""
        if not self.available or self._detector is None:
            return EyeDetectionResult(
                status="unavailable",
                bbox=None,
                visibility="unknown",
                available=False,
                is_simulated=False,
                reason="eye_detector_unavailable",
            )

        try:
            raw = self._detector(image)
        except Exception as exc:  # noqa: BLE001, pragma: no cover - defensive fail-closed guard
            return EyeDetectionResult(
                status="uncertain",
                bbox=None,
                visibility="unknown",
                available=False,
                is_simulated=False,
                reason=f"eye_detector_error: {type(exc).__name__}",
            )

        status: EyeStatus = getattr(raw, "status", "unavailable")
        bbox = getattr(raw, "bbox", None)
        visibility_established = bool(getattr(raw, "visibility_established", False))
        reason = getattr(raw, "reason", None)

        if status not in {"not_evaluated", "unavailable", "uncertain", "not_eye", "eye_detected"}:
            return EyeDetectionResult(
                status="uncertain",
                bbox=None,
                visibility="unknown",
                available=False,
                is_simulated=False,
                reason="invalid_detector_status",
            )

        if status != "eye_detected":
            return EyeDetectionResult(
                status=status,
                bbox=None,
                visibility="unknown",
                available=status != "unavailable",
                is_simulated=False,
                reason=reason,
            )

        valid_bbox = (
            isinstance(bbox, tuple)
            and len(bbox) == 4
            and all(isinstance(v, int) for v in bbox)
            and 0 <= bbox[0] < bbox[2] <= image.width
            and 0 <= bbox[1] < bbox[3] <= image.height
        )
        if not valid_bbox:
            return EyeDetectionResult(
                status="uncertain",
                bbox=None,
                visibility="unknown",
                available=False,
                is_simulated=False,
                reason="invalid_eye_bbox",
            )

        return EyeDetectionResult(
            status="eye_detected",
            bbox=bbox,
            visibility="established" if visibility_established else "unknown",
            available=True,
            is_simulated=False,
            reason=reason,
        )
