"""Explicitly simulated adapters for tests and offline contract verification ONLY.

NEVER enable these adapters by default in production. Every result returned from
these adapters sets ``is_simulated=True``.
"""

from __future__ import annotations

from PIL import Image

from .base import (
    EyeDetectionResult,
    EyeStatus,
    QualityAssessmentResult,
    QualityStatus,
    VisibilityStatus,
)


class SimulatedEyeDetectorAdapter:
    """Simulated eye detector for unit/integration contract tests."""

    def __init__(
        self,
        *,
        status: EyeStatus = "eye_detected",
        visibility: VisibilityStatus = "established",
        reason: str | None = "simulated_for_testing",
    ) -> None:
        self._status = status
        self._visibility = visibility
        self._reason = reason

    @property
    def available(self) -> bool:
        return True

    @property
    def is_simulated(self) -> bool:
        return True

    def detect(self, image: Image.Image) -> EyeDetectionResult:
        bbox = (0, 0, image.width, image.height) if self._status == "eye_detected" else None
        vis: VisibilityStatus = (
            self._visibility if self._status == "eye_detected" else "unknown"
        )
        return EyeDetectionResult(
            status=self._status,
            bbox=bbox,
            visibility=vis,
            available=True,
            is_simulated=True,
            reason=self._reason,
        )


class SimulatedQualityAdapter:
    """Simulated quality gate for unit/integration contract tests."""

    def __init__(
        self,
        *,
        status: QualityStatus = "ACCEPT",
        problems: tuple[str, ...] = (),
        instructions: tuple[str, ...] = (),
        screening_authorized: bool = False,
        eye_detector: SimulatedEyeDetectorAdapter | None = None,
    ) -> None:
        self._status = status
        self._problems = problems
        self._instructions = instructions
        self._screening_authorized = screening_authorized
        self._eye_detector = eye_detector or SimulatedEyeDetectorAdapter()

    @property
    def available(self) -> bool:
        return True

    @property
    def is_simulated(self) -> bool:
        return True

    def assess(self, image: Image.Image) -> QualityAssessmentResult:
        eye_res = self._eye_detector.detect(image)
        return QualityAssessmentResult(
            status=self._status,
            eye_status=eye_res.status,
            eye_bbox=eye_res.bbox,
            visibility=eye_res.visibility,
            problems=self._problems,
            instructions=self._instructions,
            measurements={"whole_image": {"width": image.width, "height": image.height}},
            available=True,
            is_simulated=True,
            uncertainty="simulated_for_testing",
            screening_authorized=self._screening_authorized,
        )
