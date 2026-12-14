"""Typed adapter contracts for eye detection, quality gating, disease screening, and uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

EyeStatus = Literal["not_evaluated", "unavailable", "uncertain", "not_eye", "eye_detected"]
VisibilityStatus = Literal["unknown", "established"]
QualityStatus = Literal["ACCEPT", "RETAKE", "REJECT", "UNCERTAIN"]
DiseaseStatus = Literal["completed", "unavailable", "skipped", "error"]


@dataclass(frozen=True)
class EyeDetectionResult:
    """Normalized output from an eye-localization adapter."""

    status: EyeStatus
    bbox: tuple[int, int, int, int] | None = None
    visibility: VisibilityStatus = "unknown"
    available: bool = False
    is_simulated: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class QualityAssessmentResult:
    """Normalized output from an image quality and eligibility gate."""

    status: QualityStatus
    eye_status: EyeStatus = "unavailable"
    eye_bbox: tuple[int, int, int, int] | None = None
    visibility: VisibilityStatus = "unknown"
    problems: tuple[str, ...] = ()
    instructions: tuple[str, ...] = ()
    measurements: dict[str, Any] = field(default_factory=dict)
    available: bool = False
    is_simulated: bool = False
    uncertainty: str = ""
    processing_ms: float = 0.0
    screening_authorized: bool = False


@dataclass(frozen=True)
class DiseaseScreeningResult:
    """Experimental disease classifier output (never clinically validated)."""

    status: DiseaseStatus
    predicted_class: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    architecture: str | None = None
    model_version: str | None = None
    checkpoint_sha256: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    experimental_research_only: bool = True
    clinically_validated: bool = False


@dataclass(frozen=True)
class UncertaintyResult:
    """Uncertainty and abstention evaluation for classifier probabilities."""

    abstain: bool = True
    calibrated: bool = False
    normalized_entropy: float | None = None
    top_margin: float | None = None
    reason: str | None = None
