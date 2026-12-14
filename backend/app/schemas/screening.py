"""Pydantic request/response models for AURORA screening endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SymptomInput(BaseModel):
    """Structured symptom answers aligned with ``docs/FRONTEND_SAFETY_SPEC.md``."""

    eye: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    duration: str | None = None
    pain: str | None = None
    vision: str | None = None
    injury: str | None = None
    chemical_exposure: str | None = None
    contact_lens: str | None = None


class GuidanceMessage(BaseModel):
    """Localized user-facing guidance message."""

    title: str
    summary: str
    do_not_delay_note: str | None = None
    provider_type: str | None = None
    emergency_guidance: str | None = None
    retake_guidance: str | None = None
    next_step: str | None = None


class ImageQualityResponse(BaseModel):
    """Response schema for ``POST /api/v1/image-quality`` and embedded screening quality."""

    status: Literal["ACCEPT", "RETAKE", "REJECT", "UNCERTAIN"]
    eye_status: Literal["not_evaluated", "unavailable", "uncertain", "not_eye", "eye_detected"]
    eye_bbox: list[int] | None = None
    visibility: Literal["unknown", "established"]
    problems: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)
    available: bool
    is_simulated: bool
    uncertainty: str = ""
    processing_ms: float = 0.0
    screening_authorized: bool = False
    measurements: dict[str, dict[str, Any]] = Field(default_factory=dict)
    width: int | None = None
    height: int | None = None
    format: str | None = None


class DiseaseOutputSchema(BaseModel):
    """Experimental disease classifier payload (never clinically validated)."""

    status: Literal["completed", "unavailable", "skipped", "error"]
    predicted_class: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    architecture: str | None = None
    model_version: str | None = None
    checkpoint_sha256: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    experimental_research_only: bool = True
    clinically_validated: bool = False


class UncertaintyOutputSchema(BaseModel):
    """Uncertainty and abstention metrics."""

    abstain: bool
    calibrated: bool
    normalized_entropy: float | None = None
    top_margin: float | None = None
    reason: str | None = None


class ScreeningResponse(BaseModel):
    """Response schema for ``POST /api/v1/screening``."""

    outcome: Literal["RED", "UNABLE_TO_ASSESS", "EXPERIMENTAL_RESEARCH_ONLY"]
    urgent_bypass: bool
    triggered_rules: list[str] = Field(default_factory=list)
    disease_inference_ran: bool
    screening_authorized: bool = False
    clinically_validated: bool = False
    experimental_research_only: bool = True
    safety_rules_version: str
    safety_rules_status: str
    reason: str | None = None
    non_diagnostic_notice: str
    guidance: GuidanceMessage
    quality: ImageQualityResponse | None = None
    disease: DiseaseOutputSchema | None = None
    uncertainty: UncertaintyOutputSchema | None = None


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["ok"] = "ok"
    service: str = "aurora-backend"


class ReadinessResponse(BaseModel):
    """Readiness probe response."""

    status: Literal["ready", "degraded"]
    safety_rules_loaded: bool
    research_mode: bool
    disease_model_loaded: bool
    quality_gate_available: bool


class CapabilitiesResponse(BaseModel):
    """Backend capability advertisement."""

    clinically_validated: bool = False
    experimental_research_only: bool = True
    research_mode: bool
    safety_rules_version: str
    safety_rules_status: str
    quality_gate_available: bool
    quality_gate_simulated: bool
    eye_detector_available: bool
    eye_detector_simulated: bool
    disease_model_loaded: bool
    disease_model_version: str | None = None
    disease_checkpoint_sha256: str | None = None
    supported_languages: list[str] = Field(default_factory=lambda: ["en", "hi"])
    max_upload_bytes: int
    max_image_pixels: int
