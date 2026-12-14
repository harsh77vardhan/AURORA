"""Screening orchestration service enforcing urgent bypass and fail-closed gating."""

from __future__ import annotations

from typing import Literal

from ..adapters.base import QualityAssessmentResult
from ..adapters.disease_adapter import DiseaseScreeningAdapter
from ..adapters.quality_adapter import QualityAssessmentAdapter
from ..adapters.uncertainty_adapter import UncertaintyAdapter
from ..core.config import Settings
from ..core.security import DecodedImage, validate_and_decode_image
from ..schemas.screening import (
    DiseaseOutputSchema,
    ImageQualityResponse,
    ScreeningResponse,
    SymptomInput,
    UncertaintyOutputSchema,
)
from .safety_router import SafetyRouter


def _quality_to_schema(
    quality: QualityAssessmentResult,
    decoded: DecodedImage | None = None,
) -> ImageQualityResponse:
    return ImageQualityResponse(
        status=quality.status,
        eye_status=quality.eye_status,
        eye_bbox=list(quality.eye_bbox) if quality.eye_bbox is not None else None,
        visibility=quality.visibility,
        problems=list(quality.problems),
        instructions=list(quality.instructions),
        available=quality.available,
        is_simulated=quality.is_simulated,
        uncertainty=quality.uncertainty,
        processing_ms=quality.processing_ms,
        screening_authorized=quality.screening_authorized,
        measurements={
            str(k): dict(v)
            for k, v in (quality.measurements or {}).items()
            if isinstance(v, dict)
        },
        width=decoded.width if decoded is not None else None,
        height=decoded.height if decoded is not None else None,
        format=decoded.format if decoded is not None else None,
    )


class ScreeningService:
    """Orchestrates safety routing, quality gating, and optional experimental screening."""

    def __init__(
        self,
        *,
        settings: Settings,
        safety_router: SafetyRouter,
        quality_adapter: QualityAssessmentAdapter,
        disease_adapter: DiseaseScreeningAdapter,
        uncertainty_adapter: UncertaintyAdapter,
    ) -> None:
        self.settings = settings
        self.safety_router = safety_router
        self.quality_adapter = quality_adapter
        self.disease_adapter = disease_adapter
        self.uncertainty_adapter = uncertainty_adapter

    def assess_image_quality(self, raw_bytes: bytes) -> ImageQualityResponse:
        """Validate/decode image in memory and run the quality/eye eligibility gate."""
        decoded = validate_and_decode_image(
            raw_bytes,
            max_bytes=self.settings.max_upload_bytes,
            max_pixels=self.settings.max_image_pixels,
        )
        quality = self.quality_adapter.assess(decoded.image)
        return _quality_to_schema(quality, decoded)

    def screen(
        self,
        symptoms: SymptomInput,
        raw_bytes: bytes | None,
        language: Literal["en", "hi"] = "en",
    ) -> ScreeningResponse:
        """Run 3-stage fail-closed screening:

        1. Deterministic urgent symptom routing (immediate RED bypass).
        2. In-memory image validation & quality gate (UNABLE_TO_ASSESS if not ACCEPT).
        3. Experimental disease inference + uncertainty (never outputs GREEN clearance).
        """
        notice = self.safety_router.non_diagnostic_notice(language)
        rules_version = self.safety_router.version
        rules_status = self.safety_router.status

        # 1. Urgent symptom routing FIRST — short-circuit regardless of image/model.
        route = self.safety_router.evaluate_symptoms(symptoms, language=language)
        if route.urgent_bypass and route.guidance is not None:
            return ScreeningResponse(
                outcome="RED",
                urgent_bypass=True,
                triggered_rules=list(route.triggered_rules),
                disease_inference_ran=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason="urgent_red_flag_detected",
                non_diagnostic_notice=notice,
                guidance=route.guidance,
                quality=None,
                disease=None,
                uncertainty=None,
            )

        # 2. Image validation & eye/quality gate.
        if raw_bytes is None:
            return ScreeningResponse(
                outcome="UNABLE_TO_ASSESS",
                urgent_bypass=False,
                triggered_rules=[],
                disease_inference_ran=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason="image_missing",
                non_diagnostic_notice=notice,
                guidance=self.safety_router.get_guidance("unable_to_assess", language),
                quality=None,
                disease=None,
                uncertainty=None,
            )

        decoded = validate_and_decode_image(
            raw_bytes,
            max_bytes=self.settings.max_upload_bytes,
            max_pixels=self.settings.max_image_pixels,
        )
        quality = self.quality_adapter.assess(decoded.image)
        quality_schema = _quality_to_schema(quality, decoded)

        if quality.status != "ACCEPT":
            return ScreeningResponse(
                outcome="UNABLE_TO_ASSESS",
                urgent_bypass=False,
                triggered_rules=[],
                disease_inference_ran=False,
                screening_authorized=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason=f"quality_gate_{quality.status.lower()}",
                non_diagnostic_notice=notice,
                guidance=self.safety_router.get_guidance("unable_to_assess", language),
                quality=quality_schema,
                disease=None,
                uncertainty=None,
            )

        if quality.screening_authorized is not True or self.settings.screening_authorized is not True:
            return ScreeningResponse(
                outcome="UNABLE_TO_ASSESS",
                urgent_bypass=False,
                triggered_rules=[],
                disease_inference_ran=False,
                screening_authorized=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason="screening_not_authorized",
                non_diagnostic_notice=notice,
                guidance=self.safety_router.get_guidance("unable_to_assess", language),
                quality=quality_schema,
                disease=None,
                uncertainty=None,
            )

        # 3. Experimental disease screening + uncertainty (only when authorized & research_mode=True).
        if not self.settings.research_mode:
            return ScreeningResponse(
                outcome="UNABLE_TO_ASSESS",
                urgent_bypass=False,
                triggered_rules=[],
                disease_inference_ran=False,
                screening_authorized=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason="research_mode_disabled",
                non_diagnostic_notice=notice,
                guidance=self.safety_router.get_guidance("unable_to_assess", language),
                quality=quality_schema,
                disease=None,
                uncertainty=None,
            )

        disease = self.disease_adapter.predict(decoded.image, quality.status)
        disease_schema = DiseaseOutputSchema(
            status=disease.status,
            predicted_class=disease.predicted_class,
            confidence=disease.confidence,
            probabilities=disease.probabilities,
            architecture=disease.architecture,
            model_version=disease.model_version,
            checkpoint_sha256=disease.checkpoint_sha256,
            error_code=disease.error_code,
            error_message=disease.error_message,
            experimental_research_only=True,
            clinically_validated=False,
        )

        if disease.status != "completed":
            return ScreeningResponse(
                outcome="UNABLE_TO_ASSESS",
                urgent_bypass=False,
                triggered_rules=[],
                disease_inference_ran=False,
                clinically_validated=False,
                experimental_research_only=True,
                safety_rules_version=rules_version,
                safety_rules_status=rules_status,
                reason=disease.error_code or "disease_inference_unavailable",
                non_diagnostic_notice=notice,
                guidance=self.safety_router.get_guidance("unable_to_assess", language),
                quality=quality_schema,
                disease=disease_schema,
                uncertainty=None,
            )

        uncertainty = self.uncertainty_adapter.evaluate(
            disease.probabilities,
            calibrated=False,
        )
        uncertainty_schema = UncertaintyOutputSchema(
            abstain=uncertainty.abstain,
            calibrated=uncertainty.calibrated,
            normalized_entropy=uncertainty.normalized_entropy,
            top_margin=uncertainty.top_margin,
            reason=uncertainty.reason,
        )

        # Never output reassuring GREEN clinical clearance.
        outcome: Literal["UNABLE_TO_ASSESS", "EXPERIMENTAL_RESEARCH_ONLY"] = (
            "UNABLE_TO_ASSESS" if uncertainty.abstain else "EXPERIMENTAL_RESEARCH_ONLY"
        )
        guidance_key = (
            "unable_to_assess" if uncertainty.abstain else "experimental_research"
        )
        return ScreeningResponse(
            outcome=outcome,
            urgent_bypass=False,
            triggered_rules=[],
            disease_inference_ran=True,
            clinically_validated=False,
            experimental_research_only=True,
            safety_rules_version=rules_version,
            safety_rules_status=rules_status,
            reason=uncertainty.reason or "experimental_research_only",
            non_diagnostic_notice=notice,
            guidance=self.safety_router.get_guidance(guidance_key, language),
            quality=quality_schema,
            disease=disease_schema,
            uncertainty=uncertainty_schema,
        )
