"""Version 1 API endpoints and dependency injection providers for AURORA."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ..adapters.disease_adapter import DiseaseScreeningAdapter
from ..adapters.eye_detector_adapter import EyeDetectorAdapter
from ..adapters.quality_adapter import QualityAssessmentAdapter
from ..adapters.uncertainty_adapter import UncertaintyAdapter
from ..core.config import Settings
from ..core.logging import get_logger, log_request_event
from ..core.security import InvalidImageError, PayloadTooLargeError
from ..schemas.screening import (
    CapabilitiesResponse,
    HealthResponse,
    ImageQualityResponse,
    ReadinessResponse,
    ScreeningResponse,
    SymptomInput,
)
from ..services.safety_router import SafetyRouter
from ..services.screening_service import ScreeningService

logger = get_logger()
router = APIRouter()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_safety_router(request: Request) -> SafetyRouter:
    return request.app.state.safety_router


def get_eye_detector_adapter(request: Request) -> EyeDetectorAdapter:
    return request.app.state.eye_detector_adapter


def get_quality_adapter(request: Request) -> QualityAssessmentAdapter:
    return request.app.state.quality_adapter


def get_disease_adapter(request: Request) -> DiseaseScreeningAdapter:
    return request.app.state.disease_adapter


def get_uncertainty_adapter(request: Request) -> UncertaintyAdapter:
    return request.app.state.uncertainty_adapter


def get_semaphore(request: Request) -> asyncio.Semaphore:
    return request.app.state.semaphore


def get_screening_service(
    settings: Annotated[Settings, Depends(get_settings)],
    safety_router: Annotated[SafetyRouter, Depends(get_safety_router)],
    quality_adapter: Annotated[QualityAssessmentAdapter, Depends(get_quality_adapter)],
    disease_adapter: Annotated[DiseaseScreeningAdapter, Depends(get_disease_adapter)],
    uncertainty_adapter: Annotated[UncertaintyAdapter, Depends(get_uncertainty_adapter)],
) -> ScreeningService:
    return ScreeningService(
        settings=settings,
        safety_router=safety_router,
        quality_adapter=quality_adapter,
        disease_adapter=disease_adapter,
        uncertainty_adapter=uncertainty_adapter,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse()


@router.get("/ready", response_model=ReadinessResponse, tags=["system"])
async def ready(
    safety_router: Annotated[SafetyRouter, Depends(get_safety_router)],
    settings: Annotated[Settings, Depends(get_settings)],
    disease_adapter: Annotated[DiseaseScreeningAdapter, Depends(get_disease_adapter)],
    quality_adapter: Annotated[QualityAssessmentAdapter, Depends(get_quality_adapter)],
) -> ReadinessResponse:
    """Readiness probe reporting loaded safety rules, quality gate, and model status."""
    is_ready = safety_router.is_loaded
    return ReadinessResponse(
        status="ready" if is_ready else "degraded",
        safety_rules_loaded=safety_router.is_loaded,
        research_mode=settings.research_mode,
        disease_model_loaded=disease_adapter.is_loaded,
        quality_gate_available=quality_adapter.available,
    )


@router.get("/api/v1/capabilities", response_model=CapabilitiesResponse, tags=["v1"])
async def capabilities(
    settings: Annotated[Settings, Depends(get_settings)],
    safety_router: Annotated[SafetyRouter, Depends(get_safety_router)],
    quality_adapter: Annotated[QualityAssessmentAdapter, Depends(get_quality_adapter)],
    eye_detector_adapter: Annotated[EyeDetectorAdapter, Depends(get_eye_detector_adapter)],
    disease_adapter: Annotated[DiseaseScreeningAdapter, Depends(get_disease_adapter)],
) -> CapabilitiesResponse:
    """Advertise non-diagnostic backend capabilities and upload limits."""
    return CapabilitiesResponse(
        clinically_validated=False,
        experimental_research_only=True,
        research_mode=settings.research_mode,
        safety_rules_version=safety_router.version,
        safety_rules_status=safety_router.status,
        quality_gate_available=quality_adapter.available,
        quality_gate_simulated=quality_adapter.is_simulated,
        eye_detector_available=eye_detector_adapter.available,
        eye_detector_simulated=eye_detector_adapter.is_simulated,
        disease_model_loaded=disease_adapter.is_loaded,
        disease_model_version=disease_adapter.model_version,
        disease_checkpoint_sha256=disease_adapter.checkpoint_sha256,
        max_upload_bytes=settings.max_upload_bytes,
        max_image_pixels=settings.max_image_pixels,
    )


@router.post("/api/v1/image-quality", response_model=ImageQualityResponse, tags=["v1"])
async def image_quality(
    image: Annotated[UploadFile, File(...)],
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[ScreeningService, Depends(get_screening_service)],
    semaphore: Annotated[asyncio.Semaphore, Depends(get_semaphore)],
) -> ImageQualityResponse:
    """Validate an uploaded image in memory and run the fail-closed quality gate."""
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    error_code: str | None = None
    status_code = status.HTTP_200_OK
    outcome: str | None = None

    try:
        raw_bytes = await image.read(settings.max_upload_bytes + 1)
        async with semaphore:
            result = await asyncio.wait_for(
                run_in_threadpool(service.assess_image_quality, raw_bytes),
                timeout=settings.request_timeout_sec,
            )
        outcome = result.status
        return result
    except PayloadTooLargeError as exc:
        status_code = status.HTTP_413_CONTENT_TOO_LARGE
        error_code = "payload_too_large"
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except InvalidImageError as exc:
        status_code = status.HTTP_400_BAD_REQUEST
        error_code = "invalid_image"
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except asyncio.TimeoutError as exc:
        status_code = status.HTTP_504_GATEWAY_TIMEOUT
        error_code = "request_timeout"
        raise HTTPException(
            status_code=status_code, detail="Image quality assessment timed out."
        ) from exc
    finally:
        await image.close()
        log_request_event(
            logger,
            request_id=request_id,
            endpoint="/api/v1/image-quality",
            method="POST",
            status_code=status_code,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            error_code=error_code,
            outcome=outcome,
        )


@router.post("/api/v1/screening", response_model=ScreeningResponse, tags=["v1"])
async def screening(
    symptoms_json: Annotated[str, Form(...)],
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[ScreeningService, Depends(get_screening_service)],
    semaphore: Annotated[asyncio.Semaphore, Depends(get_semaphore)],
    language: Annotated[Literal["en", "hi"], Form()] = "en",
    image: Annotated[UploadFile | None, File()] = None,
) -> ScreeningResponse:
    """Run urgent red-flag routing, quality gating, and optional experimental screening."""
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    error_code: str | None = None
    status_code = status.HTTP_200_OK
    outcome: str | None = None

    try:
        try:
            symptoms = SymptomInput.model_validate_json(symptoms_json)
        except ValidationError as exc:
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
            error_code = "invalid_symptoms_json"
            raise HTTPException(
                status_code=status_code,
                detail="Invalid symptoms_json payload.",
            ) from exc

        raw_bytes: bytes | None = None
        if image is not None:
            raw_bytes = await image.read(settings.max_upload_bytes + 1)

        async with semaphore:
            result = await asyncio.wait_for(
                run_in_threadpool(service.screen, symptoms, raw_bytes, language),
                timeout=settings.request_timeout_sec,
            )
        outcome = result.outcome
        return result
    except HTTPException:
        raise
    except PayloadTooLargeError as exc:
        status_code = status.HTTP_413_CONTENT_TOO_LARGE
        error_code = "payload_too_large"
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except InvalidImageError as exc:
        status_code = status.HTTP_400_BAD_REQUEST
        error_code = "invalid_image"
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except asyncio.TimeoutError as exc:
        status_code = status.HTTP_504_GATEWAY_TIMEOUT
        error_code = "request_timeout"
        raise HTTPException(
            status_code=status_code, detail="Screening request timed out."
        ) from exc
    finally:
        if image is not None:
            await image.close()
        log_request_event(
            logger,
            request_id=request_id,
            endpoint="/api/v1/screening",
            method="POST",
            status_code=status_code,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            error_code=error_code,
            outcome=outcome,
        )
