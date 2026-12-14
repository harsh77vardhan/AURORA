"""FastAPI application factory and lifespan management for AURORA."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .adapters.disease_adapter import DiseaseScreeningAdapter
from .adapters.eye_detector_adapter import EyeDetectorAdapter
from .adapters.quality_adapter import QualityAssessmentAdapter
from .adapters.uncertainty_adapter import UncertaintyAdapter
from .api.v1 import router as v1_router
from .core.config import Settings
from .services.safety_router import SafetyRouter


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize safety rules, fail-closed adapters, and optional local model."""
    settings = Settings.from_env()
    safety_router = SafetyRouter(settings.safety_rules_path)
    eye_detector_adapter = EyeDetectorAdapter.from_settings(settings)
    quality_adapter = QualityAssessmentAdapter(eye_detector=eye_detector_adapter)
    disease_adapter = DiseaseScreeningAdapter(
        checkpoint_path=settings.checkpoint_path,
        preprocessing_config_path=settings.preprocessing_config_path,
        research_mode_enabled=settings.research_mode,
        expected_sha256=settings.expected_checkpoint_sha256,
        device="cpu",
    )
    if settings.research_mode:
        disease_adapter.load()

    app.state.settings = settings
    app.state.safety_router = safety_router
    app.state.eye_detector_adapter = eye_detector_adapter
    app.state.quality_adapter = quality_adapter
    app.state.disease_adapter = disease_adapter
    app.state.uncertainty_adapter = UncertaintyAdapter()
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
    yield


def create_app() -> FastAPI:
    """Create and configure the AURORA FastAPI application."""
    settings = Settings.from_env()
    application = FastAPI(
        title="AURORA Screening Research API",
        version="0.1.0",
        description=(
            "Non-diagnostic anterior eye screening and safety-routing research backend. "
            "Not clinically validated."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    application.include_router(v1_router)
    return application


app = create_app()
