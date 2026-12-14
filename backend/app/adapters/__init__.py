"""Adapter interfaces and implementations for AURORA backend."""

from .base import (
    DiseaseScreeningResult,
    EyeDetectionResult,
    QualityAssessmentResult,
    UncertaintyResult,
)
from .disease_adapter import DiseaseScreeningAdapter
from .eye_detector_adapter import EyeDetectorAdapter
from .quality_adapter import QualityAssessmentAdapter
from .simulated import SimulatedEyeDetectorAdapter, SimulatedQualityAdapter
from .uncertainty_adapter import UncertaintyAdapter

__all__ = [
    "DiseaseScreeningAdapter",
    "DiseaseScreeningResult",
    "EyeDetectionResult",
    "EyeDetectorAdapter",
    "QualityAssessmentAdapter",
    "QualityAssessmentResult",
    "SimulatedEyeDetectorAdapter",
    "SimulatedQualityAdapter",
    "UncertaintyAdapter",
    "UncertaintyResult",
]
