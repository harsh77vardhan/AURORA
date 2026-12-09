"""Experimental image eligibility checks; not a medical assessment."""
from .pipeline import assess_image
from .config import QualityConfig
from .eye_detection import EyeDetection, OpenCVEyeDetector
