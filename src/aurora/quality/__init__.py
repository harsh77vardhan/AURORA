"""Experimental image eligibility checks; not a medical assessment."""
from .config import QualityConfig
from .eye_detection import EyeDetection, OpenCVEyeDetector
from .pipeline import assess_decoded_image, assess_image, assess_image_bytes
