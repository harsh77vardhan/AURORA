from dataclasses import dataclass
from typing import Literal, Protocol
from PIL import Image

@dataclass(frozen=True)
class EyeDetection:
    status: Literal["unavailable", "uncertain", "not_eye", "eye_detected"]
    bbox: tuple[int, int, int, int] | None = None
    # True only when the detector explicitly establishes adequate visibility.
    visibility_established: bool = False

class EyeDetector(Protocol):
    def __call__(self, image: Image.Image) -> EyeDetection: ...

def unavailable_detector(image: Image.Image) -> EyeDetection:
    return EyeDetection("unavailable")
