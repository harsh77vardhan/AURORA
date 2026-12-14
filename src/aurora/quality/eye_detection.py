from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

import numpy as np
from PIL import Image

EyeBox = tuple[int, int, int, int]
EyeStatus = Literal["unavailable", "uncertain", "not_eye", "eye_detected"]
HAAR_MODEL_SHA256 = "71cc64fc305a355dc60067880f6fbbd43dd155bd63ee3844661a1bda34b2fd8c"
HAAR_MODEL_BYTES = 341_406


@dataclass(frozen=True)
class EyeDetection:
    status: EyeStatus
    # Pixel bounds in the original-resolution, EXIF-oriented image.
    bbox: EyeBox | None = None
    visibility_established: bool = False


class EyeDetector(Protocol):
    def __call__(self, image: Image.Image) -> EyeDetection: ...


def unavailable_detector(image: Image.Image) -> EyeDetection:
    return EyeDetection("unavailable")


def valid_eye_box(box, size):
    return (
        isinstance(box, tuple)
        and len(box) == 4
        and all(type(coordinate) is int for coordinate in box)
        and 0 <= box[0] < box[2] <= size[0]
        and 0 <= box[1] < box[3] <= size[1]
    )


class OpenCVEyeDetector:
    """Opt-in Haar localization experiment with no visibility or eligibility authority."""

    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path is not None else None
        self._classifier = None
        self.artifact = None
        self._inference_lock = Lock()
        if self.model_path is None:
            return
        try:
            with self.model_path.open("rb") as model_file:
                model = model_file.read(HAAR_MODEL_BYTES + 1)
            if len(model) != HAAR_MODEL_BYTES or sha256(model).hexdigest() != HAAR_MODEL_SHA256:
                return

            import cv2

            # Parse the same bytes whose digest was checked.
            storage = cv2.FileStorage(
                model.decode("ascii"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
            )
            try:
                classifier = cv2.CascadeClassifier()
                if classifier.read(storage.getFirstTopLevelNode()) and not classifier.empty():
                    self._classifier = classifier
                    self.artifact = {
                        "sha256": HAAR_MODEL_SHA256,
                        "architecture": "opencv_eye_haar",
                        "model_version": "opencv-4.12.0-xml",
                        "experiment_id": "phase-6.1-haar-baseline",
                        "data_kind": "external_experimental",
                        "verification": "integrity_verified",
                        "approval_reference": None,
                    }
            finally:
                storage.release()
        except Exception:  # noqa: BLE001 - Optional native backends fail closed.
            self._classifier = None
            self.artifact = None

    @property
    def available(self):
        return self._classifier is not None

    def __call__(self, image: Image.Image) -> EyeDetection:
        if not self.available:
            return EyeDetection("unavailable")

        try:
            thumbnail = image.convert("L")
            thumbnail.thumbnail((512, 512), Image.Resampling.LANCZOS)
            gray = np.asarray(thumbnail)
            with self._inference_lock:
                boxes = self._classifier.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
                )
            if len(boxes) != 1:
                return EyeDetection("uncertain")
            x, y, width, height = (int(value) for value in boxes[0])
            if not valid_eye_box((x, y, x + width, y + height), thumbnail.size):
                return EyeDetection("uncertain")
        except Exception:  # noqa: BLE001 - Native detector failures become abstentions.
            return EyeDetection("uncertain")

        # Use each axis's actual thumbnail scale. Round outward for half-open bounds.
        left = x * image.width // thumbnail.width
        top = y * image.height // thumbnail.height
        right = ((x + width) * image.width + thumbnail.width - 1) // thumbnail.width
        bottom = ((y + height) * image.height + thumbnail.height - 1) // thumbnail.height
        return EyeDetection("eye_detected", (left, top, right, bottom))
