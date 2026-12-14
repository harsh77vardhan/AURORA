"""Offline checkpoint I/O and the fail-closed experimental EyeDetector adapter."""

import re
from dataclasses import asdict, fields
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from ..eye_detection import EyeDetection
from .data import prepare_image
from .model import DetectorConfig, EyeLocalizationModel, route_predictions

CHECKPOINT_VERSION = 1
MAX_CHECKPOINT_BYTES = 32 * 1024 * 1024
_DATA_KINDS = {"synthetic", "reviewed_research"}


def save_checkpoint(path, model, *, data_kind="synthetic"):
    """Atomically write model-only state and return the artifact's SHA-256."""
    if data_kind not in _DATA_KINDS:
        raise ValueError("Unknown detector checkpoint data kind")
    path = Path(path)
    state = {
        "version": CHECKPOINT_VERSION,
        "data_kind": data_kind,
        "config": asdict(model.config),
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        digest = sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def _load_checkpoint(path, expected_sha256, allow_synthetic):
    if (
        not isinstance(expected_sha256, str)
        or not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256)
    ):
        raise ValueError("A pinned SHA-256 is required")
    with Path(path).open("rb") as model_file:
        payload = model_file.read(MAX_CHECKPOINT_BYTES + 1)
    if len(payload) > MAX_CHECKPOINT_BYTES or sha256(payload).hexdigest() != expected_sha256.lower():
        raise ValueError("Detector checkpoint size or checksum failed verification")

    checkpoint = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    metadata_fields = {"version", "config", "data_kind", "state_dict"}
    if type(checkpoint) is not dict or set(checkpoint) != metadata_fields:
        raise ValueError("Unexpected detector checkpoint fields")
    if type(checkpoint["version"]) is not int or checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unknown detector checkpoint version")
    data_kind = checkpoint["data_kind"]
    if data_kind not in _DATA_KINDS or (data_kind == "synthetic" and not allow_synthetic):
        raise ValueError("Detector checkpoint data kind is unavailable for this experiment")

    config_values = checkpoint["config"]
    fields_now = {field.name for field in fields(DetectorConfig)}
    fields_v1 = fields_now - {"imagenet_normalization"}
    if type(config_values) is not dict or set(config_values) not in (fields_now, fields_v1):
        raise ValueError("Unexpected detector configuration fields")
    model = EyeLocalizationModel(DetectorConfig(**config_values))
    state = checkpoint["state_dict"]
    expected = model.state_dict()
    if type(state) is not dict or set(state) != set(expected):
        raise ValueError("Unexpected detector tensor keys")
    for name, reference in expected.items():
        value = state[name]
        if (
            type(value) is not torch.Tensor
            or value.shape != reference.shape
            or value.dtype != reference.dtype
            or value.layout != torch.strided
            or not value.isfinite().all()
        ):
            raise ValueError(f"Invalid detector tensor {name}")
    model.load_state_dict(state, strict=True)
    return model.eval(), data_kind


class LearnedEyeDetector:
    """Interchangeable CPU adapter. It never establishes surface visibility."""

    def __init__(self, model_path=None, *, expected_sha256=None, allow_synthetic=False):
        self._model = None
        self._data_kind = None
        if model_path is not None:
            try:
                self._model, self._data_kind = _load_checkpoint(
                    model_path, expected_sha256, allow_synthetic,
                )
            except Exception:  # noqa: BLE001 - Optional native backends fail closed.
                return

    @property
    def available(self):
        return self._model is not None

    @torch.inference_mode()
    def __call__(self, image):
        if self._model is None:
            return EyeDetection("unavailable")
        try:
            config = self._model.config
            # The quality pipeline passes an already EXIF-normalized RGB image.
            tensor, geometry = prepare_image(image, config.image_size)
            outputs = self._model(tensor.unsqueeze(0))
            content_bounds = tensor.new_tensor([geometry.content_bounds])
            _, candidate, negative, boxes = route_predictions(outputs, config, content_bounds)
            if candidate[0]:
                box = geometry.to_original_box(boxes[0].tolist())
                if box is not None:
                    return EyeDetection("eye_detected", box)
            if negative[0] and self._data_kind == "reviewed_research":
                return EyeDetection("not_eye")
        except Exception:  # noqa: BLE001 - Treat inference backend failures as abstentions.
            return EyeDetection("uncertain")
        return EyeDetection("uncertain")
