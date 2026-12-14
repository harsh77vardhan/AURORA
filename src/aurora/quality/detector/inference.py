"""Offline checkpoint I/O and the fail-closed experimental EyeDetector adapter."""

from dataclasses import asdict, fields

import torch

from ..artifacts import (
    artifact_summary,
    load_exact_tensors,
    provenance_for,
    require_approved_pin,
    require_use_approval,
    save_tensor_payload,
    validate_provenance,
    verified_tensor_payload,
)
from ..eye_detection import EyeDetection
from .data import prepare_image
from .model import DetectorConfig, EyeLocalizationModel, route_predictions

CHECKPOINT_VERSION = 2
ARCHITECTURE = "mobilenet_v3_small_eye_localization"


def _preprocessing(config):
    return {
        "image_size": config.image_size, "imagenet_normalization": config.imagenet_normalization,
        "transform": "exif_oriented_rgb_bilinear_letterbox_v1",
    }


def save_checkpoint(path, model, *, data_kind="synthetic", provenance=None):
    """Write model-only state atomically and return the external artifact digest."""
    metadata = provenance_for(ARCHITECTURE, _preprocessing(model.config), data_kind, provenance)
    return save_tensor_payload(path, {
        "version": CHECKPOINT_VERSION,
        "data_kind": data_kind,
        "config": asdict(model.config),
        "provenance": metadata,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    })


def _load_checkpoint(path, expected_sha256, allow_synthetic, approval):
    require_approved_pin(expected_sha256, approval, allow_synthetic)
    checkpoint, digest = verified_tensor_payload(path, expected_sha256)
    fields_now = {field.name for field in fields(DetectorConfig)}
    version = checkpoint.get("version")
    data_kind = checkpoint.get("data_kind")
    config_values = checkpoint.get("config")
    if type(config_values) is not dict:
        raise ValueError("Unexpected detector configuration")
    config_fields = set(config_values)
    if config_fields != fields_now and not (
        version == 1 and config_fields == fields_now - {"imagenet_normalization"}
    ):
        raise ValueError("Unexpected detector configuration fields")
    config = DetectorConfig(**config_values)
    if type(version) is not int:
        raise ValueError("Invalid detector checkpoint version")
    keys = {"version", "config", "data_kind", "state_dict"}
    if version == 1 and data_kind == "synthetic" and set(checkpoint) == keys:
        metadata = provenance_for(ARCHITECTURE, _preprocessing(config), data_kind)
    elif version == CHECKPOINT_VERSION and set(checkpoint) == keys | {"provenance"}:
        metadata = checkpoint["provenance"]
        validate_provenance(metadata, ARCHITECTURE, _preprocessing(config), data_kind)
    else:
        raise ValueError("Unsupported detector checkpoint")
    require_use_approval(data_kind, digest, metadata, approval, allow_synthetic)
    model = load_exact_tensors(EyeLocalizationModel(config), checkpoint["state_dict"])
    return model, data_kind, artifact_summary(digest, metadata, approval, data_kind), metadata


def load_research_model(model_path, *, expected_sha256, approval):
    """Load an independently approved research model for offline evaluation."""
    model, _, artifact, metadata = _load_checkpoint(model_path, expected_sha256, False, approval)
    return model, artifact, metadata


class LearnedEyeDetector:
    """Interchangeable CPU adapter. It never establishes surface visibility."""

    def __init__(self, model_path=None, *, expected_sha256=None, allow_synthetic=False, approval=None):
        self._model = None
        self._data_kind = None
        self.artifact = None
        if model_path is not None:
            try:
                self._model, self._data_kind, self.artifact, _ = _load_checkpoint(
                    model_path, expected_sha256, allow_synthetic, approval,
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
