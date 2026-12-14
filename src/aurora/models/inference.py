"""Checkpoint loading and bounded inference utilities for AURORA."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn

from aurora.models.model import build_model

MAX_IMAGE_BYTES = 10_000_000
MAX_IMAGE_PIXELS = 16_000_000
SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ImageDecodeError(ValueError):
    """Raised when an image fails bounded size, pixel, format, or integrity checks."""


def _has_non_opaque_alpha(image: Image.Image) -> bool:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        min_alpha, _ = alpha.getextrema()
        return min_alpha < 255
    return False


def decode_image_bounded(
    source: Path | str | bytes,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Safely decode and EXIF-orient a still RGB image within strict byte/pixel bounds.

    Delegates to ``aurora.quality.image_validation.decode_image`` when available for
    file paths, and otherwise enforces identical fail-closed bounds locally.
    """
    if isinstance(source, (Path, str)):
        path = Path(source)
        try:
            from aurora.quality.config import QualityConfig
            from aurora.quality.image_validation import decode_image as quality_decode_image
        except ImportError:
            quality_decode_image = None
            QualityConfig = None  # type: ignore[assignment,misc]
        if (
            quality_decode_image is not None
            and QualityConfig is not None
            and max_bytes == MAX_IMAGE_BYTES
            and max_pixels == MAX_IMAGE_PIXELS
        ):
            try:
                qcfg_path = Path("configs/quality_config.yaml")
                qcfg = QualityConfig.load(qcfg_path) if qcfg_path.exists() else QualityConfig()
                return quality_decode_image(path, qcfg)
            except Exception as exc:
                raise ImageDecodeError(str(exc)) from exc

        if not path.exists() or not path.is_file():
            raise ImageDecodeError(f"Image file not found: {path}")
        with path.open("rb") as handle:
            raw_bytes = handle.read(max_bytes + 1)
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source[: max_bytes + 1])
    else:
        raise ImageDecodeError(f"Unsupported image source type: {type(source).__name__}")

    if not raw_bytes:
        raise ImageDecodeError("Image payload is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageDecodeError(f"Image exceeds maximum byte limit ({max_bytes} bytes).")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise ImageDecodeError(f"Unsupported image format: {fmt or 'unknown'}.")
            if getattr(probe, "is_animated", False) or getattr(probe, "n_frames", 1) > 1:
                raise ImageDecodeError("Animated or multi-frame images are not supported.")
            w, h = probe.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                raise ImageDecodeError(f"Image dimensions {w}x{h} exceed pixel limit ({max_pixels}).")
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            ow, oh = oriented.size
            if ow <= 0 or oh <= 0 or (ow * oh) > max_pixels:
                raise ImageDecodeError(
                    f"Oriented image dimensions {ow}x{oh} exceed pixel limit ({max_pixels})."
                )
            if _has_non_opaque_alpha(oriented):
                raise ImageDecodeError("Images with non-opaque transparency are not supported.")
            return oriented.convert("RGB")
    except ImageDecodeError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageDecodeError(f"Invalid or corrupted image: {exc}") from exc


def load_checkpoint_for_inference(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    expected_sha256: str | None = None,
) -> tuple[nn.Module, dict[str, int], dict[str, Any]]:
    """Load a saved AURORA checkpoint, verifying optional SHA-256 on exact bytes."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw_bytes = ckpt_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if not _SHA256_RE.match(normalized_expected):
            raise ValueError(f"Invalid expected_sha256 format: {expected_sha256!r}")
        if actual_sha256 != normalized_expected:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {ckpt_path}: "
                f"expected {normalized_expected}, got {actual_sha256}"
            )

    resolved_device = torch.device(device)
    payload = torch.load(io.BytesIO(raw_bytes), map_location=resolved_device, weights_only=True)

    architecture = str(payload["architecture"])
    num_classes = int(payload["num_classes"])
    dropout = float(payload.get("dropout", 0.2))
    class_to_idx = dict(payload["class_to_idx"])

    if len(class_to_idx) != num_classes:
        raise ValueError(
            f"Checkpoint num_classes={num_classes} does not match class_to_idx size={len(class_to_idx)}."
        )

    model, _ = build_model(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=False,
        dropout=dropout,
        allow_fallback=False,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()

    metadata = {
        "sha256": actual_sha256,
        "epoch": payload.get("epoch"),
        "architecture": architecture,
        "best_metric": payload.get("best_metric"),
        "dataset_version": payload.get("dataset_version"),
        "random_seed": payload.get("random_seed"),
        "experiment_name": payload.get("experiment_name"),
        "model_version": payload.get("model_version"),
        "preprocessing_fingerprint": payload.get("preprocessing_fingerprint"),
        "manifest_fingerprint": payload.get("manifest_fingerprint"),
    }
    return model, class_to_idx, metadata


def predict_batch(
    model: nn.Module,
    images: torch.Tensor,
    idx_to_class: dict[int, str],
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Run inference on a normalized batch tensor ``(B, C, H, W)``."""
    resolved_device = torch.device(device)
    model.eval()
    with torch.inference_mode():
        logits = model(images.to(resolved_device))
        probs = torch.softmax(logits, dim=1).cpu()

    results: list[dict[str, Any]] = []
    for row in probs:
        pred_idx = int(torch.argmax(row).item())
        prob_map = {idx_to_class[i]: round(float(row[i].item()), 4) for i in range(len(row))}
        results.append(
            {
                "predicted_class": idx_to_class[pred_idx],
                "confidence": round(float(row[pred_idx].item()), 4),
                "probabilities": prob_map,
            }
        )
    return results


def predict_pil_image(
    model: nn.Module,
    image: Image.Image,
    transform: Callable[[Image.Image], torch.Tensor],
    idx_to_class: dict[int, str],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run inference on an already-validated, EXIF-oriented RGB PIL image."""
    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    tensor = transform(rgb_image).unsqueeze(0)
    return predict_batch(model, tensor, idx_to_class, device=device)[0]


def predict_image(
    model: nn.Module,
    image_path: Path | str,
    transform: Callable[[Image.Image], torch.Tensor],
    idx_to_class: dict[int, str],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run bounded-decode inference on a single image file path."""
    rgb_image = decode_image_bounded(image_path)
    return predict_pil_image(model, rgb_image, transform, idx_to_class, device=device)
