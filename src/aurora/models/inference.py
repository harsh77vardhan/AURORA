"""Checkpoint loading and inference utilities for AURORA."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

from aurora.models.model import build_model


def load_checkpoint_for_inference(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    expected_sha256: str | None = None,
) -> tuple[nn.Module, dict[str, int], dict[str, Any]]:
    """Load a saved AURORA checkpoint and return ``(model, class_to_idx, metadata)``."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    encoded = ckpt_path.read_bytes()
    digest = sha256(encoded).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: {ckpt_path}")
    resolved_device = torch.device(device)
    payload = torch.load(BytesIO(encoded), map_location=resolved_device, weights_only=True)

    architecture = str(payload["architecture"])
    num_classes = int(payload["num_classes"])
    dropout = float(payload.get("dropout", 0.2))
    class_to_idx = dict(payload["class_to_idx"])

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
        "checkpoint_sha256": digest,
        "epoch": payload.get("epoch"),
        "architecture": architecture,
        "best_metric": payload.get("best_metric"),
        "dataset_version": payload.get("dataset_version"),
        "random_seed": payload.get("random_seed"),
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


def predict_image(
    model: nn.Module,
    image_path: Path | str,
    transform: Callable[[Image.Image], torch.Tensor],
    idx_to_class: dict[int, str],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run inference on a single image file path."""
    path = Path(image_path)
    with Image.open(path) as img:
        img.load()
        tensor = transform(img).unsqueeze(0)
    return predict_batch(model, tensor, idx_to_class, device=device)[0]
