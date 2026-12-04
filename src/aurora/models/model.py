"""Baseline transfer-learning model builders for AURORA."""

from __future__ import annotations

import logging
import time
from typing import Callable

import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)

PRIORITY_ARCHITECTURES = ("mobilenet_v3_large", "efficientnet_b0", "resnet18")


def _load_with_retry(builder: Callable[..., nn.Module], weights: object | None, max_attempts: int = 3) -> nn.Module:
    """Load torchvision model weights with short retries for transient network resets."""
    if weights is None:
        return builder(weights=None)
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return builder(weights=weights)
        except Exception as exc:
            last_exc = exc
            logger.warning("Weight download attempt %d/%d failed: %s", attempt, max_attempts, exc)
            if attempt < max_attempts:
                time.sleep(1.5)
    raise RuntimeError(f"Failed to load pretrained weights after {max_attempts} attempts") from last_exc


def _build_single_architecture(
    architecture: str,
    num_classes: int,
    pretrained: bool,
    freeze_backbone: bool,
    dropout: float,
) -> nn.Module:
    arch = architecture.lower()
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = _load_with_retry(models.mobilenet_v3_large, weights)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = _load_with_retry(models.efficientnet_b0, weights)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[0] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = _load_with_retry(models.resnet18, weights)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{architecture}'. Expected one of {PRIORITY_ARCHITECTURES}."
    )


def build_model(
    architecture: str = "mobilenet_v3_large",
    num_classes: int = 5,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout: float = 0.2,
    allow_fallback: bool = True,
) -> tuple[nn.Module, str]:
    """Build a transfer-learning classifier following AURORA's architecture priority.

    Priority: ``mobilenet_v3_large`` -> ``efficientnet_b0`` -> ``resnet18``.
    Returns ``(model, resolved_architecture_name)``.
    """
    candidates = [architecture]
    if allow_fallback:
        candidates.extend(a for a in PRIORITY_ARCHITECTURES if a != architecture)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            model = _build_single_architecture(
                architecture=candidate,
                num_classes=num_classes,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone,
                dropout=dropout,
            )
            if candidate != architecture:
                logger.warning("Fell back from '%s' to '%s'.", architecture, candidate)
            return model, candidate
        except Exception as exc:
            last_error = exc
            logger.warning("Could not build architecture '%s': %s", candidate, exc)

    raise RuntimeError(f"Failed to construct any baseline model architecture: {last_error}")


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all parameters for optional future fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_parameters, trainable_parameters)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
