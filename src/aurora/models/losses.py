"""Loss function builders for AURORA."""

from __future__ import annotations

import torch.nn as nn

from aurora.models.config import LossConfig


def build_loss(loss_cfg: LossConfig) -> nn.Module:
    """Build the configured training loss function."""
    name = loss_cfg.name.lower()
    if name in {"crossentropyloss", "cross_entropy"}:
        return nn.CrossEntropyLoss(label_smoothing=loss_cfg.label_smoothing)
    raise ValueError(f"Unsupported loss function: {loss_cfg.name}")
