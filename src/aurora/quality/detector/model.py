"""Shared image features with separate presence and one-eye localization heads."""

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


@dataclass(frozen=True)
class DetectorConfig:
    image_size: int = 224
    negative_threshold: float = 0.2
    presence_threshold: float = 0.8
    localization_threshold: float = 0.8
    imagenet_normalization: bool = False

    def __post_init__(self):
        if (
            type(self.image_size) is not int
            or not 64 <= self.image_size <= 320
            or self.image_size % 32
        ):
            raise ValueError("image_size must be a multiple of 32 between 64 and 320")
        thresholds = (
            self.negative_threshold, self.presence_threshold, self.localization_threshold,
        )
        if any(type(value) not in (int, float) or not 0 < value < 1 for value in thresholds):
            raise ValueError("Detector thresholds must be finite numbers between zero and one")
        if type(self.imagenet_normalization) is not bool:
            raise ValueError("imagenet_normalization must be boolean")
        if self.negative_threshold >= self.presence_threshold:
            raise ValueError("The negative threshold must be lower than the presence threshold")


class EyeLocalizationModel(nn.Module):
    """Predict presence, localizability and one normalized letterbox box."""

    def __init__(self, config=None):
        super().__init__()
        self.config = DetectorConfig() if config is None else config
        self.features = mobilenet_v3_small(weights=None).features
        channels = self.features[-1][0].out_channels
        self.presence_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 1))
        self.region_features = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1),
            nn.Hardswish(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.Hardswish(),
        )
        self.localization_head = nn.Linear(64, 1)
        self.box_head = nn.Linear(64, 4)
        with torch.no_grad():
            self.box_head.bias.copy_(torch.tensor([-1.0, -1.0, 1.0, 1.0]))

    def forward(self, images):
        if self.config.imagenet_normalization:
            mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            images = (images - mean) / std
        features = self.features(images)
        region = self.region_features(features)
        raw_edges = self.box_head(region).sigmoid()
        first, second = raw_edges.split(2, dim=1)
        # Order both axes and retain a positive span even for identical raw edges.
        gap = 1e-4
        low = torch.minimum(first, second) * (1 - gap)
        high = torch.maximum(first, second) * (1 - gap) + gap
        return {
            "presence_logits": self.presence_head(features).squeeze(1),
            "localization_logits": self.localization_head(region).squeeze(1),
            "boxes": torch.cat((low, high), dim=1),
        }


def route_predictions(outputs, config, content_bounds=None):
    """Share routing between validation and the offline inference adapter."""
    raw_presence = outputs["presence_logits"]
    raw_localization = outputs["localization_logits"]
    boxes = outputs["boxes"]
    presence = raw_presence.sigmoid()
    localization = raw_localization.sigmoid()
    finite = raw_presence.isfinite() & raw_localization.isfinite() & boxes.isfinite().all(dim=1)
    positive_presence = finite & (presence >= config.presence_threshold)
    localizable = localization >= config.localization_threshold
    negative = finite & (presence <= config.negative_threshold) & ~localizable

    if content_bounds is not None:
        boxes = torch.cat((
            torch.maximum(boxes[:, :2], content_bounds[:, :2]),
            torch.minimum(boxes[:, 2:], content_bounds[:, 2:]),
        ), dim=1)
    valid_geometry = (boxes[:, :2] < boxes[:, 2:]).all(dim=1)
    candidate = positive_presence & localizable & valid_geometry
    return positive_presence, candidate, negative, boxes
