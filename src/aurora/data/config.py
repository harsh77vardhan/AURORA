"""Configuration dataclasses and YAML loader for AURORA preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PREPROCESSING_CONFIG_PATH = Path("configs/preprocessing_config.yaml")


@dataclass(frozen=True)
class ImageConfig:
    """Target image geometry and color normalization settings."""

    height: int = 224
    width: int = 224
    channels: int = 3
    color_mode: str = "RGB"
    resize_mode: str = "letterbox"
    pad_fill_rgb: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class NormalizationConfig:
    """Channel-wise mean and standard deviation for tensor normalization."""

    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AugmentationConfig:
    """Training-only stochastic augmentation parameters."""

    enabled_for_train: bool = True
    horizontal_flip_prob: float = 0.5
    rotation_degrees: float = 15.0
    translate: tuple[float, float] = (0.05, 0.05)
    scale: tuple[float, float] = (0.95, 1.05)
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15
    saturation_jitter: float = 0.10
    hue_jitter: float = 0.0


@dataclass(frozen=True)
class DataLoaderConfig:
    """Batching and reproducibility settings for PyTorch DataLoaders."""

    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    drop_last_train: bool = False
    seed: int = 42


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level configuration container for the AURORA data pipeline."""

    train_dir: Path = Path("data/train")
    val_dir: Path = Path("data/val")
    test_dir: Path = Path("data/test")
    metadata_dir: Path = Path("data/processed/metadata")
    image: ImageConfig = field(default_factory=ImageConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Preprocessing config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_preprocessing_config(
    config_path: Path | str = DEFAULT_PREPROCESSING_CONFIG_PATH,
) -> PreprocessingConfig:
    """Load and validate ``PreprocessingConfig`` from a relative YAML file path."""
    raw = _load_yaml(Path(config_path))
    paths = raw.get("paths", {})
    img = raw.get("image", {})
    norm = raw.get("normalization", {})
    aug = raw.get("augmentation", {})
    dl = raw.get("dataloader", {})

    pad_fill = tuple(int(v) for v in img.get("pad_fill_rgb", [0, 0, 0]))
    if len(pad_fill) != 3:
        raise ValueError(f"image.pad_fill_rgb must have 3 values, got {pad_fill}")

    mean = tuple(float(v) for v in norm.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(float(v) for v in norm.get("std", [0.229, 0.224, 0.225]))
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("normalization.mean and normalization.std must each have 3 values")

    resize_mode = str(img.get("resize_mode", "letterbox")).lower()
    if resize_mode not in {"letterbox", "direct"}:
        raise ValueError(f"Unsupported image.resize_mode: {resize_mode}")

    return PreprocessingConfig(
        train_dir=Path(paths.get("train_dir", "data/train")),
        val_dir=Path(paths.get("val_dir", "data/val")),
        test_dir=Path(paths.get("test_dir", "data/test")),
        metadata_dir=Path(paths.get("metadata_dir", "data/processed/metadata")),
        image=ImageConfig(
            height=int(img.get("height", 224)),
            width=int(img.get("width", 224)),
            channels=int(img.get("channels", 3)),
            color_mode=str(img.get("color_mode", "RGB")),
            resize_mode=resize_mode,
            pad_fill_rgb=(pad_fill[0], pad_fill[1], pad_fill[2]),
        ),
        normalization=NormalizationConfig(
            mean=(mean[0], mean[1], mean[2]),
            std=(std[0], std[1], std[2]),
        ),
        augmentation=AugmentationConfig(
            enabled_for_train=bool(aug.get("enabled_for_train", True)),
            horizontal_flip_prob=float(aug.get("horizontal_flip_prob", 0.5)),
            rotation_degrees=float(aug.get("rotation_degrees", 15.0)),
            translate=tuple(float(v) for v in aug.get("translate", [0.05, 0.05])),  # type: ignore[arg-type]
            scale=tuple(float(v) for v in aug.get("scale", [0.95, 1.05])),  # type: ignore[arg-type]
            brightness_jitter=float(aug.get("brightness_jitter", 0.15)),
            contrast_jitter=float(aug.get("contrast_jitter", 0.15)),
            saturation_jitter=float(aug.get("saturation_jitter", 0.10)),
            hue_jitter=float(aug.get("hue_jitter", 0.0)),
        ),
        dataloader=DataLoaderConfig(
            batch_size=int(dl.get("batch_size", 32)),
            num_workers=int(dl.get("num_workers", 0)),
            pin_memory=bool(dl.get("pin_memory", False)),
            drop_last_train=bool(dl.get("drop_last_train", False)),
            seed=int(dl.get("seed", 42)),
        ),
    )
