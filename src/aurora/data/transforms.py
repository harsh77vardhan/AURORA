"""Image preprocessing and augmentation transform builders for AURORA."""

from __future__ import annotations

from PIL import Image, ImageOps
from torchvision import transforms

from aurora.data.config import PreprocessingConfig


class EnsureRGB:
    """Apply EXIF orientation normalization and ensure a 3-channel RGB PIL image."""

    def __call__(self, image: Image.Image) -> Image.Image:
        oriented = ImageOps.exif_transpose(image)
        if oriented.mode == "RGBA":
            background = Image.new("RGB", oriented.size, (255, 255, 255))
            background.paste(oriented, mask=oriented.split()[3])
            return background
        if oriented.mode != "RGB":
            return oriented.convert("RGB")
        return oriented


class LetterboxResize:
    """Resize an image while preserving aspect ratio and padding to target (W, H)."""

    def __init__(
        self,
        target_height: int,
        target_width: int,
        fill_rgb: tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        self.target_height = target_height
        self.target_width = target_width
        self.fill_rgb = fill_rgb

    def __call__(self, image: Image.Image) -> Image.Image:
        src_w, src_h = image.size
        if src_w == 0 or src_h == 0:
            raise ValueError(f"Invalid image dimensions: {image.size}")
        scale = min(self.target_width / src_w, self.target_height / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.target_width, self.target_height), self.fill_rgb)
        offset_x = (self.target_width - new_w) // 2
        offset_y = (self.target_height - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas


def _build_resize_transform(cfg: PreprocessingConfig) -> object:
    if cfg.image.resize_mode == "letterbox":
        return LetterboxResize(
            target_height=cfg.image.height,
            target_width=cfg.image.width,
            fill_rgb=cfg.image.pad_fill_rgb,
        )
    return transforms.Resize(
        (cfg.image.height, cfg.image.width),
        interpolation=transforms.InterpolationMode.BILINEAR,
    )


def build_train_transforms(cfg: PreprocessingConfig) -> transforms.Compose:
    """Build training image pipeline: RGB -> Resize -> Augmentations -> Tensor -> Normalize."""
    steps: list[object] = [
        EnsureRGB(),
        _build_resize_transform(cfg),
    ]

    if cfg.augmentation.enabled_for_train:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(p=cfg.augmentation.horizontal_flip_prob),
                transforms.RandomAffine(
                    degrees=cfg.augmentation.rotation_degrees,
                    translate=cfg.augmentation.translate,
                    scale=cfg.augmentation.scale,
                    fill=list(cfg.image.pad_fill_rgb),
                ),
                transforms.ColorJitter(
                    brightness=cfg.augmentation.brightness_jitter,
                    contrast=cfg.augmentation.contrast_jitter,
                    saturation=cfg.augmentation.saturation_jitter,
                    hue=cfg.augmentation.hue_jitter,
                ),
            ]
        )

    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.normalization.mean, std=cfg.normalization.std),
        ]
    )
    return transforms.Compose(steps)


def build_eval_transforms(cfg: PreprocessingConfig) -> transforms.Compose:
    """Build deterministic validation/test pipeline: RGB -> Resize -> Tensor -> Normalize."""
    return transforms.Compose(
        [
            EnsureRGB(),
            _build_resize_transform(cfg),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.normalization.mean, std=cfg.normalization.std),
        ]
    )


def build_transforms(cfg: PreprocessingConfig) -> dict[str, transforms.Compose]:
    """Return transform pipelines keyed by split name (``train``, ``val``, ``test``)."""
    eval_tf = build_eval_transforms(cfg)
    return {
        "train": build_train_transforms(cfg),
        "val": eval_tf,
        "test": eval_tf,
    }
