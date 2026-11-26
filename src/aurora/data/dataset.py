"""PyTorch Dataset implementation for AURORA anterior eye splits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class AnteriorEyeDataset(Dataset[tuple[torch.Tensor, int]]):
    """Directory-backed dataset for cleaned AURORA anterior-segment eye splits.

    Expects ``root_dir/<class_name>/<image_file>`` layout. Enforces deterministic
    alphabetical class-to-index mapping and optional rejection of ``aug_`` files.
    """

    def __init__(
        self,
        root_dir: Path | str,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        class_to_idx: dict[str, int] | None = None,
        forbid_aug_prefix: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.root_dir}")

        self.transform = transform
        class_dirs = sorted(p for p in self.root_dir.iterdir() if p.is_dir())
        if not class_dirs:
            raise ValueError(f"No class subdirectories found in: {self.root_dir}")

        discovered_classes = [p.name for p in class_dirs]
        if class_to_idx is None:
            self.class_to_idx = {name: idx for idx, name in enumerate(discovered_classes)}
        else:
            missing = set(discovered_classes) - set(class_to_idx)
            if missing:
                raise ValueError(f"Unexpected classes in {self.root_dir}: {sorted(missing)}")
            self.class_to_idx = dict(class_to_idx)

        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        self.samples: list[tuple[Path, int]] = []

        for class_dir in class_dirs:
            label_idx = self.class_to_idx[class_dir.name]
            for file_path in sorted(class_dir.iterdir()):
                if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if forbid_aug_prefix and file_path.name.startswith("aug_"):
                    raise ValueError(
                        f"Found forbidden pre-augmented file '{file_path}' in clean split '{self.root_dir}'."
                    )
                self.samples.append((file_path, label_idx))

        if not self.samples:
            raise ValueError(f"No valid images found in split directory: {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label_idx = self.samples[index]
        with Image.open(image_path) as img:
            img.load()
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                raise RuntimeError("AnteriorEyeDataset requires a transform returning a torch.Tensor.")
        return tensor, label_idx

    def get_class_counts(self) -> dict[str, int]:
        """Return per-class image counts for this split."""
        counts = Counter(self.idx_to_class[label_idx] for _, label_idx in self.samples)
        return {cls_name: counts.get(cls_name, 0) for cls_name in sorted(self.class_to_idx)}
