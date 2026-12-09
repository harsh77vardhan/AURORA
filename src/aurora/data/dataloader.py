"""DataLoader construction utilities for AURORA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aurora.data.config import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    PreprocessingConfig,
    load_preprocessing_config,
)
from aurora.data.dataset import AnteriorEyeDataset
from aurora.data.transforms import build_transforms


@dataclass(frozen=True)
class DataPipelineBundle:
    """Container holding split datasets, dataloaders, and class mapping."""

    config: PreprocessingConfig
    class_to_idx: dict[str, int]
    datasets: dict[str, AnteriorEyeDataset]
    dataloaders: dict[str, DataLoader[tuple[torch.Tensor, int]]]


def create_dataloaders(
    config_path: Path | str = DEFAULT_PREPROCESSING_CONFIG_PATH,
    batch_size: int | None = None,
    num_workers: int | None = None,
    seed: int | None = None,
) -> DataPipelineBundle:
    """Create reproducible CPU-ready DataLoaders for train, val, and test splits."""
    cfg = load_preprocessing_config(config_path)
    effective_batch_size = batch_size if batch_size is not None else cfg.dataloader.batch_size
    effective_num_workers = num_workers if num_workers is not None else cfg.dataloader.num_workers
    effective_seed = seed if seed is not None else cfg.dataloader.seed

    transforms_by_split = build_transforms(cfg)

    train_dataset = AnteriorEyeDataset(
        root_dir=cfg.train_dir,
        transform=transforms_by_split["train"],
        forbid_aug_prefix=True,
    )
    class_to_idx = train_dataset.class_to_idx

    val_dataset = AnteriorEyeDataset(
        root_dir=cfg.val_dir,
        transform=transforms_by_split["val"],
        class_to_idx=class_to_idx,
        forbid_aug_prefix=True,
    )
    test_dataset = AnteriorEyeDataset(
        root_dir=cfg.test_dir,
        transform=transforms_by_split["test"],
        class_to_idx=class_to_idx,
        forbid_aug_prefix=True,
    )

    datasets = {"train": train_dataset, "val": val_dataset, "test": test_dataset}

    generator = torch.Generator()
    generator.manual_seed(effective_seed)

    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=effective_batch_size,
            shuffle=True,
            num_workers=effective_num_workers,
            pin_memory=cfg.dataloader.pin_memory,
            drop_last=cfg.dataloader.drop_last_train,
            generator=generator,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=effective_num_workers,
            pin_memory=cfg.dataloader.pin_memory,
            drop_last=False,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=effective_num_workers,
            pin_memory=cfg.dataloader.pin_memory,
            drop_last=False,
        ),
    }

    return DataPipelineBundle(
        config=cfg,
        class_to_idx=class_to_idx,
        datasets=datasets,
        dataloaders=dataloaders,
    )
