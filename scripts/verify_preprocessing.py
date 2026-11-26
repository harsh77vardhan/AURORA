"""Verify AURORA preprocessing pipeline, batch generation, and split isolation.

Runs strictly on CPU without model training. Iterates through every batch in
``train``, ``val``, and ``test`` DataLoaders built from
``configs/preprocessing_config.yaml`` and validates tensor shapes, finiteness,
class mapping consistency, readability of all images, and zero split leakage.

Usage:
    python scripts/verify_preprocessing.py
    python scripts/verify_preprocessing.py --config configs/preprocessing_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import torch

from aurora.data import create_dataloaders

DEFAULT_CONFIG_PATH = Path("configs/preprocessing_config.yaml")
DEFAULT_REPORT_PATH = Path("reports/preprocessing_verification.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pipeline(config_path: Path, report_path: Path) -> dict[str, Any]:
    """Run full-dataset CPU batch loading and split-isolation verification."""
    bundle = create_dataloaders(config_path=config_path)
    cfg = bundle.config
    expected_c = cfg.image.channels
    expected_h = cfg.image.height
    expected_w = cfg.image.width
    num_classes = len(bundle.class_to_idx)

    split_results: dict[str, Any] = {}
    split_hashes: dict[str, set[str]] = {}

    for split_name in ("train", "val", "test"):
        dataset = bundle.datasets[split_name]
        loader = bundle.dataloaders[split_name]

        hashes = {_sha256(sample_path) for sample_path, _ in dataset.samples}
        split_hashes[split_name] = hashes

        total_seen = 0
        num_batches = 0
        first_batch_shape: list[int] | None = None
        tensor_min = float("inf")
        tensor_max = float("-inf")

        for images, labels in loader:
            num_batches += 1
            if first_batch_shape is None:
                first_batch_shape = list(images.shape)

            if images.ndim != 4 or images.shape[1:] != (expected_c, expected_h, expected_w):
                raise AssertionError(
                    f"Unexpected batch shape in {split_name}: {tuple(images.shape)}"
                )
            if images.dtype != torch.float32:
                raise AssertionError(f"Expected float32 tensors, got {images.dtype}")
            if not torch.isfinite(images).all():
                raise AssertionError(f"Non-finite values found in {split_name} batch")
            if labels.min().item() < 0 or labels.max().item() >= num_classes:
                raise AssertionError(f"Out-of-range labels in {split_name}")

            tensor_min = min(tensor_min, float(images.min().item()))
            tensor_max = max(tensor_max, float(images.max().item()))
            total_seen += int(images.shape[0])

        if total_seen != len(dataset):
            raise AssertionError(
                f"Batch sample mismatch in {split_name}: iterated {total_seen} vs dataset {len(dataset)}"
            )

        split_results[split_name] = {
            "num_images": len(dataset),
            "num_batches": num_batches,
            "first_batch_shape": first_batch_shape,
            "class_counts": dataset.get_class_counts(),
            "tensor_value_range": [round(tensor_min, 4), round(tensor_max, 4)],
        }
        logger.info(
            "Verified %s: %d images across %d batches (first batch shape=%s)",
            split_name,
            len(dataset),
            num_batches,
            first_batch_shape,
        )

    overlaps = {
        "train_val": len(split_hashes["train"] & split_hashes["val"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "val_test": len(split_hashes["val"] & split_hashes["test"]),
    }
    if any(v > 0 for v in overlaps.values()):
        raise AssertionError(f"Cross-split SHA-256 overlap detected: {overlaps}")

    # Verify deterministic eval transforms produce identical tensors across two runs
    val_ds = bundle.datasets["val"]
    x1, y1 = val_ds[0]
    x2, y2 = val_ds[0]
    if not torch.equal(x1, x2) or y1 != y2:
        raise AssertionError("Validation transform is non-deterministic!")

    summary = {
        "device_verified": "cpu",
        "config_path": str(config_path),
        "image_shape": [expected_c, expected_h, expected_w],
        "resize_mode": cfg.image.resize_mode,
        "batch_size": cfg.dataloader.batch_size,
        "class_to_idx": bundle.class_to_idx,
        "splits": split_results,
        "cross_split_sha256_overlaps": overlaps,
        "eval_determinism_passed": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Verify AURORA preprocessing pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to preprocessing_config.yaml.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Relative path to write verification summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for preprocessing verification."""
    args = parse_args()
    verify_pipeline(args.config, args.report)
    logger.info("All preprocessing verification checks passed.")


if __name__ == "__main__":
    main()
