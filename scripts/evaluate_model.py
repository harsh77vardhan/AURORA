"""Evaluate a saved AURORA checkpoint on validation or test splits.

Usage:
    python scripts/evaluate_model.py
    python scripts/evaluate_model.py --checkpoint models/checkpoints/best_model.pt --split test
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from aurora.data import create_dataloaders
from aurora.models import (
    evaluate_model,
    load_checkpoint_for_inference,
    load_training_config,
    resolve_device,
    save_evaluation_artifacts,
)

DEFAULT_CONFIG_PATH = Path("configs/training_config.yaml")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a saved AURORA checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to training_config.yaml.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Relative checkpoint path (defaults to checkpoints.best_filename).",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default=None,
        help="Dataset split to evaluate (defaults to evaluation.eval_split).",
    )
    parser.add_argument("--checkpoint-sha256", help="Expected SHA-256 of the selected checkpoint.")
    return parser.parse_args()


def main() -> None:
    """Load checkpoint and write evaluation report artifacts."""
    args = parse_args()
    cfg = load_training_config(args.config)
    ckpt_path = args.checkpoint or (cfg.checkpoints.checkpoint_dir / cfg.checkpoints.best_filename)
    split_name = args.split or cfg.evaluation.eval_split

    bundle = create_dataloaders(
        config_path=cfg.experiment.preprocessing_config,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        seed=cfg.training.random_seed,
    )
    device = resolve_device(cfg.training.device)
    model, class_to_idx, metadata = load_checkpoint_for_inference(
        ckpt_path, device=device, expected_sha256=args.checkpoint_sha256,
    )
    logger.info("Checkpoint %s SHA-256 %s", ckpt_path.resolve(), metadata["checkpoint_sha256"])

    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    ordered_classes = [idx_to_class[i] for i in range(len(idx_to_class))]

    metrics = evaluate_model(
        model=model,
        loader=bundle.dataloaders[split_name],
        device=device,
        class_names=ordered_classes,
    )
    save_evaluation_artifacts(
        metrics=metrics,
        reports_dir=cfg.evaluation.reports_dir,
        history=None,
        split_name=split_name,
    )
    logger.info(
        "Evaluated '%s' on %s | accuracy=%.4f | macro_f1=%.4f",
        ckpt_path,
        split_name,
        metrics["accuracy"],
        metrics["macro_f1"],
    )


if __name__ == "__main__":
    main()
