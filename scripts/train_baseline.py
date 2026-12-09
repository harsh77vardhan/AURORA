"""Train and evaluate the AURORA baseline model from configuration.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --config configs/training_config.yaml
    python scripts/train_baseline.py --max-batches 2  # fast micro smoke run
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
    train_baseline,
)

DEFAULT_CONFIG_PATH = Path("configs/training_config.yaml")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train AURORA baseline classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to training_config.yaml.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional batch cap per epoch for quick smoke testing.",
    )
    return parser.parse_args()


def main() -> None:
    """Run baseline training, checkpoint saving, and evaluation."""
    args = parse_args()
    cfg = load_training_config(args.config)

    bundle = create_dataloaders(
        config_path=cfg.experiment.preprocessing_config,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        seed=cfg.training.random_seed,
    )

    train_summary = train_baseline(
        cfg=cfg,
        train_loader=bundle.dataloaders["train"],
        val_loader=bundle.dataloaders["val"],
        class_to_idx=bundle.class_to_idx,
        config_source_path=args.config,
        max_batches=args.max_batches,
    )

    device = resolve_device(cfg.training.device)
    best_model, loaded_class_to_idx, _ = load_checkpoint_for_inference(
        train_summary["best_checkpoint"], device=device
    )
    idx_to_class = {idx: name for name, idx in loaded_class_to_idx.items()}
    ordered_classes = [idx_to_class[i] for i in range(len(idx_to_class))]

    eval_split = cfg.evaluation.eval_split
    eval_metrics = evaluate_model(
        model=best_model,
        loader=bundle.dataloaders[eval_split],
        device=device,
        class_names=ordered_classes,
        max_batches=args.max_batches,
    )
    save_evaluation_artifacts(
        metrics=eval_metrics,
        reports_dir=cfg.evaluation.reports_dir,
        history=train_summary["history"],
        split_name=eval_split,
    )

    logger.info(
        "Evaluation (%s) complete | accuracy=%.4f | macro_f1=%.4f | roc_auc=%s",
        eval_split,
        eval_metrics["accuracy"],
        eval_metrics["macro_f1"],
        eval_metrics["roc_auc_macro_ovr"],
    )


if __name__ == "__main__":
    main()
