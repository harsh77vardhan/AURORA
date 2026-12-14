"""Run single-image anterior eye risk screening inference from the command line.

Reuses AURORA's existing configuration, preprocessing evaluation transforms,
and checkpoint inference pipeline without modifying core library modules.

Usage:
    python scripts/predict.py path/to/eye_image.jpg
    python scripts/predict.py path/to/eye_image.jpg --checkpoint models/checkpoints/best_model.pt
    python scripts/predict.py path/to/eye_image.jpg --config configs/training_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import UnidentifiedImageError

from aurora.data import build_eval_transforms, load_preprocessing_config
from aurora.models import (
    TrainingConfig,
    load_checkpoint_for_inference,
    load_training_config,
    predict_image,
    resolve_device,
)

DEFAULT_TRAINING_CONFIG = Path("configs/training_config.yaml")
DEFAULT_CHECKPOINT_PATH = Path("models/checkpoints/best_model.pt")
PREFERRED_CLASS_ORDER = ("Normal", "Cataract", "Conjunctivitis", "Eyelid", "Uveitis")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Predict anterior eye condition probabilities for a single eye image."
    )
    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the input eye image file (e.g., jpg, jpeg, png).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TRAINING_CONFIG,
        help="Path to training_config.yaml (default: configs/training_config.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint override (defaults to checkpoints.checkpoint_dir / best_filename).",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected 64-char hex SHA-256 checksum for checkpoint verification.",
    )
    return parser.parse_args()


def format_prediction_output(result: dict[str, object]) -> str:
    """Format prediction summary and class probabilities cleanly."""
    predicted_class = str(result["predicted_class"])
    confidence_pct = float(result["confidence"]) * 100.0
    probabilities = dict(result["probabilities"])  # type: ignore[arg-type]

    ordered_classes = [cls for cls in PREFERRED_CLASS_ORDER if cls in probabilities]
    ordered_classes.extend(cls for cls in sorted(probabilities) if cls not in ordered_classes)

    lines = [
        "----------------------------------",
        f"Prediction : {predicted_class}",
        f"Confidence : {confidence_pct:.2f}%",
        "",
        "Class Probabilities:",
    ]
    for cls_name in ordered_classes:
        prob_pct = float(probabilities[cls_name]) * 100.0
        lines.append(f"{cls_name:<16} : {prob_pct:.2f}%")
    lines.append("----------------------------------")
    return "\n".join(lines)


def resolve_checkpoint_path(explicit_checkpoint: Path | None, train_cfg: TrainingConfig) -> Path:
    """Resolve checkpoint path strictly without silent fallback across experiments."""
    if explicit_checkpoint is not None:
        if not explicit_checkpoint.exists():
            raise FileNotFoundError(f"Explicit checkpoint not found: '{explicit_checkpoint}'")
        return explicit_checkpoint

    checkpoint_path = train_cfg.checkpoints.checkpoint_dir / train_cfg.checkpoints.best_filename
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Configured model checkpoint not found: '{checkpoint_path}'. "
            "Train a model first or pass --checkpoint."
        )
    return checkpoint_path


def main() -> int:
    """Validate inputs, run inference, and print formatted output."""
    args = parse_args()

    image_path: Path = args.image_path
    if not image_path.exists():
        print(f"Error: Image file not found: '{image_path}'", file=sys.stderr)
        return 1
    if not image_path.is_file():
        print(f"Error: Path is not a file: '{image_path}'", file=sys.stderr)
        return 1

    try:
        train_cfg = load_training_config(args.config)
        prep_cfg = load_preprocessing_config(train_cfg.experiment.preprocessing_config)
        checkpoint_path = resolve_checkpoint_path(args.checkpoint, train_cfg)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    device = resolve_device(train_cfg.training.device)
    eval_transform = build_eval_transforms(prep_cfg)

    try:
        model, class_to_idx, ckpt_meta = load_checkpoint_for_inference(
            checkpoint_path,
            device=device,
            expected_sha256=args.expected_sha256,
        )
        print(
            f"Loaded checkpoint: {checkpoint_path} (sha256={ckpt_meta['sha256']})",
            file=sys.stderr,
        )
        idx_to_class = {idx: name for name, idx in class_to_idx.items()}
        result = predict_image(
            model=model,
            image_path=image_path,
            transform=eval_transform,
            idx_to_class=idx_to_class,
            device=device,
        )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        print(f"Error: Unable to process '{image_path}': {exc}", file=sys.stderr)
        return 1

    print(format_prediction_output(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
