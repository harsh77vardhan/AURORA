"""GPU-ready two-stage training, evaluation, and artifact export pipeline for AURORA.

Supports candidate manifest CSVs or default split directories, Stage 1 frozen-backbone
training, Stage 2 progressive backbone fine-tuning (``unfreeze_backbone``), class
imbalance weighting (``sqrt_inverse`` or ``balanced``), ``weights_only=True`` safe
checkpointing/resuming, binary Abnormal-vs-Normal sensitivity/specificity, and
SHA-256 export manifests.

Research prototype only — NOT clinically validated, NOT a diagnostic medical device.

Usage:
    python scripts/run_gpu_training_pipeline.py --smoke-test --output-dir /tmp/aurora_gpu_smoke
    python scripts/run_gpu_training_pipeline.py --config configs/training_gpu_template.yaml
    python scripts/run_gpu_training_pipeline.py --config configs/training_gpu_template.yaml \\
        --manifest reports/public_data/v1/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from aurora.data import create_dataloaders
from aurora.data.config import PreprocessingConfig, load_preprocessing_config
from aurora.data.transforms import build_transforms
from aurora.models.config import EarlyStoppingConfig, SchedulerConfig
from aurora.models.evaluator import save_evaluation_artifacts
from aurora.models.inference import load_checkpoint_for_inference
from aurora.models.metrics import compute_classification_metrics
from aurora.models.model import build_model, count_parameters, unfreeze_backbone
from aurora.models.trainer import (
    EarlyStopping,
    build_optimizer,
    build_scheduler,
    resolve_device,
    set_deterministic_seed,
)

DEFAULT_CONFIG_PATH = Path("configs/training_gpu_template.yaml")
DEFAULT_CLASS_NAMES = ("Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class ManifestImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset backed by pre-verified ``(image_path, label_idx)`` pairs from a manifest."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        class_to_idx: dict[str, int],
        transform: Any,
    ) -> None:
        if not samples:
            raise ValueError("ManifestImageDataset received zero samples.")
        self.samples = list(samples)
        self.class_to_idx = dict(class_to_idx)
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label_idx = self.samples[index]
        with Image.open(image_path) as img:
            img.load()
            tensor = self.transform(img)
        return tensor, label_idx

    def get_class_counts(self) -> dict[str, int]:
        """Return per-class image counts for this split."""
        counts = Counter(self.idx_to_class[label_idx] for _, label_idx in self.samples)
        return {cls_name: counts.get(cls_name, 0) for cls_name in sorted(self.class_to_idx)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run AURORA GPU-ready two-stage training and evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to GPU training YAML configuration.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional candidate manifest CSV overriding config data.candidate_manifest.",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=None,
        help="Optional root directory for relative paths in candidate manifest.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training safely (weights_only=True).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 2-batch synthetic CPU/GPU verification without real datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional root directory for checkpoints, experiments, reports, and exports.",
    )
    return parser.parse_args(argv)


def load_gpu_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration for the GPU training pipeline."""
    if not config_path.exists():
        raise FileNotFoundError(f"GPU training config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid YAML config structure in {config_path}")
    return raw


def report_compute_environment(device: torch.device) -> dict[str, Any]:
    """Log and return CUDA/GPU availability and compute device details."""
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "resolved_device": str(device),
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "device_name": None,
        "vram_gb": None,
    }
    if cuda_available and device.type == "cuda":
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        logger.info(
            "Compute device: CUDA (%s, %.2f GB VRAM, %d GPU(s), torch=%s)",
            info["device_name"],
            info["vram_gb"],
            info["device_count"],
            info["torch_version"],
        )
    else:
        logger.info(
            "Compute device: CPU (cuda_available=%s, torch=%s)",
            cuda_available,
            info["torch_version"],
        )
    return info


def compute_class_weights(
    class_counts: dict[str, int],
    class_to_idx: dict[str, int],
    strategy: str,
) -> torch.Tensor | None:
    """Compute class-imbalance loss weights ordered by class index.

    Supported strategies:
      - ``none``: returns ``None`` (unweighted)
      - ``balanced``: ``total / (num_classes * n_c)``
      - ``sqrt_inverse``: ``1 / sqrt(n_c)`` normalized to unit mean
    """
    mode = strategy.strip().lower()
    if mode in {"none", "off", "unweighted"}:
        return None

    num_classes = len(class_to_idx)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    counts = np.array(
        [max(1, int(class_counts.get(idx_to_class[i], 0))) for i in range(num_classes)],
        dtype=np.float64,
    )
    total = float(counts.sum())

    if mode == "balanced":
        raw_weights = total / (num_classes * counts)
    elif mode in {"sqrt_inverse", "inv_sqrt"}:
        raw_weights = 1.0 / np.sqrt(counts)
        raw_weights = raw_weights / raw_weights.mean()
    else:
        raise ValueError(
            f"Unsupported class_weighting '{strategy}'. Expected 'sqrt_inverse', 'balanced', or 'none'."
        )

    return torch.tensor(raw_weights, dtype=torch.float32)


def _resolve_manifest_image_path(
    raw_path: str,
    manifest_dir: Path,
    prepared_root: Path | None,
) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if prepared_root is not None:
        rooted = prepared_root / candidate
        if rooted.exists():
            return rooted
    rel_to_manifest = manifest_dir / candidate
    if rel_to_manifest.exists():
        return rel_to_manifest
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Manifest image path '{raw_path}' not found under prepared_root={prepared_root} "
        f"or manifest_dir={manifest_dir}."
    )


def build_dataloaders_from_manifest(
    manifest_path: Path,
    preproc_cfg: PreprocessingConfig,
    class_names: tuple[str, ...],
    prepared_root: Path | None,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    seed: int,
    *,
    label_column: str | None = None,
    status_column: str | None = None,
    allowed_statuses: tuple[str, ...] = (),
) -> tuple[dict[str, DataLoader[tuple[torch.Tensor, int]]], dict[str, int], dict[str, dict[str, int]]]:
    """Load grouped train/val/test DataLoaders from a candidate manifest CSV."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Candidate manifest not found: {manifest_path}")

    sorted_classes = sorted(class_names)
    if not sorted_classes or len(sorted_classes) != len(set(sorted_classes)):
        raise ValueError("Provide nonempty, unique class_names")
    if bool(status_column) != bool(allowed_statuses):
        raise ValueError("Configure a status column together with its allowed statuses")
    class_to_idx = {name: idx for idx, name in enumerate(sorted_classes)}
    split_samples: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV is empty: {manifest_path}")
        fields = set(reader.fieldnames)

        path_col = next(
            (c for c in ("prepared_path", "image_path", "path", "file_path") if c in fields),
            None,
        )
        label_col = label_column or next((c for c in ("label", "class_name") if c in fields), None)
        if status_column is not None and status_column not in fields:
            raise ValueError(f"Manifest is missing configured status column {status_column!r}")
        if path_col is None or label_col not in fields or "split" not in fields:
            raise ValueError(
                f"Manifest {manifest_path} must contain split, label/class_name, and "
                f"prepared_path/image_path/path columns. Found: {sorted(fields)}"
            )

        group_splits = {}
        path_splits = {}
        selected_rows = []
        for row in reader:
            if status_column:
                if (row.get(status_column) or "").strip() not in allowed_statuses:
                    continue
            else:
                status = (row.get("status") or "").strip().lower()
                if status and status not in {"research_retained", "retained", "ok"}:
                    continue
            split = (row.get("split") or "").strip().lower()
            if split not in split_samples:
                continue
            for field in ("group_id", "sha256", "patient_group", "participant_id", "duplicate_group"):
                value = (row.get(field) or "").strip()
                if value:
                    key = (field, value.lower() if field == "sha256" else value)
                    prior = group_splits.setdefault(key, split)
                    if prior != split:
                        raise ValueError(f"Manifest {field} {value!r} crosses {prior} and {split}")
            raw_path = (row.get(path_col) or "").strip()
            if not raw_path:
                raise ValueError("A retained manifest row has no image path")
            label_name = (row.get(label_col) or "").strip()
            if label_name not in class_to_idx:
                raise ValueError(
                    f"Unexpected label '{label_name}' in {manifest_path}; expected {sorted_classes}."
                )
            selected_rows.append((split, raw_path, label_name))

        for split, raw_path, label_name in selected_rows:
            resolved_path = _resolve_manifest_image_path(
                raw_path, manifest_path.parent, prepared_root
            ).resolve()
            prior = path_splits.setdefault(resolved_path, split)
            if prior != split:
                raise ValueError(f"Manifest image path crosses {prior} and {split}: {resolved_path}")
            if resolved_path.name.startswith("aug_"):
                raise ValueError(
                    f"Found forbidden pre-augmented file '{resolved_path}' in manifest."
                )
            split_samples[split].append((resolved_path, class_to_idx[label_name]))

    for split_name, rows in split_samples.items():
        if not rows:
            raise ValueError(f"Manifest '{manifest_path}' produced 0 samples for split '{split_name}'.")

    train_classes = {name for _, name in split_samples["train"]}
    missing_classes = set(class_to_idx.values()) - train_classes
    if missing_classes:
        missing = [name for name, index in class_to_idx.items() if index in missing_classes]
        raise ValueError(f"Configured classes missing from retained train rows: {missing}")
    transforms_by_split = build_transforms(preproc_cfg)
    generator = torch.Generator()
    generator.manual_seed(seed)

    datasets: dict[str, ManifestImageDataset] = {}
    dataloaders: dict[str, DataLoader[tuple[torch.Tensor, int]]] = {}
    split_counts: dict[str, dict[str, int]] = {}

    for split_name in ("train", "val", "test"):
        ds = ManifestImageDataset(
            samples=split_samples[split_name],
            class_to_idx=class_to_idx,
            transform=transforms_by_split[split_name],
        )
        datasets[split_name] = ds
        split_counts[split_name] = ds.get_class_counts()
        dataloaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            generator=generator if split_name == "train" else None,
        )

    return dataloaders, class_to_idx, split_counts


def create_synthetic_smoke_splits(
    root_dir: Path,
    class_names: tuple[str, ...],
    samples_per_class: int = 2,
    image_size: int = 64,
    seed: int = 42,
) -> dict[str, Path]:
    """Create tiny synthetic train/val/test image directories for ``--smoke-test``."""
    rng = np.random.default_rng(seed)
    split_dirs: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        split_dir = root_dir / split
        for cls_idx, cls_name in enumerate(class_names):
            cls_dir = split_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for sample_idx in range(samples_per_class):
                base_color = np.array(
                    [
                        (cls_idx * 47 + 30) % 255,
                        (cls_idx * 83 + 60) % 255,
                        (cls_idx * 119 + 90) % 255,
                    ],
                    dtype=np.uint8,
                )
                noise = rng.integers(0, 25, size=(image_size, image_size, 3), dtype=np.uint8)
                arr = np.clip(base_color + noise, 0, 255).astype(np.uint8)
                Image.fromarray(arr, mode="RGB").save(cls_dir / f"syn_{sample_idx}.png")
        split_dirs[split] = split_dir
    return split_dirs


def build_smoke_dataloaders(
    smoke_root: Path,
    preproc_cfg: PreprocessingConfig,
    class_names: tuple[str, ...],
    batch_size: int = 4,
    seed: int = 42,
) -> tuple[dict[str, DataLoader[tuple[torch.Tensor, int]]], dict[str, int], dict[str, dict[str, int]]]:
    """Generate synthetic splits and return CPU/GPU DataLoaders for ``--smoke-test``."""
    split_dirs = create_synthetic_smoke_splits(
        root_dir=smoke_root / "synthetic_data",
        class_names=class_names,
        samples_per_class=2,
        seed=seed,
    )
    sorted_classes = sorted(class_names)
    class_to_idx = {name: idx for idx, name in enumerate(sorted_classes)}
    transforms_by_split = build_transforms(preproc_cfg)
    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloaders: dict[str, DataLoader[tuple[torch.Tensor, int]]] = {}
    split_counts: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        samples: list[tuple[Path, int]] = []
        for cls_name in sorted_classes:
            for img_path in sorted((split_dirs[split_name] / cls_name).glob("*.png")):
                samples.append((img_path, class_to_idx[cls_name]))
        ds = ManifestImageDataset(
            samples=samples,
            class_to_idx=class_to_idx,
            transform=transforms_by_split[split_name],
        )
        split_counts[split_name] = ds.get_class_counts()
        dataloaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=0,
            pin_memory=False,
            generator=generator if split_name == "train" else None,
        )
    return dataloaders, class_to_idx, split_counts


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...],
    optimizer: torch.optim.Optimizer | None = None,
    logging_frequency: int = 10,
    epoch_idx: int = 1,
    phase: str = "train",
    max_batches: int | None = None,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for batch_idx, (images, targets) in enumerate(loader, start=1):
            if max_batches is not None and batch_idx > max_batches:
                break
            images = images.to(device)
            targets = targets.to(device)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            probs = torch.softmax(logits.detach(), dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_targets.append(targets.detach().cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

            if is_train and logging_frequency > 0 and batch_idx % logging_frequency == 0:
                logger.info(
                    "Epoch %d [%s] batch %d/%d - loss=%.4f",
                    epoch_idx,
                    phase,
                    batch_idx,
                    len(loader),
                    float(loss.item()),
                )

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names)
    avg_loss = total_loss / max(1, total_samples)
    return {
        "loss": round(avg_loss, 4),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "roc_auc_macro_ovr": metrics["roc_auc_macro_ovr"],
    }


def compute_binary_abnormal_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | None,
    class_names: list[str] | tuple[str, ...],
    normal_class_name: str = "Normal",
) -> dict[str, Any]:
    """Compute binary Abnormal-vs-Normal sensitivity, specificity, PPV, NPV, and ROC-AUC.

    Positive class = Abnormal (all classes != ``normal_class_name``).
    Negative class = Normal (``normal_class_name``).
    """
    normal_idx: int | None = None
    for idx, name in enumerate(class_names):
        if name.strip().lower() == normal_class_name.strip().lower():
            normal_idx = idx
            break
    if normal_idx is None:
        raise ValueError(
            f"Normal class '{normal_class_name}' not found in class_names={list(class_names)}."
        )

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    true_abn = y_true_arr != normal_idx
    pred_abn = y_pred_arr != normal_idx

    tp = int(np.sum(true_abn & pred_abn))
    fn = int(np.sum(true_abn & ~pred_abn))
    tn = int(np.sum(~true_abn & ~pred_abn))
    fp = int(np.sum(~true_abn & pred_abn))

    sensitivity = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None
    ppv = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    npv = round(tn / (tn + fn), 4) if (tn + fn) > 0 else None

    binary_roc_auc: float | None = None
    if y_prob is not None and len(np.unique(true_abn.astype(np.int64))) == 2:
        p_abnormal = 1.0 - np.asarray(y_prob, dtype=np.float64)[:, normal_idx]
        binary_roc_auc = round(
            float(roc_auc_score(true_abn.astype(np.int64), p_abnormal)), 4
        )

    return {
        "positive_class": "Abnormal",
        "negative_class": class_names[normal_idx],
        "tp_abnormal": tp,
        "fn_abnormal": fn,
        "tn_normal": tn,
        "fp_normal": fp,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "abnormal_ppv": ppv,
        "normal_npv": npv,
        "binary_roc_auc": binary_roc_auc,
    }


def evaluate_with_binary_metrics(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    class_names: list[str] | tuple[str, ...],
    normal_class_name: str = "Normal",
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate multi-class and binary Abnormal-vs-Normal metrics on a DataLoader."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_idx, (images, targets) in enumerate(loader, start=1):
            if max_batches is not None and batch_idx > max_batches:
                break
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_targets.append(targets.numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names)
    metrics["binary_abnormal_vs_normal"] = compute_binary_abnormal_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        normal_class_name=normal_class_name,
    )
    return metrics


def _save_stage_checkpoint(
    path: Path,
    stage_name: str,
    stage_epoch: int,
    global_epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_metric: float,
    best_epoch: int,
    class_to_idx: dict[str, int],
    architecture: str,
    num_classes: int,
    dropout: float,
    random_seed: int,
    dataset_version: str,
    raw_config: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage_name,
        "stage_epoch": stage_epoch,
        "epoch": global_epoch,
        "best_epoch": best_epoch,
        "architecture": architecture,
        "num_classes": num_classes,
        "dropout": dropout,
        "class_to_idx": class_to_idx,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_metric": best_metric,
        "random_seed": random_seed,
        "dataset_version": dataset_version,
        "config": raw_config,
        "history": history,
    }
    torch.save(payload, path)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksum_manifest(
    files: dict[str, Path],
    output_path: Path,
    experiment_name: str,
) -> dict[str, Any]:
    """Write SHA-256 checksums for exported artifacts to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for label, path in files.items():
        if path.exists():
            artifacts[label] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
            }
    manifest = {
        "experiment_name": experiment_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Research prototype artifact only. Not clinically validated or approved "
            "for diagnostic use."
        ),
        "artifacts": artifacts,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def _build_stage_scheduler_cfg(stage_cfg: dict[str, Any], epochs: int) -> SchedulerConfig:
    sch = stage_cfg.get("scheduler", {})
    return SchedulerConfig(
        name=str(sch.get("name", "CosineAnnealingLR")),
        t_max=int(sch.get("t_max", epochs)),
        eta_min=float(sch.get("eta_min", 1e-5)),
        factor=float(sch.get("factor", 0.5)),
        patience=int(sch.get("patience", 1)),
    )


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full GPU-ready two-stage training, evaluation, and export pipeline."""
    raw_cfg = load_gpu_config(args.config)
    exp_cfg = raw_cfg.get("experiment", {})
    data_cfg = raw_cfg.get("data", {})
    mod_cfg = raw_cfg.get("model", {})
    trn_cfg = raw_cfg.get("training", {})
    ckpt_cfg = raw_cfg.get("checkpoints", {})
    eval_cfg = raw_cfg.get("evaluation", {})

    experiment_name = str(exp_cfg.get("name", "aurora_mobilenet_v3_large_gpu_v1"))
    if args.smoke_test:
        experiment_name = f"{experiment_name}_smoke"

    seed = int(trn_cfg.get("random_seed", 42))
    deterministic = bool(trn_cfg.get("deterministic", True))
    set_deterministic_seed(seed, deterministic)

    device = resolve_device(str(trn_cfg.get("device", "auto")))
    compute_info = report_compute_environment(device)

    out_root = args.output_dir
    if out_root is not None:
        checkpoint_dir = out_root / "checkpoints"
        trained_dir = out_root / "trained"
        experiments_dir = out_root / "experiments"
        reports_dir = out_root / "reports"
    else:
        checkpoint_dir = Path(ckpt_cfg.get("checkpoint_dir", "models/checkpoints/gpu_v1"))
        trained_dir = Path(ckpt_cfg.get("trained_dir", "models/trained"))
        experiments_dir = Path(exp_cfg.get("experiments_dir", "experiments"))
        reports_dir = Path(eval_cfg.get("reports_dir", "reports/model"))

    preproc_path = Path(
        exp_cfg.get("preprocessing_config", "configs/public_preprocessing_config.yaml")
    )
    preproc_cfg = (
        load_preprocessing_config(preproc_path)
        if preproc_path.exists()
        else PreprocessingConfig()
    )

    class_names = tuple(str(c) for c in mod_cfg.get("class_names", DEFAULT_CLASS_NAMES))
    normal_class_name = str(data_cfg.get("normal_class_name", "Normal"))
    batch_size = 4 if args.smoke_test else int(trn_cfg.get("batch_size", 32))
    num_workers = 0 if args.smoke_test else int(trn_cfg.get("num_workers", 2))
    pin_memory = (device.type == "cuda") and bool(trn_cfg.get("pin_memory", True))
    max_batches = 2 if args.smoke_test else None

    manifest_arg = args.manifest or (
        Path(data_cfg["candidate_manifest"]) if data_cfg.get("candidate_manifest") else None
    )
    prepared_root = args.prepared_root or (
        Path(data_cfg["prepared_root"]) if data_cfg.get("prepared_root") else None
    )

    if args.smoke_test:
        smoke_root = out_root if out_root is not None else Path("/tmp/aurora_gpu_smoke")
        dataloaders, class_to_idx, split_counts = build_smoke_dataloaders(
            smoke_root=smoke_root,
            preproc_cfg=preproc_cfg,
            class_names=class_names,
            batch_size=batch_size,
            seed=seed,
        )
        data_source_desc = "synthetic_smoke_test"
    elif manifest_arg is not None:
        dataloaders, class_to_idx, split_counts = build_dataloaders_from_manifest(
            manifest_path=manifest_arg,
            preproc_cfg=preproc_cfg,
            class_names=class_names,
            prepared_root=prepared_root,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
            label_column=data_cfg.get("label_column"),
            status_column=data_cfg.get("status_column"),
            allowed_statuses=tuple(data_cfg.get("allowed_statuses") or ()),
        )
        data_source_desc = str(manifest_arg)
    else:
        bundle = create_dataloaders(
            config_path=preproc_path,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
        dataloaders = bundle.dataloaders
        class_to_idx = bundle.class_to_idx
        split_counts = {k: ds.get_class_counts() for k, ds in bundle.datasets.items()}
        data_source_desc = str(preproc_path)

    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    ordered_class_names = tuple(idx_to_class[i] for i in range(len(idx_to_class)))
    num_classes = len(ordered_class_names)
    if set(ordered_class_names) != set(class_names) or int(mod_cfg.get("num_classes", num_classes)) != num_classes:
        raise ValueError("Configured class_names and num_classes must match the loaded classes")
    logger.info("Data source: %s | train_counts=%s", data_source_desc, split_counts["train"])

    weighting_strategy = str(trn_cfg.get("class_weighting", "sqrt_inverse"))
    class_weights = compute_class_weights(
        class_counts=split_counts["train"],
        class_to_idx=class_to_idx,
        strategy=weighting_strategy,
    )
    if class_weights is not None:
        logger.info("Class weights (%s): %s", weighting_strategy, class_weights.tolist())
        class_weights_device = class_weights.to(device)
    else:
        class_weights_device = None

    loss_cfg = trn_cfg.get("loss", {})
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.05))
    criterion = nn.CrossEntropyLoss(weight=class_weights_device, label_smoothing=label_smoothing)

    pretrained = False if args.smoke_test else bool(mod_cfg.get("pretrained", True))
    dropout = float(mod_cfg.get("dropout", 0.2))
    architecture = str(mod_cfg.get("architecture", "mobilenet_v3_large"))
    model, resolved_arch = build_model(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=True,
        dropout=dropout,
    )
    model = model.to(device)

    es_raw = trn_cfg.get("early_stopping", {})
    es_cfg = EarlyStoppingConfig(
        enabled=bool(es_raw.get("enabled", True)),
        monitor=str(es_raw.get("monitor", "val_macro_f1")),
        patience=int(es_raw.get("patience", 4)),
        min_delta=float(es_raw.get("min_delta", 0.0005)),
    )
    early_stopping = EarlyStopping(es_cfg)

    stage1_cfg = trn_cfg.get("stage1", {})
    stage2_cfg = trn_cfg.get("stage2", {})
    stage1_epochs = 1 if args.smoke_test else int(stage1_cfg.get("epochs", 5))
    stage2_enabled = True if args.smoke_test else bool(stage2_cfg.get("enabled", True))
    stage2_epochs = 1 if args.smoke_test else int(stage2_cfg.get("epochs", 10))
    weight_decay = float(trn_cfg.get("weight_decay", 1e-4))
    optimizer_name = str(trn_cfg.get("optimizer", "AdamW"))
    logging_frequency = int(trn_cfg.get("logging_frequency", 10))

    best_ckpt_path = checkpoint_dir / str(ckpt_cfg.get("best_filename", "best_model.pt"))
    last_ckpt_path = checkpoint_dir / str(ckpt_cfg.get("last_filename", "last_model.pt"))
    export_path = trained_dir / str(
        ckpt_cfg.get("export_filename", "aurora_mobilenet_v3_large_gpu_v1.pt")
    )
    checksum_path = trained_dir / str(
        ckpt_cfg.get("checksum_manifest_filename", "artifact_checksums.json")
    )

    resume_path = args.resume or (
        Path(trn_cfg["resume_from"]) if trn_cfg.get("resume_from") else None
    )
    resumed_ckpt: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    best_epoch = 1
    global_epoch = 0

    if resume_path is not None and resume_path.exists():
        resumed_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        history = list(resumed_ckpt.get("history", []))
        early_stopping.best_score = resumed_ckpt.get("best_metric")
        best_epoch = int(resumed_ckpt.get("best_epoch", resumed_ckpt.get("epoch", 1)))
        global_epoch = int(resumed_ckpt.get("epoch", 0))
        logger.info(
            "Loaded safe checkpoint (weights_only=True) from %s (stage=%s, epoch=%d).",
            resume_path,
            resumed_ckpt.get("stage"),
            global_epoch,
        )

    stages_to_run: list[tuple[str, int, float, bool, SchedulerConfig]] = [
        (
            "stage_1",
            stage1_epochs,
            float(stage1_cfg.get("learning_rate", 1e-3)),
            False,
            _build_stage_scheduler_cfg(stage1_cfg, stage1_epochs),
        )
    ]
    if stage2_enabled and stage2_epochs > 0:
        stages_to_run.append(
            (
                "stage_2",
                stage2_epochs,
                float(stage2_cfg.get("learning_rate", 1e-4)),
                bool(stage2_cfg.get("unfreeze_backbone", True)),
                _build_stage_scheduler_cfg(stage2_cfg, stage2_epochs),
            )
        )

    resumed_stage = resumed_ckpt.get("stage") if resumed_ckpt else None
    resumed_stage_epoch = int(resumed_ckpt.get("stage_epoch", 0)) if resumed_ckpt else 0
    skip_until_stage = resumed_stage is not None

    for stage_name, total_stage_epochs, stage_lr, should_unfreeze, sch_cfg in stages_to_run:
        if skip_until_stage and resumed_stage == "stage_2" and stage_name == "stage_1":
            continue

        # Each stage has its own patience window. Preserve the global best score.
        early_stopping.epochs_without_improvement = 0
        early_stopping.should_stop = False
        if should_unfreeze:
            unfreeze_backbone(model)
        total_params, trainable_params = count_parameters(model)
        optimizer = build_optimizer(
            model, lr=stage_lr, weight_decay=weight_decay, name=optimizer_name
        )
        scheduler = build_scheduler(optimizer, sch_cfg, total_stage_epochs)

        start_stage_epoch = 1
        if resumed_ckpt is not None and resumed_stage == stage_name:
            model.load_state_dict(resumed_ckpt["model_state_dict"])
            optimizer.load_state_dict(resumed_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resumed_ckpt["scheduler_state_dict"])
            start_stage_epoch = resumed_stage_epoch + 1
            resumed_ckpt = None
            skip_until_stage = False

        logger.info(
            "Starting %s | lr=%.6f | total_params=%d | trainable_params=%d | epochs=%d..%d",
            stage_name,
            stage_lr,
            total_params,
            trainable_params,
            start_stage_epoch,
            total_stage_epochs,
        )

        for stage_ep in range(start_stage_epoch, total_stage_epochs + 1):
            global_epoch += 1
            train_stats = _run_epoch(
                model=model,
                loader=dataloaders["train"],
                criterion=criterion,
                device=device,
                class_names=ordered_class_names,
                optimizer=optimizer,
                logging_frequency=logging_frequency,
                epoch_idx=global_epoch,
                phase=f"{stage_name}:train",
                max_batches=max_batches,
            )
            val_stats = _run_epoch(
                model=model,
                loader=dataloaders["val"],
                criterion=criterion,
                device=device,
                class_names=ordered_class_names,
                optimizer=None,
                logging_frequency=0,
                epoch_idx=global_epoch,
                phase=f"{stage_name}:val",
                max_batches=max_batches,
            )

            current_lr = float(optimizer.param_groups[0]["lr"])
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_stats["loss"])
            else:
                scheduler.step()

            monitored_val = float(
                val_stats["macro_f1"]
                if es_cfg.monitor == "val_macro_f1"
                else val_stats["loss"]
            )
            is_best = early_stopping.step(monitored_val)
            if is_best:
                best_epoch = global_epoch

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "stage_epoch": stage_ep,
                    "lr": round(current_lr, 8),
                    "train_loss": train_stats["loss"],
                    "train_accuracy": train_stats["accuracy"],
                    "train_macro_f1": train_stats["macro_f1"],
                    "val_loss": val_stats["loss"],
                    "val_accuracy": val_stats["accuracy"],
                    "val_macro_f1": val_stats["macro_f1"],
                    "val_roc_auc_macro_ovr": val_stats["roc_auc_macro_ovr"],
                    "is_best": is_best,
                }
            )

            best_score = float(
                early_stopping.best_score
                if early_stopping.best_score is not None
                else monitored_val
            )
            _save_stage_checkpoint(
                path=last_ckpt_path,
                stage_name=stage_name,
                stage_epoch=stage_ep,
                global_epoch=global_epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_score,
                best_epoch=best_epoch,
                class_to_idx=class_to_idx,
                architecture=resolved_arch,
                num_classes=num_classes,
                dropout=dropout,
                random_seed=seed,
                dataset_version=str(exp_cfg.get("dataset_version", "public_data_v1")),
                raw_config=raw_cfg,
                history=history,
            )
            if is_best:
                _save_stage_checkpoint(
                    path=best_ckpt_path,
                    stage_name=stage_name,
                    stage_epoch=stage_ep,
                    global_epoch=global_epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    best_metric=best_score,
                    best_epoch=best_epoch,
                    class_to_idx=class_to_idx,
                    architecture=resolved_arch,
                    num_classes=num_classes,
                    dropout=dropout,
                    random_seed=seed,
                    dataset_version=str(exp_cfg.get("dataset_version", "public_data_v1")),
                    raw_config=raw_cfg,
                    history=history,
                )

            logger.info(
                "[%s] Epoch %d | train_loss=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f | best=%s",
                stage_name,
                global_epoch,
                train_stats["loss"],
                val_stats["loss"],
                val_stats["accuracy"],
                val_stats["macro_f1"],
                is_best,
            )

            if early_stopping.should_stop:
                logger.info("Early stopping triggered during %s at global epoch %d.", stage_name, global_epoch)
                break

    # Export best checkpoint
    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt_path, export_path)

    # Experiment tracking
    exp_dir = experiments_dir / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    if args.config.exists():
        shutil.copy2(args.config, exp_dir / "training_config_snapshot.yaml")
    with (exp_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    if history:
        with (exp_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    run_metadata_path = exp_dir / "run_metadata.json"
    run_metadata = {
        "experiment_name": experiment_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_test": bool(args.smoke_test),
        "data_source": data_source_desc,
        "compute": compute_info,
        "architecture": resolved_arch,
        "class_weighting": weighting_strategy,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "split_counts": split_counts,
        "best_epoch": best_epoch,
        "monitored_metric": es_cfg.monitor,
        "best_monitored_value": early_stopping.best_score,
        "epochs_completed": len(history),
        "stages_completed": sorted({str(item["stage"]) for item in history}),
    }
    with run_metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2)

    # Evaluate best checkpoint
    best_model, loaded_class_to_idx, _ = load_checkpoint_for_inference(best_ckpt_path, device=device)
    loaded_idx_to_class = {idx: name for name, idx in loaded_class_to_idx.items()}
    eval_classes = [loaded_idx_to_class[i] for i in range(len(loaded_idx_to_class))]
    eval_split = str(eval_cfg.get("eval_split", "test"))

    eval_metrics = evaluate_with_binary_metrics(
        model=best_model,
        loader=dataloaders[eval_split],
        device=device,
        class_names=eval_classes,
        normal_class_name=normal_class_name,
        max_batches=max_batches,
    )
    eval_outputs = save_evaluation_artifacts(
        metrics=eval_metrics,
        reports_dir=reports_dir,
        history=history,
        split_name=eval_split,
    )

    binary_stats = eval_metrics["binary_abnormal_vs_normal"]
    with Path(eval_outputs["classification_report_txt"]).open("a", encoding="utf-8") as handle:
        handle.write("\n\nBinary Abnormal-vs-Normal Screening Metrics (Research Only)\n")
        handle.write(f"Sensitivity (Abnormal Recall): {binary_stats['sensitivity']}\n")
        handle.write(f"Specificity (Normal Recall):   {binary_stats['specificity']}\n")
        handle.write(f"Binary ROC-AUC:                {binary_stats['binary_roc_auc']}\n")

    checksum_manifest = write_checksum_manifest(
        files={
            "exported_model": export_path,
            "best_checkpoint": best_ckpt_path,
            "last_checkpoint": last_ckpt_path,
            "metrics_json": Path(eval_outputs["metrics_json"]),
            "run_metadata_json": run_metadata_path,
        },
        output_path=checksum_path,
        experiment_name=experiment_name,
    )

    logger.info(
        "Pipeline complete | accuracy=%.4f | macro_f1=%.4f | sensitivity=%s | specificity=%s | checksums=%s",
        eval_metrics["accuracy"],
        eval_metrics["macro_f1"],
        binary_stats["sensitivity"],
        binary_stats["specificity"],
        checksum_path,
    )

    return {
        "experiment_dir": str(exp_dir),
        "best_checkpoint": str(best_ckpt_path),
        "exported_model": str(export_path),
        "checksum_manifest": str(checksum_path),
        "reports_dir": str(reports_dir),
        "eval_metrics": eval_metrics,
        "checksums": checksum_manifest,
        "history": history,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
