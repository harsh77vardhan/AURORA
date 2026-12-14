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
import os
import re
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
    parser.add_argument(
        "--label-column",
        type=str,
        default=None,
        choices=["label", "binary_label"],
        help="Override data.label_column ('label' for multiclass, 'binary_label' for Normal vs Abnormal).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing checkpoints/exports in the target checkpoint directory.",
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


ALLOWED_CURATION_STATUSES = frozenset({"research_retained"})
ALLOWED_LABEL_COLUMNS = frozenset({"label", "binary_label"})
PROHIBITED_VARIANT_IDS = frozenset({"01_original_baseline_reference"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _compute_json_fingerprint(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    label_column: str = "label",
    allowed_curation_statuses: tuple[str, ...] = ("research_retained",),
    verify_file_checksums: bool = True,
) -> tuple[dict[str, DataLoader[tuple[torch.Tensor, int]]], dict[str, int], dict[str, dict[str, int]]]:
    """Load train/val/test DataLoaders from a candidate manifest CSV with strict leakage & curation checks."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Candidate manifest not found: {manifest_path}")
    if label_column not in ALLOWED_LABEL_COLUMNS:
        raise ValueError(
            f"Unsupported label_column {label_column!r}; expected one of {sorted(ALLOWED_LABEL_COLUMNS)}."
        )

    allowed_statuses = {s.strip().lower() for s in allowed_curation_statuses if s.strip()}
    if not allowed_statuses or not allowed_statuses.issubset(ALLOWED_CURATION_STATUSES):
        raise ValueError(
            f"Unsupported allowed_curation_statuses={allowed_curation_statuses!r}; "
            f"must be a non-empty subset of {sorted(ALLOWED_CURATION_STATUSES)}."
        )

    sorted_classes = sorted(class_names)
    class_to_idx = {name: idx for idx, name in enumerate(sorted_classes)}
    split_samples: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    group_splits: dict[str, set[str]] = {}
    sha_splits: dict[str, set[str]] = {}
    patient_splits: dict[str, set[str]] = {}
    parent_splits: dict[str, set[str]] = {}
    sha_labels: dict[str, set[str]] = {}
    image_id_labels: dict[str, set[str]] = {}
    seen_image_ids: set[str] = set()
    observed_labels: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV is empty: {manifest_path}")
        fields = set(reader.fieldnames)

        path_col = next(
            (c for c in ("prepared_path", "image_path", "path", "file_path") if c in fields),
            None,
        )
        required_cols = {"split", "group_id", "sha256", "curation_status", "research_eligibility", label_column}
        missing_cols = required_cols - fields
        if path_col is None or missing_cols:
            raise ValueError(
                f"Manifest {manifest_path} missing required columns {sorted(missing_cols)} "
                f"or path column. Found: {sorted(fields)}"
            )

        has_image_id = "image_id" in fields
        has_patient_col = next((c for c in ("patient_group", "participant_id") if c in fields), None)
        has_parent_col = "parent_image_id" if "parent_image_id" in fields else None
        has_prepared_sha = "prepared_sha256" in fields

        for row_num, row in enumerate(reader, start=2):
            variant_id = (row.get("variant_id") or "").strip()
            if variant_id in PROHIBITED_VARIANT_IDS:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_num} uses prohibited leaky reference variant '{variant_id}'."
                )
            eligibility = (row.get("research_eligibility") or "").strip().lower()
            if eligibility == "prohibited_leaky_reference":
                raise ValueError(
                    f"Manifest {manifest_path} row {row_num} is marked 'prohibited_leaky_reference' and cannot be used for training/eval."
                )

            curation_status = (row.get("curation_status") or "").strip().lower()
            if not curation_status:
                raise ValueError(f"Manifest {manifest_path} row {row_num} missing curation_status.")
            if curation_status not in allowed_statuses:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_num} has disallowed curation_status={curation_status!r}; "
                    f"allowed={sorted(allowed_statuses)}."
                )

            split = (row.get("split") or "").strip().lower()
            if split not in split_samples:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_num} has invalid split={split!r}; expected train/val/test."
                )

            raw_path = (row.get(path_col) or "").strip()
            if not raw_path:
                raise ValueError(f"Manifest {manifest_path} row {row_num} has empty {path_col}.")

            group_id = (row.get("group_id") or "").strip()
            sha256 = (row.get("sha256") or "").strip().lower()
            if not group_id or not sha256:
                raise ValueError(
                    f"Manifest {manifest_path} row {row_num} missing required group_id or sha256."
                )

            label_name = (row.get(label_column) or "").strip()
            if label_name not in class_to_idx:
                raise ValueError(
                    f"Unexpected label '{label_name}' in column '{label_column}' of {manifest_path}; expected {sorted_classes}."
                )
            observed_labels.add(label_name)

            if has_image_id:
                img_id = (row.get("image_id") or "").strip()
                if not img_id:
                    raise ValueError(f"Manifest {manifest_path} row {row_num} has empty image_id.")
                if img_id in seen_image_ids:
                    raise ValueError(f"Duplicate image_id {img_id!r} in manifest {manifest_path}.")
                seen_image_ids.add(img_id)
                image_id_labels.setdefault(img_id, set()).add(label_name)

            group_splits.setdefault(group_id, set()).add(split)
            sha_splits.setdefault(sha256, set()).add(split)
            sha_labels.setdefault(sha256, set()).add(label_name)

            if has_patient_col:
                pat = (row.get(has_patient_col) or "").strip()
                if pat:
                    patient_splits.setdefault(pat, set()).add(split)
            if has_parent_col:
                par = (row.get(has_parent_col) or "").strip()
                if par:
                    parent_splits.setdefault(par, set()).add(split)

            resolved_path = _resolve_manifest_image_path(
                raw_path, manifest_path.parent, prepared_root
            )
            if resolved_path.name.startswith("aug_"):
                raise ValueError(
                    f"Found forbidden pre-augmented file '{resolved_path}' in manifest."
                )
            if verify_file_checksums and has_prepared_sha:
                expected_prep_sha = (row.get("prepared_sha256") or "").strip().lower()
                if expected_prep_sha and _HEX64_RE.match(expected_prep_sha):
                    actual_sha = compute_sha256(resolved_path)
                    if actual_sha != expected_prep_sha:
                        raise ValueError(
                            f"Prepared image checksum mismatch for {resolved_path}: "
                            f"expected {expected_prep_sha}, got {actual_sha}"
                        )

            split_samples[split].append((resolved_path, class_to_idx[label_name]))

    leaked_groups = sorted(g for g, sps in group_splits.items() if len(sps) > 1)
    if leaked_groups:
        raise ValueError(
            f"Split leakage detected in {manifest_path}: {len(leaked_groups)} group_id(s) span multiple splits "
            f"(sample: {leaked_groups[:5]})."
        )
    leaked_shas = sorted(s for s, sps in sha_splits.items() if len(sps) > 1)
    if leaked_shas:
        raise ValueError(
            f"Split leakage detected in {manifest_path}: {len(leaked_shas)} sha256(s) span multiple splits."
        )
    leaked_patients = sorted(p for p, sps in patient_splits.items() if len(sps) > 1)
    if leaked_patients:
        raise ValueError(
            f"Patient split leakage detected in {manifest_path}: {len(leaked_patients)} patient(s) span multiple splits."
        )
    leaked_parents = sorted(p for p, sps in parent_splits.items() if len(sps) > 1)
    if leaked_parents:
        raise ValueError(
            f"Derivative split leakage detected in {manifest_path}: {len(leaked_parents)} parent_image_id(s) span multiple splits."
        )
    contradictory_shas = sorted(s for s, lbls in sha_labels.items() if len(lbls) > 1)
    if contradictory_shas:
        raise ValueError(
            f"Contradictory labels detected for identical sha256 in {manifest_path}: {contradictory_shas[:5]}."
        )
    contradictory_ids = sorted(i for i, lbls in image_id_labels.items() if len(lbls) > 1)
    if contradictory_ids:
        raise ValueError(
            f"Contradictory labels detected for identical image_id in {manifest_path}: {contradictory_ids[:5]}."
        )

    if observed_labels != set(sorted_classes):
        raise ValueError(
            f"Selected label_column={label_column!r} observed classes {sorted(observed_labels)} "
            f"do not match configured class_names {sorted_classes}."
        )

    for split_name, rows in split_samples.items():
        if not rows:
            raise ValueError(f"Manifest '{manifest_path}' produced 0 samples for split '{split_name}'.")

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
    *,
    experiment_name: str = "",
    model_version: str = "",
    preprocessing_fingerprint: str = "",
    manifest_fingerprint: str = "",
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
        "experiment_name": experiment_name,
        "model_version": model_version,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "manifest_fingerprint": manifest_fingerprint,
        "config": raw_config,
        "history": history,
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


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
        checkpoint_dir = Path(ckpt_cfg.get("checkpoint_dir", "models/checkpoints"))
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
    label_column = str(args.label_column or data_cfg.get("label_column", "label"))
    allowed_curation = tuple(
        str(s) for s in data_cfg.get("allowed_curation_statuses", ("research_retained",))
    )
    verify_checksums = bool(data_cfg.get("verify_file_checksums", True))

    preprocessing_fingerprint = (
        compute_sha256(preproc_path) if preproc_path.exists() else _compute_json_fingerprint(vars(preproc_cfg))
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
        manifest_fingerprint = "synthetic_smoke_test"
    elif manifest_arg is not None:
        manifest_fingerprint = compute_sha256(manifest_arg) if manifest_arg.exists() else ""
        dataloaders, class_to_idx, split_counts = build_dataloaders_from_manifest(
            manifest_path=manifest_arg,
            preproc_cfg=preproc_cfg,
            class_names=class_names,
            prepared_root=prepared_root,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
            label_column=label_column,
            allowed_curation_statuses=allowed_curation,
            verify_file_checksums=verify_checksums,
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
        manifest_fingerprint = preprocessing_fingerprint

    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    ordered_class_names = tuple(idx_to_class[i] for i in range(len(idx_to_class)))
    num_classes = len(ordered_class_names)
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
    base_es_enabled = bool(es_raw.get("enabled", True))
    base_es_monitor = str(es_raw.get("monitor", "val_macro_f1"))
    base_es_patience = int(es_raw.get("patience", 4))
    base_es_min_delta = float(es_raw.get("min_delta", 0.0005))

    def _build_stage_es(stage_raw: dict[str, Any]) -> tuple[EarlyStopping, EarlyStoppingConfig]:
        st_es = stage_raw.get("early_stopping", {}) if isinstance(stage_raw, dict) else {}
        cfg = EarlyStoppingConfig(
            enabled=bool(st_es.get("enabled", base_es_enabled)),
            monitor=str(st_es.get("monitor", base_es_monitor)),
            patience=int(st_es.get("patience", base_es_patience)),
            min_delta=float(st_es.get("min_delta", base_es_min_delta)),
        )
        return EarlyStopping(cfg), cfg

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
    model_version = str(ckpt_cfg.get("export_filename", "aurora_mobilenet_v3_large_gpu_v1.pt"))

    resume_path = args.resume or (
        Path(trn_cfg["resume_from"]) if trn_cfg.get("resume_from") else None
    )
    if resume_path is None and not args.overwrite and not args.smoke_test:
        existing_artifacts = [p for p in (best_ckpt_path, last_ckpt_path, export_path) if p.exists()]
        if existing_artifacts:
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint artifacts without --overwrite or --resume: "
                f"{[str(p) for p in existing_artifacts]}"
            )

    resumed_ckpt: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    global_best_score: float | None = None
    global_best_epoch = 1
    global_epoch = 0

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resumed_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        ckpt_arch = str(resumed_ckpt.get("architecture", ""))
        ckpt_num_classes = int(resumed_ckpt.get("num_classes", -1))
        ckpt_class_to_idx = dict(resumed_ckpt.get("class_to_idx", {}))
        if ckpt_arch != resolved_arch:
            raise ValueError(
                f"Incompatible resume checkpoint architecture {ckpt_arch!r}; expected {resolved_arch!r}."
            )
        if ckpt_num_classes != num_classes or ckpt_class_to_idx != class_to_idx:
            raise ValueError(
                f"Incompatible resume checkpoint class mapping (num_classes={ckpt_num_classes}, "
                f"class_to_idx={ckpt_class_to_idx}); expected num_classes={num_classes}, {class_to_idx}."
            )
        if resumed_ckpt.get("stage") not in {"stage_1", "stage_2"}:
            raise ValueError(f"Unsupported resume checkpoint stage: {resumed_ckpt.get('stage')!r}")
        history = list(resumed_ckpt.get("history", []))
        raw_best = resumed_ckpt.get("best_metric")
        global_best_score = float(raw_best) if raw_best is not None else None
        global_best_epoch = int(resumed_ckpt.get("best_epoch", resumed_ckpt.get("epoch", 1)))
        global_epoch = int(resumed_ckpt.get("epoch", 0))
        logger.info(
            "Loaded safe checkpoint (weights_only=True) from %s (stage=%s, epoch=%d).",
            resume_path,
            resumed_ckpt.get("stage"),
            global_epoch,
        )

    def _is_global_better(value: float, monitor: str, min_delta: float) -> bool:
        if global_best_score is None:
            return True
        if monitor == "val_loss":
            return value < (global_best_score - min_delta)
        return value > (global_best_score + min_delta)

    stages_to_run: list[tuple[str, int, float, bool, SchedulerConfig, dict[str, Any]]] = [
        (
            "stage_1",
            stage1_epochs,
            float(stage1_cfg.get("learning_rate", 1e-3)),
            False,
            _build_stage_scheduler_cfg(stage1_cfg, stage1_epochs),
            stage1_cfg,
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
                stage2_cfg,
            )
        )

    stages_configured = [item[0] for item in stages_to_run]
    stages_started: list[str] = []
    stages_completed: list[str] = []
    stages_skipped: list[str] = []
    stages_early_stopped: list[str] = []
    if not (stage2_enabled and stage2_epochs > 0):
        stages_skipped.append("stage_2")

    resumed_stage = resumed_ckpt.get("stage") if resumed_ckpt else None
    resumed_stage_epoch = int(resumed_ckpt.get("stage_epoch", 0)) if resumed_ckpt else 0
    skip_until_stage = resumed_stage is not None

    for stage_name, total_stage_epochs, stage_lr, should_unfreeze, sch_cfg, st_raw in stages_to_run:
        if skip_until_stage and resumed_stage == "stage_2" and stage_name == "stage_1":
            stages_skipped.append(stage_name)
            continue

        # When transitioning from Stage 1 to Stage 2 cleanly, initialize Stage 2 from best Stage 1 weights
        if (
            stage_name == "stage_2"
            and resumed_ckpt is None
            and "stage_1" in stages_started
            and best_ckpt_path.exists()
        ):
            best_s1_payload = torch.load(best_ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(best_s1_payload["model_state_dict"])
            logger.info("Initialized Stage 2 weights from best Stage 1 checkpoint: %s", best_ckpt_path)

        if should_unfreeze:
            unfreeze_backbone(model)
        total_params, trainable_params = count_parameters(model)
        optimizer = build_optimizer(
            model, lr=stage_lr, weight_decay=weight_decay, name=optimizer_name
        )
        scheduler = build_scheduler(optimizer, sch_cfg, total_stage_epochs)
        stage_es, stage_es_cfg = _build_stage_es(st_raw)

        start_stage_epoch = 1
        if resumed_ckpt is not None and resumed_stage == stage_name:
            model.load_state_dict(resumed_ckpt["model_state_dict"])
            optimizer.load_state_dict(resumed_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resumed_ckpt["scheduler_state_dict"])
            start_stage_epoch = resumed_stage_epoch + 1
            resumed_ckpt = None
            skip_until_stage = False
            if start_stage_epoch > total_stage_epochs:
                logger.info(
                    "Resumed %s already completed (%d/%d); advancing.",
                    stage_name,
                    resumed_stage_epoch,
                    total_stage_epochs,
                )
                stages_completed.append(stage_name)
                continue

        stages_started.append(stage_name)
        logger.info(
            "Starting %s | lr=%.6f | total_params=%d | trainable_params=%d | epochs=%d..%d",
            stage_name,
            stage_lr,
            total_params,
            trainable_params,
            start_stage_epoch,
            total_stage_epochs,
        )

        stage_stopped_early = False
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
                if stage_es_cfg.monitor == "val_macro_f1"
                else val_stats["loss"]
            )
            stage_es.step(monitored_val)
            is_best = _is_global_better(monitored_val, stage_es_cfg.monitor, stage_es_cfg.min_delta)
            if is_best:
                global_best_score = monitored_val
                global_best_epoch = global_epoch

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

            best_score_to_save = float(global_best_score if global_best_score is not None else monitored_val)
            _save_stage_checkpoint(
                path=last_ckpt_path,
                stage_name=stage_name,
                stage_epoch=stage_ep,
                global_epoch=global_epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_score_to_save,
                best_epoch=global_best_epoch,
                class_to_idx=class_to_idx,
                architecture=resolved_arch,
                num_classes=num_classes,
                dropout=dropout,
                random_seed=seed,
                dataset_version=str(exp_cfg.get("dataset_version", "public_data_v1")),
                raw_config=raw_cfg,
                history=history,
                experiment_name=experiment_name,
                model_version=model_version,
                preprocessing_fingerprint=preprocessing_fingerprint,
                manifest_fingerprint=manifest_fingerprint,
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
                    best_metric=best_score_to_save,
                    best_epoch=global_best_epoch,
                    class_to_idx=class_to_idx,
                    architecture=resolved_arch,
                    num_classes=num_classes,
                    dropout=dropout,
                    random_seed=seed,
                    dataset_version=str(exp_cfg.get("dataset_version", "public_data_v1")),
                    raw_config=raw_cfg,
                    history=history,
                    experiment_name=experiment_name,
                    model_version=model_version,
                    preprocessing_fingerprint=preprocessing_fingerprint,
                    manifest_fingerprint=manifest_fingerprint,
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

            if stage_es.should_stop:
                logger.info("Early stopping triggered during %s at global epoch %d.", stage_name, global_epoch)
                stage_stopped_early = True
                stages_early_stopped.append(stage_name)
                break

        stages_completed.append(stage_name)
        if stage_stopped_early:
            logger.info("Stage %s ended early; proceeding to any remaining configured stages.", stage_name)

    # Export best checkpoint atomically
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_tmp = export_path.with_suffix(".pt.tmp")
    shutil.copy2(best_ckpt_path, export_tmp)
    os.replace(export_tmp, export_path)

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
        "model_version": model_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_test": bool(args.smoke_test),
        "data_source": data_source_desc,
        "label_column": label_column,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "manifest_fingerprint": manifest_fingerprint,
        "compute": compute_info,
        "architecture": resolved_arch,
        "class_weighting": weighting_strategy,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "split_counts": split_counts,
        "best_epoch": global_best_epoch,
        "monitored_metric": base_es_monitor,
        "best_monitored_value": global_best_score,
        "epochs_completed": len(history),
        "stages_configured": stages_configured,
        "stages_started": stages_started,
        "stages_completed": stages_completed,
        "stages_skipped": stages_skipped,
        "stages_early_stopped": stages_early_stopped,
    }
    with run_metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2)

    # Evaluate best checkpoint with SHA-256 verification
    best_ckpt_sha256 = compute_sha256(best_ckpt_path)
    best_model, loaded_class_to_idx, _ = load_checkpoint_for_inference(
        best_ckpt_path,
        device=device,
        expected_sha256=best_ckpt_sha256,
    )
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
