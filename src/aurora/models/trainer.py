"""Training pipeline, checkpointing, early stopping, and experiment tracking."""

from __future__ import annotations

import csv
import json
import logging
import random
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from aurora.models.config import EarlyStoppingConfig, SchedulerConfig, TrainingConfig
from aurora.models.losses import build_loss
from aurora.models.metrics import compute_classification_metrics
from aurora.models.model import build_model, count_parameters

logger = logging.getLogger(__name__)


def set_deterministic_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str) -> torch.device:
    """Resolve runtime device from config preference (``auto``, ``cpu``, ``cuda``)."""
    pref = device_pref.lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(pref)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, name: str = "AdamW") -> AdamW:
    """Create optimizer over trainable parameters."""
    if name.lower() != "adamw":
        raise ValueError(f"Unsupported optimizer '{name}'. Expected AdamW.")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found in model.")
    return AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def build_scheduler(
    optimizer: AdamW,
    scheduler_cfg: SchedulerConfig,
    epochs: int,
) -> CosineAnnealingLR | ReduceLROnPlateau:
    """Create learning-rate scheduler from configuration."""
    name = scheduler_cfg.name.lower()
    if name == "cosineannealinglr":
        t_max = max(1, scheduler_cfg.t_max or epochs)
        return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=scheduler_cfg.eta_min)
    if name == "reducelronplateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_cfg.factor,
            patience=scheduler_cfg.patience,
            min_lr=scheduler_cfg.eta_min,
        )
    raise ValueError(f"Unsupported scheduler '{scheduler_cfg.name}'.")


class EarlyStopping:
    """Monitor validation metric and signal early stop when improvement stalls."""

    def __init__(self, cfg: EarlyStoppingConfig) -> None:
        self.enabled = cfg.enabled
        self.monitor = cfg.monitor
        self.patience = cfg.patience
        self.min_delta = cfg.min_delta
        self.mode = "max" if "f1" in cfg.monitor or "acc" in cfg.monitor else "min"
        self.best_score: float | None = None
        self.epochs_without_improvement = 0
        self.should_stop = False

    def step(self, current_value: float) -> bool:
        """Update tracker and return True if ``current_value`` is a new best."""
        if self.best_score is None:
            self.best_score = current_value
            self.epochs_without_improvement = 0
            return True

        improved = (
            current_value > self.best_score + self.min_delta
            if self.mode == "max"
            else current_value < self.best_score - self.min_delta
        )
        if improved:
            self.best_score = current_value
            self.epochs_without_improvement = 0
            return True

        self.epochs_without_improvement += 1
        if self.enabled and self.epochs_without_improvement >= self.patience:
            self.should_stop = True
        return False


def _serialize_config(cfg: TrainingConfig) -> dict[str, Any]:
    raw = asdict(cfg)

    def _convert(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    return _convert(raw)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...],
    optimizer: AdamW | None = None,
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
                    "Epoch %d [%s] batch %d/%d - batch_loss=%.4f",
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


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR | ReduceLROnPlateau,
    best_metric: float,
    best_epoch: int,
    class_to_idx: dict[str, int],
    architecture: str,
    cfg: TrainingConfig,
    history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_epoch": best_epoch,
        "architecture": architecture,
        "num_classes": cfg.model.num_classes,
        "dropout": cfg.model.dropout,
        "class_to_idx": class_to_idx,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_metric": best_metric,
        "random_seed": cfg.training.random_seed,
        "dataset_version": cfg.experiment.dataset_version,
        "config": _serialize_config(cfg),
        "history": history,
    }
    torch.save(payload, path)


def _infer_best_epoch(
    ckpt: dict[str, Any],
    history: list[dict[str, Any]],
    early_stopping: EarlyStopping,
) -> int:
    """Restore ``best_epoch`` from checkpoint or infer it from legacy history."""
    if ckpt.get("best_epoch") is not None:
        return int(ckpt["best_epoch"])

    if history:
        best_entries = [entry for entry in history if entry.get("is_best") and entry.get("epoch") is not None]
        if best_entries:
            return int(best_entries[-1]["epoch"])

        monitor_key = early_stopping.monitor
        metric_entries = [
            entry
            for entry in history
            if entry.get("epoch") is not None and entry.get(monitor_key) is not None
        ]
        if metric_entries:
            selector = max if early_stopping.mode == "max" else min
            best_entry = selector(metric_entries, key=lambda entry: float(entry[monitor_key]))
            return int(best_entry["epoch"])

    return int(ckpt.get("epoch", 1))


def _save_experiment_tracking(
    cfg: TrainingConfig,
    architecture: str,
    device: torch.device,
    total_params: int,
    trainable_params: int,
    history: list[dict[str, Any]],
    best_epoch: int,
    best_metric: float,
    config_source_path: Path | None,
) -> Path:
    exp_dir = cfg.experiment.experiments_dir / cfg.experiment.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot training & preprocessing configs
    if config_source_path is not None and config_source_path.exists():
        shutil.copy2(config_source_path, exp_dir / "training_config_snapshot.yaml")
    if cfg.experiment.preprocessing_config.exists():
        shutil.copy2(
            cfg.experiment.preprocessing_config, exp_dir / "preprocessing_config_snapshot.yaml"
        )

    with (exp_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    if history:
        with (exp_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    dataset_split_info: dict[str, Any] = {}
    if cfg.experiment.dataset_metadata.exists():
        with cfg.experiment.dataset_metadata.open("r", encoding="utf-8") as handle:
            dataset_split_info = json.load(handle)

    metadata = {
        "experiment_name": cfg.experiment.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture,
        "pretrained": cfg.model.pretrained,
        "freeze_backbone": cfg.model.freeze_backbone,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(device),
        "random_seed": cfg.training.random_seed,
        "dataset_version": cfg.experiment.dataset_version,
        "dataset_split_totals": dataset_split_info.get("split_totals", {}),
        "best_epoch": best_epoch,
        "monitored_metric": cfg.training.early_stopping.monitor,
        "best_monitored_value": best_metric,
        "epochs_completed": len(history),
    }
    with (exp_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return exp_dir


def train_baseline(
    cfg: TrainingConfig,
    train_loader: DataLoader[tuple[torch.Tensor, int]],
    val_loader: DataLoader[tuple[torch.Tensor, int]],
    class_to_idx: dict[str, int],
    config_source_path: Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train the baseline model with checkpointing, early stopping, and experiment tracking."""
    set_deterministic_seed(cfg.training.random_seed, cfg.training.deterministic)
    device = resolve_device(cfg.training.device)

    if not class_to_idx:
        raise ValueError("class_to_idx must not be empty.")
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    if len(idx_to_class) != len(class_to_idx) or set(idx_to_class.keys()) != set(range(len(class_to_idx))):
        raise ValueError(
            f"class_to_idx must map class names to contiguous indices 0..N-1, got {class_to_idx}."
        )
    ordered_class_names = tuple(idx_to_class[i] for i in range(len(idx_to_class)))

    if cfg.model.num_classes != len(ordered_class_names):
        raise ValueError(
            f"Config num_classes ({cfg.model.num_classes}) does not match "
            f"dataset class_to_idx count ({len(ordered_class_names)})."
        )

    if cfg.model.class_names:
        cfg_class_names = tuple(cfg.model.class_names)
        if len(cfg_class_names) != len(ordered_class_names) or cfg_class_names != ordered_class_names:
            raise ValueError(
                f"Config class_names {cfg_class_names} does not match "
                f"dataset ordered_class_names {ordered_class_names}."
            )

    model, resolved_arch = build_model(
        architecture=cfg.model.architecture,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        freeze_backbone=cfg.model.freeze_backbone,
        dropout=cfg.model.dropout,
    )
    model = model.to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = build_loss(cfg.training.loss)
    optimizer = build_optimizer(
        model,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        name=cfg.training.optimizer,
    )
    scheduler = build_scheduler(optimizer, cfg.training.scheduler, cfg.training.epochs)
    early_stopping = EarlyStopping(cfg.training.early_stopping)

    start_epoch = 1
    best_epoch = 1
    history: list[dict[str, Any]] = []

    if cfg.training.resume_from is not None and cfg.training.resume_from.exists():
        ckpt = torch.load(cfg.training.resume_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))
        early_stopping.best_score = ckpt.get("best_metric")
        best_epoch = _infer_best_epoch(ckpt, history, early_stopping)
        logger.info(
            "Resumed training from '%s' at epoch %d (best_epoch=%d).",
            cfg.training.resume_from,
            start_epoch,
            best_epoch,
        )

    best_ckpt_path = cfg.checkpoints.checkpoint_dir / cfg.checkpoints.best_filename
    last_ckpt_path = cfg.checkpoints.checkpoint_dir / cfg.checkpoints.last_filename
    export_path = cfg.checkpoints.trained_dir / cfg.checkpoints.export_filename

    logger.info(
        "Starting training on %s | arch=%s | total_params=%d | trainable_params=%d | epochs=%d",
        device,
        resolved_arch,
        total_params,
        trainable_params,
        cfg.training.epochs,
    )

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        train_stats = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            class_names=ordered_class_names,
            optimizer=optimizer,
            logging_frequency=cfg.training.logging_frequency,
            epoch_idx=epoch,
            phase="train",
            max_batches=max_batches,
        )
        val_stats = _run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            class_names=ordered_class_names,
            optimizer=None,
            logging_frequency=0,
            epoch_idx=epoch,
            phase="val",
            max_batches=max_batches,
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_stats["loss"])
        else:
            scheduler.step()

        monitor_key = cfg.training.early_stopping.monitor
        monitored_val = float(
            val_stats["macro_f1"] if monitor_key == "val_macro_f1" else val_stats["loss"]
        )
        is_best = early_stopping.step(monitored_val)

        epoch_record = {
            "epoch": epoch,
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
        history.append(epoch_record)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f | best=%s",
            epoch,
            cfg.training.epochs,
            train_stats["loss"],
            train_stats["accuracy"],
            val_stats["loss"],
            val_stats["accuracy"],
            val_stats["macro_f1"],
            is_best,
        )

        if is_best:
            best_epoch = epoch

        best_score = float(early_stopping.best_score if early_stopping.best_score is not None else monitored_val)
        _save_checkpoint(
            last_ckpt_path,
            epoch,
            model,
            optimizer,
            scheduler,
            best_score,
            best_epoch,
            class_to_idx,
            resolved_arch,
            cfg,
            history,
        )
        if is_best:
            _save_checkpoint(
                best_ckpt_path,
                epoch,
                model,
                optimizer,
                scheduler,
                best_score,
                best_epoch,
                class_to_idx,
                resolved_arch,
                cfg,
                history,
            )

        if early_stopping.should_stop:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    # Export best checkpoint into models/trained/
    export_path.parent.mkdir(parents=True, exist_ok=True)
    if best_ckpt_path.exists():
        shutil.copy2(best_ckpt_path, export_path)

    best_score_final = float(early_stopping.best_score if early_stopping.best_score is not None else 0.0)
    exp_dir = _save_experiment_tracking(
        cfg=cfg,
        architecture=resolved_arch,
        device=device,
        total_params=total_params,
        trainable_params=trainable_params,
        history=history,
        best_epoch=best_epoch,
        best_metric=best_score_final,
        config_source_path=config_source_path,
    )

    return {
        "architecture": resolved_arch,
        "device": str(device),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "best_epoch": best_epoch,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "exported_model": str(export_path),
        "experiment_dir": str(exp_dir),
        "history": history,
    }
