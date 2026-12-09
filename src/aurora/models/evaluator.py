"""Evaluation pipeline, report generation, and diagnostic plots for AURORA."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aurora.models.metrics import compute_classification_metrics

logger = logging.getLogger(__name__)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    class_names: list[str] | tuple[str, ...],
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a classification model on a DataLoader and return full metrics."""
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
    return compute_classification_metrics(y_true, y_pred, y_prob, class_names)


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str] | tuple[str, ...],
    output_path: Path,
    split_name: str = "test",
) -> None:
    """Save an annotated confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9.5)
    ax.set_yticklabels(class_names, fontsize=9.5)

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = int(cm_arr[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#111827",
                fontweight="bold",
                fontsize=9.5,
            )

    ax.set_title(f"AURORA Baseline — Confusion Matrix ({split_name})", fontweight="bold", pad=12)
    ax.set_ylabel("True Class")
    ax.set_xlabel("Predicted Class")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_training_curves(history: list[dict[str, Any]], output_path: Path) -> None:
    """Save loss and accuracy/macro-F1 training curves."""
    if not history:
        return

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_loss = [float(item["val_loss"]) for item in history]
    train_acc = [float(item["train_accuracy"]) for item in history]
    val_acc = [float(item["val_accuracy"]) for item in history]
    val_f1 = [float(item["val_macro_f1"]) for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss", color="#2b5c8f")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss", color="#b84a39")
    axes[0].set_title("Training & Validation Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy", color="#2b5c8f")
    axes[1].plot(epochs, val_acc, marker="s", label="Val Accuracy", color="#3a7ca5")
    axes[1].plot(epochs, val_f1, marker="^", label="Val Macro-F1", color="#d9822b")
    axes[1].set_title("Accuracy & Macro-F1 Progression", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    fig.suptitle("AURORA Baseline Training Curves", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path)
    plt.close(fig)


def plot_per_class_metrics(
    per_class: dict[str, dict[str, Any]],
    output_path: Path,
    split_name: str = "test",
) -> None:
    """Save grouped bar chart of per-class precision, recall, and F1."""
    classes = list(per_class.keys())
    precision = [per_class[c]["precision"] for c in classes]
    recall = [per_class[c]["recall"] for c in classes]
    f1 = [per_class[c]["f1"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    ax.bar(x - width, precision, width, label="Precision", color="#2b5c8f")
    ax.bar(x, recall, width, label="Recall", color="#5c9ead")
    ax.bar(x + width, f1, width, label="F1-Score", color="#d9822b")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=9.5)
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"AURORA Baseline — Per-Class Metrics ({split_name})", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_evaluation_artifacts(
    metrics: dict[str, Any],
    reports_dir: Path,
    history: list[dict[str, Any]] | None = None,
    split_name: str = "test",
) -> dict[str, str]:
    """Save metrics JSON, classification report, confusion matrix, and charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = reports_dir / "metrics.json"
    report_txt_path = reports_dir / "classification_report.txt"
    cm_path = reports_dir / "confusion_matrix.png"
    per_class_path = reports_dir / "per_class_metrics.png"
    curves_path = reports_dir / "training_curves.png"

    serializable = {
        k: v for k, v in metrics.items() if k != "classification_report_text"
    }
    serializable["eval_split"] = split_name
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)

    with report_txt_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Evaluation Split: {split_name}\n")
        handle.write(f"Samples: {metrics['num_samples']}\n")
        handle.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        handle.write(f"Macro F1: {metrics['macro_f1']:.4f}\n")
        handle.write(f"ROC-AUC (Macro OvR): {metrics['roc_auc_macro_ovr']}\n\n")
        handle.write(metrics["classification_report_text"])

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        metrics["class_names"],
        cm_path,
        split_name=split_name,
    )
    plot_per_class_metrics(metrics["per_class"], per_class_path, split_name=split_name)

    outputs = {
        "metrics_json": str(metrics_path),
        "classification_report_txt": str(report_txt_path),
        "confusion_matrix_png": str(cm_path),
        "per_class_metrics_png": str(per_class_path),
    }

    if history:
        plot_training_curves(history, curves_path)
        outputs["training_curves_png"] = str(curves_path)

    logger.info("Saved evaluation artifacts to: %s", reports_dir)
    return outputs
