"""Classification evaluation metrics for AURORA."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | None,
    class_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Compute comprehensive multi-class classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(class_names)))

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    roc_auc_macro_ovr: float | None = None
    per_class_auc: dict[str, float | None] = {name: None for name in class_names}
    if y_prob is not None and len(np.unique(y_true_arr)) == len(class_names):
        try:
            roc_auc_macro_ovr = round(
                float(
                    roc_auc_score(
                        y_true_arr,
                        y_prob,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                ),
                4,
            )
            for idx, name in enumerate(class_names):
                binary_true = (y_true_arr == idx).astype(np.int64)
                if binary_true.sum() > 0 and binary_true.sum() < len(binary_true):
                    per_class_auc[name] = round(float(roc_auc_score(binary_true, y_prob[:, idx])), 4)
        except ValueError:
            roc_auc_macro_ovr = None

    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_support[idx]),
            "roc_auc_ovr": per_class_auc[name],
        }

    return {
        "num_samples": int(len(y_true_arr)),
        "class_names": list(class_names),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "roc_auc_macro_ovr": roc_auc_macro_ovr,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }
