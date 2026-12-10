"""Bounded research training and metrics for a single designated eye."""

from dataclasses import dataclass
from itertools import islice

import torch
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss

from .model import route_predictions


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    max_train_batches: int = 32
    max_validation_batches: int = 32
    learning_rate: float = 1e-3
    device: str = "cpu"

    def __post_init__(self):
        limits = (
            (self.epochs, 5), (self.max_train_batches, 512), (self.max_validation_batches, 512),
        )
        if any(type(value) is not int or not 1 <= value <= cap for value, cap in limits):
            raise ValueError("Provide positive epoch and batch budgets within the experiment caps")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be finite and in (0, 1]")
        if torch.device(self.device).type not in {"cpu", "cuda"}:
            raise ValueError("The detector research loop supports CPU and CUDA devices")


def _known_binary_loss(logits, targets):
    known = targets >= 0
    # Indexing masks unknown labels entirely, including their gradients.
    return F.binary_cross_entropy_with_logits(
        logits[known], targets[known].to(logits.dtype), reduction="sum",
    ) / known.sum().clamp_min(1)


def detector_loss(outputs, batch):
    """Mask unknown binary labels and regress boxes on verified target rows."""
    known = batch["box_known"].bool()
    predictions = outputs["boxes"][known]
    targets = batch["bbox"][known]
    presence = _known_binary_loss(outputs["presence_logits"], batch["eye_present"])
    localization = _known_binary_loss(outputs["localization_logits"], batch["localizable"])
    box = (
        F.smooth_l1_loss(predictions, targets, beta=0.1, reduction="sum") / 4
        + generalized_box_iou_loss(predictions, targets, reduction="sum")
    ) / known.sum().clamp_min(1)
    return presence + localization + box


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _aligned_iou(boxes, targets):
    intersection_start = torch.maximum(boxes[:, :2], targets[:, :2])
    intersection_end = torch.minimum(boxes[:, 2:], targets[:, 2:])
    intersection = (intersection_end - intersection_start).clamp_min(0).prod(dim=1)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(dim=1)
    target_area = (targets[:, 2:] - targets[:, :2]).clamp_min(0).prod(dim=1)
    return intersection / (area + target_area - intersection).clamp_min(1e-9)


def _move(batch, device):
    return {name: value.to(device) if torch.is_tensor(value) else value for name, value in batch.items()}


def _summarize(predictions):
    positive = predictions["eye_present"] == 1
    negative = predictions["eye_present"] == 0
    high_presence = predictions["high_presence"]
    located = predictions["candidate"]
    rejected = predictions["negative"]
    known_box = predictions["box_known"].bool()
    emitted_box = known_box & located
    iou = predictions["iou"]
    true_positives = int((high_presence & positive).sum())
    false_positives = int((high_presence & negative).sum())
    positive_count, negative_count = int(positive.sum()), int(negative.sum())
    target_count = int(known_box.sum())
    count = len(positive)
    return {
        "samples": count,
        "eye_present_count": positive_count,
        "non_eye_count": negative_count,
        "reference_box_count": target_count,
        "emitted_reference_box_count": int(emitted_box.sum()),
        "presence_precision": _ratio(true_positives, true_positives + false_positives),
        "presence_recall": _ratio(true_positives, positive_count),
        "non_eye_rejection_rate": _ratio(int((rejected & negative).sum()), negative_count),
        "false_positive_rate": _ratio(false_positives, negative_count),
        "mean_iou": float(iou[emitted_box].mean()) if emitted_box.any() else None,
        "localization_recall_at_0_5": _ratio(int((emitted_box & (iou >= 0.5)).sum()), target_count),
        "localization_recall_at_0_75": _ratio(int((emitted_box & (iou >= 0.75)).sum()), target_count),
        "abstention_rate": _ratio(int((~(located | rejected)).sum()), count),
    }


@torch.inference_mode()
def evaluate(model, batches, config=None, *, max_batches=None):
    """Report research thresholds, sample denominators and known defect strata."""
    config = model.config if config is None else config
    device = next(model.parameters()).device
    model.eval()
    fields = (
        "eye_present", "box_known", "high_presence", "candidate", "negative", "iou",
        "full_face", "partial_crop", "obstruction", "closed_eye",
    )
    collected = {name: [] for name in fields}
    for original in islice(batches, max_batches):
        batch = _move(original, device)
        outputs = model(batch["image"])
        high_presence, candidate, negative, boxes = route_predictions(
            outputs, config, batch.get("content_bounds"),
        )
        values = {
            "high_presence": high_presence, "candidate": candidate, "negative": negative,
            "iou": _aligned_iou(boxes, batch["bbox"]),
        }
        for name in fields:
            value = values.get(name, batch.get(name))
            if value is None:
                value = torch.full_like(candidate, -1, dtype=torch.int8)
            collected[name].append(value.reshape(-1).cpu())
    if not collected["eye_present"]:
        raise ValueError("Evaluation requires at least one batch")
    combined = {name: torch.cat(parts) for name, parts in collected.items()}
    metrics = _summarize(combined)
    metrics["strata"] = {
        name: _summarize({key: value[combined[name] == 1] for key, value in combined.items()})
        for name in ("full_face", "partial_crop", "obstruction", "closed_eye")
    }
    return metrics


def fit(model, train_batches, validation_batches, config=None):
    """Run a bounded experiment with reiterable batches and return observed history."""
    config = TrainingConfig() if config is None else config
    device = torch.device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history = []
    for epoch in range(config.epochs):
        model.train()
        losses = []
        for original in islice(train_batches, config.max_train_batches):
            batch = _move(original, device)
            if not (batch["eye_present"] >= 0).any() and not (batch["localizable"] >= 0).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = detector_loss(model(batch["image"]), batch)
            if not loss.isfinite():
                raise ValueError("Detector training loss is non-finite")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if not losses:
            raise ValueError("Training requires at least one supervised batch per epoch")
        history.append({
            "epoch": epoch + 1,
            "train_batches": len(losses),
            "train_loss": sum(losses) / len(losses),
            "validation": evaluate(model, validation_batches, max_batches=config.max_validation_batches),
        })
    return history
