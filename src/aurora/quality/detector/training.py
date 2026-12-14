"""Bounded research training and metrics for a single designated eye."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from time import monotonic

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
    max_seconds: float = 3600
    patience: int = 2
    freeze_features: bool = False
    presence_positive_weight: float = 1.0
    localization_positive_weight: float = 1.0

    def __post_init__(self):
        limits = (
            (self.epochs, 10), (self.max_train_batches, 512), (self.max_validation_batches, 512),
        )
        if any(type(value) is not int or not 1 <= value <= cap for value, cap in limits):
            raise ValueError("Provide positive epoch and batch budgets within the experiment caps")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be finite and in (0, 1]")
        for value in (self.presence_positive_weight, self.localization_positive_weight):
            if type(value) not in (int, float) or not 0 < value <= 20:
                raise ValueError("Positive class weights must be in (0, 20]")
        if not 0 < self.max_seconds <= 3600 or type(self.patience) is not int or self.patience < 1:
            raise ValueError("Provide a positive time budget up to one hour and positive patience")
        if torch.device(self.device).type not in {"cpu", "cuda"}:
            raise ValueError("The detector research loop supports CPU and CUDA devices")


def masked_binary_loss(logits, targets, positive_weight=1.0):
    known = targets >= 0
    # Indexing masks unknown labels entirely, including their gradients.
    return F.binary_cross_entropy_with_logits(
        logits[known], targets[known].to(logits.dtype), reduction="sum",
        pos_weight=logits.new_tensor(positive_weight),
    ) / known.sum().clamp_min(1)


def detector_loss(outputs, batch, *, presence_weight=1.0, localization_weight=1.0):
    """Mask unknown binary labels and regress boxes on verified target rows."""
    known = batch["box_known"].bool()
    known_targets = batch["bbox"][known]
    if known_targets.numel() and (
        not known_targets.isfinite().all()
        or (known_targets < 0).any() or (known_targets > 1).any()
        or (known_targets[:, :2] >= known_targets[:, 2:]).any()
        or (batch["eye_present"][known] != 1).any()
        or (batch["localizable"][known] != 1).any()
    ):
        raise ValueError("Known boxes require valid normalized geometry and positive targets")
    predictions = outputs["boxes"][known]
    targets = known_targets
    presence = masked_binary_loss(outputs["presence_logits"], batch["eye_present"], presence_weight)
    localization = masked_binary_loss(outputs["localization_logits"], batch["localizable"], localization_weight)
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
    abstained = ~(located | rejected)
    known_box = predictions["box_known"].bool()
    emitted_box = known_box & located
    iou = predictions["iou"]
    true_positives = int((high_presence & positive).sum())
    false_positives = int((high_presence & negative).sum())
    positive_count, negative_count = int(positive.sum()), int(negative.sum())
    target_count = int(known_box.sum())
    count = len(positive)
    known_scores = (positive | negative) & predictions["score"].isfinite()
    scores = predictions["score"][known_scores]
    labels = positive[known_scores]
    matched = iou[emitted_box]
    proposal_iou = iou[known_box].nan_to_num(nan=0)
    known_localizable = predictions["localizable"] >= 0
    localizable_score = predictions["localizable_score"]
    localizable_correct = (
        (predictions["high_localizable"] == (predictions["localizable"] == 1))
        & localizable_score.isfinite() & known_localizable
    )
    decided_known = (located | rejected) & (positive | negative)
    routing_error = (rejected & positive) | (located & negative)
    return {
        "samples": count,
        "eye_present_count": positive_count,
        "non_eye_count": negative_count,
        "reference_box_count": target_count,
        "emitted_reference_box_count": int(emitted_box.sum()),
        "presence_precision": _ratio(true_positives, true_positives + false_positives),
        "presence_recall": _ratio(true_positives, positive_count),
        "presence_false_negative_rate": _ratio(positive_count - true_positives, positive_count),
        "localizability_known_count": int(known_localizable.sum()),
        "localizability_accuracy": _ratio(int(localizable_correct.sum()), int(known_localizable.sum())),
        "selective_presence_coverage": _ratio(int(decided_known.sum()), positive_count + negative_count),
        "selective_presence_error": _ratio(int(routing_error.sum()), int(decided_known.sum())),
        "non_eye_rejection_rate": _ratio(int((rejected & negative).sum()), negative_count),
        "presence_f1": _ratio(2 * true_positives, positive_count + true_positives + false_positives),
        "confusion_counts": {
            "true_positive": true_positives, "false_positive": false_positives,
            "true_negative": negative_count - false_positives,
            "false_negative": positive_count - true_positives,
        },
        "routing_counts": {
            truth: {
                "candidate": int((mask & located).sum()),
                "non_eye": int((mask & rejected).sum()),
                "abstain": int((mask & abstained).sum()),
            }
            for truth, mask in (
                ("eye", positive), ("non_eye", negative), ("unknown", ~(positive | negative)),
            )
        },
        "candidate_false_positive_rate": _ratio(int((located & negative).sum()), negative_count),
        "presence_brier": float((scores - labels.float()).square().mean()) if len(scores) else None,
        "mean_proposal_iou": float(proposal_iou.mean()) if len(proposal_iou) else None,
        "emitted_iou_quartiles": (
            torch.quantile(matched, torch.tensor([0.25, 0.5, 0.75], dtype=matched.dtype)).tolist()
            if len(matched) else None
        ),
        "false_positive_rate": _ratio(false_positives, negative_count),
        "mean_iou": float(iou[emitted_box].mean()) if emitted_box.any() else None,
        "localization_recall_at_0_5": _ratio(int((emitted_box & (iou >= 0.5)).sum()), target_count),
        "localization_recall_at_0_75": _ratio(int((emitted_box & (iou >= 0.75)).sum()), target_count),
        "abstention_rate": _ratio(int(abstained.sum()), count),
    }


@torch.inference_mode()
def evaluate(model, batches, config=None, *, max_batches=None, deadline=None, failure_limit=0,
             loss_weights=None):
    """Report research thresholds, sample denominators and known defect strata."""
    if type(failure_limit) is not int or not 0 <= failure_limit <= 1000:
        raise ValueError("failure_limit must be between 0 and 1000")
    config = model.config if config is None else config
    device = next(model.parameters()).device
    model.eval()
    fields = (
        "eye_present", "box_known", "high_presence", "candidate", "negative", "iou", "score",
        "localizable", "localizable_score", "high_localizable",
        "hard_negative", "full_face", "partial_crop", "obstruction", "closed_eye",
    )
    collected = {name: [] for name in fields}
    groups = {"source_id": [], "capture_modality": []}
    image_ids = []
    loss_outputs, loss_targets = defaultdict(list), defaultdict(list)
    for original in islice(batches, max_batches):
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Budget expired during detector validation")
        batch = _move(original, device)
        outputs = model(batch["image"])
        if loss_weights is not None:
            for key, tensor in outputs.items():
                loss_outputs[key].append(tensor.cpu())
            for key in ("box_known", "bbox", "eye_present", "localizable"):
                loss_targets[key].append(batch[key].cpu())
        _, candidate, negative, boxes = route_predictions(
            outputs, config, batch.get("content_bounds"),
        )
        logits = outputs["presence_logits"]
        scores = logits.sigmoid().masked_fill(~logits.isfinite(), float("nan"))
        local_logits = outputs["localization_logits"]
        local_scores = local_logits.sigmoid().masked_fill(~local_logits.isfinite(), float("nan"))
        if failure_limit:
            image_ids.extend(batch["image_id"])
        values = {
            "high_presence": scores >= config.presence_threshold,
            "candidate": candidate, "negative": negative,
            "iou": _aligned_iou(boxes, batch["bbox"]),
            "score": scores,
            "localizable_score": local_scores,
            "high_localizable": local_scores >= config.localization_threshold,
        }
        for name, values_for_group in groups.items():
            values_for_group.extend(batch.get(name, ["unknown"] * len(candidate)))
        for name in fields:
            value = values.get(name, batch.get(name))
            if value is None:
                value = torch.full_like(candidate, -1, dtype=torch.int8)
            collected[name].append(value.reshape(-1).cpu())
    if not collected["eye_present"]:
        raise ValueError("Evaluation requires at least one batch")
    combined = {name: torch.cat(parts) for name, parts in collected.items()}
    metrics = _summarize(combined)
    if loss_weights is not None:
        loss = detector_loss(
            {key: torch.cat(parts) for key, parts in loss_outputs.items()},
            {key: torch.cat(parts) for key, parts in loss_targets.items()},
            presence_weight=loss_weights[0], localization_weight=loss_weights[1],
        )
        if not loss.isfinite():
            raise ValueError("Detector validation loss is non-finite")
        metrics["validation_loss"] = float(loss)
    metrics["strata"] = {
        name: _summarize({key: value[combined[name] == 1] for key, value in combined.items()})
        for name in ("hard_negative", "full_face", "partial_crop", "obstruction", "closed_eye")
    }
    for field, groups_for_field in groups.items():
        indices = {}
        for index, group in enumerate(groups_for_field):
            indices.setdefault(group, []).append(index)
        metrics[f"by_{field}"] = {
            group: _summarize({key: value[rows] for key, value in combined.items()})
            for group, rows in sorted(indices.items())
        }
    scores = combined["score"]
    known = (combined["eye_present"] >= 0) & scores.isfinite()
    scores = scores[known]
    labels = combined["eye_present"][known] == 1
    metrics["presence_curve"] = []
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        high = scores >= threshold
        hits = int((high & labels).sum())
        metrics["presence_curve"].append({
            "threshold": threshold,
            "precision": _ratio(hits, int(high.sum())),
            "recall": _ratio(hits, int(labels.sum())),
            "false_positive_rate": _ratio(int((high & ~labels).sum()), int((~labels).sum())),
        })
    if failure_limit:
        positive = combined["eye_present"] == 1
        negative = combined["eye_present"] == 0
        candidate = combined["candidate"]
        box_known = combined["box_known"].bool()
        masks = {
            "missed_presence": positive & ~combined["high_presence"],
            "false_non_eye_route": positive & combined["negative"],
            "false_eye_candidate": negative & candidate,
            "missed_localization": box_known & ~candidate,
            "low_iou_candidate": box_known & candidate & (combined["iou"] < 0.5),
            "candidate_on_full_face_control": (
                (combined["full_face"] == 1) & (combined["localizable"] == 0) & candidate
            ),
        }
        metrics["failure_examples"] = {
            name: {"count": int(mask.sum()),
                   "image_ids": [image_ids[index] for index in mask.nonzero().flatten()[:failure_limit]]}
            for name, mask in masks.items()
        }
    return metrics


def fit(model, train_batches, validation_batches, config=None, *, on_best=None):
    """Run a bounded experiment with reiterable batches and return observed history."""
    config = TrainingConfig() if config is None else config
    device = torch.device(config.device)
    model.to(device)
    if config.freeze_features:
        model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    history = []
    deadline = monotonic() + config.max_seconds
    best_state, best_score, stale = None, float("inf"), 0
    for epoch in range(config.epochs):
        model.train()
        if config.freeze_features:
            model.features.eval()
        losses = []
        timed_out = False
        for original in islice(train_batches, config.max_train_batches):
            if monotonic() >= deadline:
                timed_out = True
                break
            batch = _move(original, device)
            if not (batch["eye_present"] >= 0).any() and not (batch["localizable"] >= 0).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = detector_loss(
                model(batch["image"]), batch, presence_weight=config.presence_positive_weight,
                localization_weight=config.localization_positive_weight,
            )
            if not loss.isfinite():
                raise ValueError("Detector training loss is non-finite")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if timed_out or monotonic() >= deadline:
            break
        if not losses:
            raise ValueError("Training requires at least one supervised batch per epoch")
        try:
            validation = evaluate(
                model, validation_batches, max_batches=config.max_validation_batches, deadline=deadline,
                loss_weights=(config.presence_positive_weight, config.localization_positive_weight),
            )
        except TimeoutError:
            break
        brier = validation["presence_brier"]
        overlap = validation["mean_proposal_iou"]
        parts = [part for part in (brier, None if overlap is None else 1 - overlap) if part is not None]
        if not parts:
            raise ValueError("Validation requires known presence or localization targets")
        score = sum(parts)
        improved = isfinite(score) and score < best_score
        history.append({
            "epoch": epoch + 1, "train_batches": len(losses), "train_loss": sum(losses) / len(losses),
            "validation": validation, "selection_loss": score, "selected_at_epoch": improved,
        })
        if improved:
            best_state = deepcopy(model.state_dict())
            best_score, stale = score, 0
            if on_best is not None:
                on_best(model, validation)
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise TimeoutError("No complete validated epoch fit within the budget")
    model.load_state_dict(best_state)
    model.eval()
    return history
