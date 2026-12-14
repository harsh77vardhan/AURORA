"""Lightweight advisory quality scores and masked research supervision."""

import torch
from torch import nn

from .detector.data import prepare_image
from .detector.training import masked_binary_loss

QUALITY_HEADS = (
    "blur", "exposure", "obstruction", "partial_crop", "visibility_inadequate",
    "glare", "eligibility_uncertain",
)


def quality_targets(row):
    """Map v1 annotations to ordered binary targets with -1 for unsupported labels."""
    synthetic = row.get("synthetic") is True
    approved = row.get("reviewer_agreement") in {"single_review", "agreed", "adjudicated"}
    generated = synthetic and row.get("annotation_method") == "synthetic_recipe"
    if not approved and not generated:
        return torch.full((len(QUALITY_HEADS),), -1.0)

    def target(field, known):
        return known.get(row.get(field), -1)

    ternary = {"yes": 1, "no": 0}
    blur = {value: 1 for value in ("motion", "defocus", "mixed", "unspecified")}
    exposure = {value: 1 for value in ("underexposed", "overexposed", "mixed", "unspecified")}
    task_review = (
        not synthetic and row.get("eye_present") == "yes"
        and row.get("reviewer_agreement") in {"agreed", "adjudicated"}
        and bool(row.get("eligibility_task"))
    )
    return torch.tensor([
        target("blur_type", {"none": 0, **blur}),
        target("exposure_issue", {"none": 0, **exposure}),
        target("obstruction", ternary),
        target("partial_crop", ternary),
        target("visibility", {"inadequate": 1, "adequate": 0}) if task_review else -1,
        target("glare", ternary),
        target("eligibility", {"uncertain": 1, "usable": 0, "unusable": 0}) if task_review else -1,
    ], dtype=torch.float32)


class TechnicalQualityModel(nn.Module):
    """Share compact image features across quality labels with separate logits."""

    def __init__(self, image_size=96):
        super().__init__()
        if type(image_size) is not int or not 32 <= image_size <= 224:
            raise ValueError("Quality model image size must be between 32 and 224 pixels")
        self.image_size = image_size
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.heads = nn.Linear(128, len(QUALITY_HEADS))

    def forward(self, pixels):
        return self.heads(self.features(pixels))


def quality_loss(logits, labels):
    """Average losses only across heads with observed labels in the batch."""
    if logits.ndim != 2 or logits.shape != labels.shape or logits.shape[1] != len(QUALITY_HEADS):
        raise ValueError("Quality predictions and labels must have shape [N, number of heads]")
    losses = [
        masked_binary_loss(head_logits, head_labels)
        for head_logits, head_labels in zip(logits.unbind(1), labels.unbind(1), strict=True)
        if (head_labels >= 0).any()
    ]
    return torch.stack(losses).mean() if losses else logits.reshape(-1)[:0].sum()


class AdvisoryQualityPredictor:
    """Run a fitted local quality model; its raw scores cannot drive gate routing."""

    def __init__(self, model, *, supported_heads):
        self.model = model.cpu().eval()
        self.supported_heads = frozenset(supported_heads)
        if not self.supported_heads or not self.supported_heads <= set(QUALITY_HEADS):
            raise ValueError("Supply the quality heads with documented supervision")

    @torch.inference_mode()
    def __call__(self, image):
        tensor, _ = prepare_image(image, self.model.image_size)
        logits, = self.model(tensor.unsqueeze(0))
        return {
            name: float(score.sigmoid())
            for name, score in zip(QUALITY_HEADS, logits, strict=True)
            if name in self.supported_heads and score.isfinite()
        }


def technical_defect_comparison(heuristic, scores, *, threshold=0.5):
    """Compare research-only blur/exposure predictions with an OR hybrid."""
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be in (0, 1)")
    h = {
        "blur": "possible_blur" in heuristic,
        "exposure": bool({"too_dark", "too_bright"}.intersection(heuristic)),
    }
    learned = {name: scores[name] >= threshold if name in scores else None for name in h}
    return {
        "heuristic": h,
        "learned": learned,
        "hybrid": {
            name: h[name] or learned[name] if learned[name] is not None else h[name]
            for name in h
        },
    }
