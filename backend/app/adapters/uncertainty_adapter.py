"""Uncertainty and abstention adapter for experimental classifier outputs."""

from __future__ import annotations

import math

from .base import UncertaintyResult


class UncertaintyAdapter:
    """Evaluates normalized Shannon entropy and top-1/top-2 probability margin."""

    def __init__(
        self,
        *,
        entropy_threshold: float = 0.70,
        min_margin: float = 0.15,
        require_calibrated: bool = True,
    ) -> None:
        self.entropy_threshold = entropy_threshold
        self.min_margin = min_margin
        self.require_calibrated = require_calibrated

    def evaluate(
        self,
        probabilities: dict[str, float],
        *,
        calibrated: bool = False,
    ) -> UncertaintyResult:
        """Return abstention decision and uncertainty metrics from raw probabilities."""
        if not probabilities:
            return UncertaintyResult(
                abstain=True,
                calibrated=False,
                normalized_entropy=None,
                top_margin=None,
                reason="no_probabilities",
            )

        values = [max(0.0, float(v)) for v in probabilities.values()]
        total = sum(values)
        if total <= 0.0:
            return UncertaintyResult(
                abstain=True,
                calibrated=False,
                normalized_entropy=None,
                top_margin=None,
                reason="invalid_probability_distribution",
            )

        probs = [v / total for v in values]
        num_classes = len(probs)
        if num_classes > 1:
            raw_entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
            norm_entropy = min(1.0, max(0.0, raw_entropy / math.log(num_classes)))
        else:
            norm_entropy = 0.0

        sorted_probs = sorted(probs, reverse=True)
        top_margin = (
            sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
        )

        reasons: list[str] = []
        if self.require_calibrated and not calibrated:
            reasons.append("model_uncalibrated")
        if norm_entropy > self.entropy_threshold:
            reasons.append("high_entropy")
        if top_margin < self.min_margin:
            reasons.append("low_margin")

        return UncertaintyResult(
            abstain=bool(reasons),
            calibrated=bool(calibrated),
            normalized_entropy=round(norm_entropy, 4),
            top_margin=round(top_margin, 4),
            reason=",".join(reasons) if reasons else None,
        )
