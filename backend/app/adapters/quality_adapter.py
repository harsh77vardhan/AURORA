"""Fail-closed image quality assessment adapter wrapping ``aurora.quality`` when available."""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from .base import QualityAssessmentResult
from .eye_detector_adapter import EyeDetectorAdapter


class QualityAssessmentAdapter:
    """Wraps ``aurora.quality`` in memory when available; otherwise fails closed."""

    def __init__(self, eye_detector: EyeDetectorAdapter | None = None) -> None:
        self._eye_detector = eye_detector or EyeDetectorAdapter()
        self._quality_available = False
        self._config: Any = None
        try:
            from pathlib import Path

            from aurora.quality.config import QualityConfig
            from aurora.quality.eligibility import FEEDBACK, quality_problems  # noqa: F401
            from aurora.quality.quality_metrics import measure  # noqa: F401

            qcfg_path = Path("configs/quality_config.yaml")
            self._config = QualityConfig.load(qcfg_path) if qcfg_path.exists() else QualityConfig()
            self._quality_available = True
        except Exception:  # noqa: BLE001 - fail closed when aurora.quality is absent
            self._quality_available = False
            self._config = None

    @property
    def available(self) -> bool:
        return self._quality_available

    @property
    def is_simulated(self) -> bool:
        return False

    def assess(self, image: Image.Image) -> QualityAssessmentResult:
        """Assess image quality in memory without writing user images to disk."""
        if not self._quality_available:
            return QualityAssessmentResult(
                status="UNCERTAIN",
                eye_status="unavailable",
                eye_bbox=None,
                visibility="unknown",
                problems=("quality_gate_unavailable",),
                instructions=(
                    "Automated image quality assessment is currently unavailable.",
                ),
                measurements={},
                available=False,
                is_simulated=False,
                uncertainty="quality_module_unavailable",
            )

        try:
            t0 = time.perf_counter()
            from aurora.quality.eligibility import FEEDBACK, quality_problems
            from aurora.quality.quality_metrics import measure

            whole_metrics = measure(image, max_side=self._config.analysis_max_side, regional=True)
            eye_res = self._eye_detector.detect(image)

            problems = list(quality_problems(whole_metrics, self._config))
            measurements: dict[str, Any] = {"whole_image": dict(whole_metrics)}

            if eye_res.status == "not_eye":
                problems.append("not_eye")
                status = "REJECT"
            elif eye_res.status in {"unavailable", "uncertain", "not_evaluated"}:
                problems.append("visibility_uncertain")
                status = "UNCERTAIN"
            elif eye_res.visibility != "established":
                problems.append("eye_not_established")
                status = "UNCERTAIN"
            else:
                if eye_res.bbox is not None:
                    crop = image.crop(eye_res.bbox)
                    region_metrics = measure(crop, max_side=self._config.analysis_max_side)
                    measurements["eye_region"] = dict(region_metrics)
                    problems.extend(quality_problems(region_metrics, self._config))
                status = "RETAKE" if problems else "ACCEPT"

            dedup_problems = tuple(dict.fromkeys(problems))
            instructions = tuple(
                FEEDBACK[p] for p in dedup_problems if p in FEEDBACK
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return QualityAssessmentResult(
                status=status,
                eye_status=eye_res.status,
                eye_bbox=eye_res.bbox,
                visibility=eye_res.visibility,
                problems=dedup_problems,
                instructions=instructions,
                measurements=measurements,
                available=True,
                is_simulated=False,
                uncertainty=eye_res.reason or "",
                processing_ms=elapsed_ms,
                screening_authorized=False,
            )
        except Exception as exc:  # noqa: BLE001, pragma: no cover - defensive fail-closed guard
            return QualityAssessmentResult(
                status="UNCERTAIN",
                eye_status="unavailable",
                eye_bbox=None,
                visibility="unknown",
                problems=("quality_assessment_error",),
                instructions=("Unable to verify image quality.",),
                measurements={},
                available=False,
                is_simulated=False,
                uncertainty=f"quality_error: {type(exc).__name__}",
            )
