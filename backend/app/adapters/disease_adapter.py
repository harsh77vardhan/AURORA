"""Experimental disease classifier adapter using ``aurora.models.inference``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from .base import DiseaseScreeningResult


class DiseaseScreeningAdapter:
    """Wraps ``load_checkpoint_for_inference`` and ``predict_batch`` with strict gating.

    Never downloads weights automatically and never runs unless ``research_mode_enabled``
    is True, a local checkpoint is loaded with ``weights_only=True``, and the quality
    gate returned ``"ACCEPT"``.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        preprocessing_config_path: Path | str,
        *,
        research_mode_enabled: bool = False,
        expected_sha256: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.preprocessing_config_path = Path(preprocessing_config_path)
        self.research_mode_enabled = research_mode_enabled
        self.expected_sha256 = expected_sha256
        self.device = device

        self._model: Any = None
        self._idx_to_class: dict[int, str] = {}
        self._transform: Callable[[Image.Image], Any] | None = None
        self._architecture: str | None = None
        self._model_version: str | None = None
        self._checkpoint_sha256: str | None = None
        self._load_error_code: str | None = None
        self._load_error_message: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._transform is not None

    @property
    def model_version(self) -> str | None:
        return self._model_version

    @property
    def checkpoint_sha256(self) -> str | None:
        return self._checkpoint_sha256

    def load(self) -> bool:
        """Attempt to load checkpoint and eval transforms without crashing on failure."""
        if not self.research_mode_enabled:
            self._load_error_code = "research_mode_disabled"
            self._load_error_message = "Research mode is disabled."
            return False

        if not self.checkpoint_path.exists():
            self._load_error_code = "checkpoint_not_found"
            self._load_error_message = (
                f"Local checkpoint not found at {self.checkpoint_path}."
            )
            return False

        if not self.preprocessing_config_path.exists():
            self._load_error_code = "preprocessing_config_not_found"
            self._load_error_message = (
                f"Preprocessing config not found at {self.preprocessing_config_path}."
            )
            return False

        try:
            from aurora.data.config import load_preprocessing_config
            from aurora.data.transforms import build_eval_transforms
            from aurora.models.inference import load_checkpoint_for_inference

            pre_cfg = load_preprocessing_config(self.preprocessing_config_path)
            transform = build_eval_transforms(pre_cfg)
            model, class_to_idx, metadata = load_checkpoint_for_inference(
                self.checkpoint_path,
                device=self.device,
                expected_sha256=self.expected_sha256,
            )
            self._model = model
            self._idx_to_class = {idx: name for name, idx in class_to_idx.items()}
            self._transform = transform
            self._architecture = str(metadata.get("architecture") or "") or None
            self._checkpoint_sha256 = str(metadata.get("sha256") or "") or None
            self._model_version = (
                str(metadata.get("model_version") or metadata.get("experiment_name") or self.checkpoint_path.name)
            )
            self._load_error_code = None
            self._load_error_message = None
            return True
        except Exception as exc:  # noqa: BLE001 - fail closed on inference failure
            self._model = None
            self._idx_to_class = {}
            self._transform = None
            self._architecture = None
            self._model_version = None
            self._checkpoint_sha256 = None
            self._load_error_code = "checkpoint_load_failed"
            self._load_error_message = f"Failed to load model/config: {type(exc).__name__}"
            return False

    def predict(self, image: Image.Image, quality_status: str) -> DiseaseScreeningResult:
        """Run experimental disease inference only when research mode and ACCEPT gate hold."""
        if not self.research_mode_enabled:
            return DiseaseScreeningResult(
                status="skipped",
                error_code="research_mode_disabled",
                error_message="Experimental disease inference is disabled.",
            )

        if quality_status != "ACCEPT":
            return DiseaseScreeningResult(
                status="skipped",
                error_code="quality_gate_not_accepted",
                error_message=(
                    f"Quality gate status '{quality_status}' does not permit inference."
                ),
            )

        if not self.is_loaded or self._transform is None:
            return DiseaseScreeningResult(
                status="unavailable",
                error_code=self._load_error_code or "model_not_loaded",
                error_message=self._load_error_message or "Disease model is not loaded.",
            )

        try:
            from aurora.models.inference import predict_batch

            tensor = self._transform(image).unsqueeze(0)
            pred = predict_batch(
                self._model,
                tensor,
                self._idx_to_class,
                device=self.device,
            )[0]
            return DiseaseScreeningResult(
                status="completed",
                predicted_class=str(pred["predicted_class"]),
                confidence=float(pred["confidence"]),
                probabilities={str(k): float(v) for k, v in pred["probabilities"].items()},
                architecture=self._architecture,
                model_version=self._model_version,
                checkpoint_sha256=self._checkpoint_sha256,
                experimental_research_only=True,
                clinically_validated=False,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on inference failure  # noqa: BLE001 - fail closed on load failure
            return DiseaseScreeningResult(
                status="error",
                error_code="inference_failed",
                error_message=f"Inference error: {type(exc).__name__}",
                experimental_research_only=True,
                clinically_validated=False,
            )
