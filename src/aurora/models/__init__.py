"""AURORA baseline ML models, training, evaluation, and inference package."""

from aurora.models.config import (
    CheckpointConfig,
    EarlyStoppingConfig,
    EvaluationConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    SchedulerConfig,
    TrainingConfig,
    TrainingHyperparamsConfig,
    load_training_config,
)
from aurora.models.evaluator import evaluate_model, save_evaluation_artifacts
from aurora.models.inference import (
    ImageDecodeError,
    decode_image_bounded,
    load_checkpoint_for_inference,
    predict_batch,
    predict_image,
    predict_pil_image,
)
from aurora.models.losses import build_loss
from aurora.models.metrics import compute_classification_metrics
from aurora.models.model import (
    PRIORITY_ARCHITECTURES,
    build_model,
    count_parameters,
    unfreeze_backbone,
)
from aurora.models.trainer import (
    EarlyStopping,
    build_optimizer,
    build_scheduler,
    resolve_device,
    set_deterministic_seed,
    train_baseline,
)

__all__ = [
    "PRIORITY_ARCHITECTURES",
    "CheckpointConfig",
    "EarlyStopping",
    "EarlyStoppingConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "ImageDecodeError",
    "LossConfig",
    "ModelConfig",
    "SchedulerConfig",
    "TrainingConfig",
    "TrainingHyperparamsConfig",
    "build_loss",
    "build_model",
    "build_optimizer",
    "build_scheduler",
    "compute_classification_metrics",
    "count_parameters",
    "decode_image_bounded",
    "evaluate_model",
    "load_checkpoint_for_inference",
    "load_training_config",
    "predict_batch",
    "predict_image",
    "predict_pil_image",
    "resolve_device",
    "save_evaluation_artifacts",
    "set_deterministic_seed",
    "train_baseline",
    "unfreeze_backbone",
]
