"""Configuration dataclasses and YAML loader for AURORA model training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TRAINING_CONFIG_PATH = Path("configs/training_config.yaml")


@dataclass(frozen=True)
class ExperimentConfig:
    """Experiment tracking and upstream config references."""

    name: str = "aurora_mobilenet_v3_large_baseline"
    dataset_config: Path = Path("configs/dataset_config.yaml")
    preprocessing_config: Path = Path("configs/preprocessing_config.yaml")
    dataset_metadata: Path = Path("data/processed/metadata/split_summary.json")
    dataset_version: str = "odir_excluded_eye_diseases_clean_v1"
    experiments_dir: Path = Path("experiments")


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture and transfer learning configuration."""

    architecture: str = "mobilenet_v3_large"
    pretrained: bool = True
    freeze_backbone: bool = True
    num_classes: int = 5
    class_names: tuple[str, ...] = (
        "Cataract",
        "Conjunctivitis",
        "Eyelid",
        "Normal",
        "Uveitis",
    )
    dropout: float = 0.2


@dataclass(frozen=True)
class SchedulerConfig:
    """Learning rate scheduler parameters."""

    name: str = "CosineAnnealingLR"
    t_max: int = 2
    eta_min: float = 1e-5
    factor: float = 0.5
    patience: int = 1


@dataclass(frozen=True)
class LossConfig:
    """Loss function settings."""

    name: str = "CrossEntropyLoss"
    label_smoothing: float = 0.0


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Early stopping settings."""

    enabled: bool = True
    monitor: str = "val_loss"
    patience: int = 3
    min_delta: float = 1e-4


@dataclass(frozen=True)
class TrainingHyperparamsConfig:
    """Core optimization and runtime training settings."""

    epochs: int = 2
    batch_size: int = 32
    num_workers: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "AdamW"
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    random_seed: int = 42
    deterministic: bool = True
    device: str = "auto"
    logging_frequency: int = 10
    resume_from: Path | None = None


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoint and exported model file locations."""

    checkpoint_dir: Path = Path("models/checkpoints")
    trained_dir: Path = Path("models/trained")
    best_filename: str = "best_model.pt"
    last_filename: str = "last_model.pt"
    export_filename: str = "aurora_mobilenet_v3_large_baseline.pt"


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation output locations."""

    reports_dir: Path = Path("reports/model")
    eval_split: str = "test"


@dataclass(frozen=True)
class TrainingConfig:
    """Top-level training configuration bundle."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingHyperparamsConfig = field(default_factory=TrainingHyperparamsConfig)
    checkpoints: CheckpointConfig = field(default_factory=CheckpointConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def load_training_config(
    config_path: Path | str = DEFAULT_TRAINING_CONFIG_PATH,
) -> TrainingConfig:
    """Load and validate ``TrainingConfig`` from a relative YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    exp = raw.get("experiment", {})
    mod = raw.get("model", {})
    trn = raw.get("training", {})
    sch = trn.get("scheduler", {})
    lss = trn.get("loss", {})
    es = trn.get("early_stopping", {})
    ckpt = raw.get("checkpoints", {})
    evl = raw.get("evaluation", {})

    resume_raw = trn.get("resume_from")
    resume_path = Path(resume_raw) if resume_raw else None

    return TrainingConfig(
        experiment=ExperimentConfig(
            name=str(exp.get("name", "aurora_mobilenet_v3_large_baseline")),
            dataset_config=Path(exp.get("dataset_config", "configs/dataset_config.yaml")),
            preprocessing_config=Path(
                exp.get("preprocessing_config", "configs/preprocessing_config.yaml")
            ),
            dataset_metadata=Path(
                exp.get("dataset_metadata", "data/processed/metadata/split_summary.json")
            ),
            dataset_version=str(exp.get("dataset_version", "odir_excluded_eye_diseases_clean_v1")),
            experiments_dir=Path(exp.get("experiments_dir", "experiments")),
        ),
        model=ModelConfig(
            architecture=str(mod.get("architecture", "mobilenet_v3_large")),
            pretrained=bool(mod.get("pretrained", True)),
            freeze_backbone=bool(mod.get("freeze_backbone", True)),
            num_classes=int(mod.get("num_classes", 5)),
            class_names=tuple(
                str(c)
                for c in mod.get(
                    "class_names",
                    ["Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis"],
                )
            ),
            dropout=float(mod.get("dropout", 0.2)),
        ),
        training=TrainingHyperparamsConfig(
            epochs=int(trn.get("epochs", 2)),
            batch_size=int(trn.get("batch_size", 32)),
            num_workers=int(trn.get("num_workers", 0)),
            learning_rate=float(trn.get("learning_rate", 1e-3)),
            weight_decay=float(trn.get("weight_decay", 1e-4)),
            optimizer=str(trn.get("optimizer", "AdamW")),
            scheduler=SchedulerConfig(
                name=str(sch.get("name", "CosineAnnealingLR")),
                t_max=int(sch.get("t_max", trn.get("epochs", 2))),
                eta_min=float(sch.get("eta_min", 1e-5)),
                factor=float(sch.get("factor", 0.5)),
                patience=int(sch.get("patience", 1)),
            ),
            loss=LossConfig(
                name=str(lss.get("name", "CrossEntropyLoss")),
                label_smoothing=float(lss.get("label_smoothing", 0.0)),
            ),
            early_stopping=EarlyStoppingConfig(
                enabled=bool(es.get("enabled", True)),
                monitor=str(es.get("monitor", "val_loss")),
                patience=int(es.get("patience", 3)),
                min_delta=float(es.get("min_delta", 1e-4)),
            ),
            random_seed=int(trn.get("random_seed", 42)),
            deterministic=bool(trn.get("deterministic", True)),
            device=str(trn.get("device", "auto")),
            logging_frequency=int(trn.get("logging_frequency", 10)),
            resume_from=resume_path,
        ),
        checkpoints=CheckpointConfig(
            checkpoint_dir=Path(ckpt.get("checkpoint_dir", "models/checkpoints")),
            trained_dir=Path(ckpt.get("trained_dir", "models/trained")),
            best_filename=str(ckpt.get("best_filename", "best_model.pt")),
            last_filename=str(ckpt.get("last_filename", "last_model.pt")),
            export_filename=str(
                ckpt.get("export_filename", "aurora_mobilenet_v3_large_baseline.pt")
            ),
        ),
        evaluation=EvaluationConfig(
            reports_dir=Path(evl.get("reports_dir", "reports/model")),
            eval_split=str(evl.get("eval_split", "test")),
        ),
    )
