"""Audit annotated research data and optionally run the bounded detector pilot."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small

from aurora.quality.detector.data import (
    EyeDetectionDataset,
    load_records,
    validate_hard_negative_ids,
)
from aurora.quality.detector.inference import save_checkpoint
from aurora.quality.detector.model import DetectorConfig, EyeLocalizationModel
from aurora.quality.detector.readiness import audit_dataset
from aurora.quality.detector.training import TrainingConfig, fit


def validate_schema(manifest, manifest_schema):
    from jsonschema import Draft202012Validator, FormatChecker

    schema = json.loads(manifest_schema.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    with manifest.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                errors = validator.iter_errors(json.loads(line))
                error = next(errors, None)
                if error is not None:
                    field = ".".join(map(str, error.absolute_path))
                    raise ValueError(f"Annotation line {line_number}, field {field}: {error.message}")


def load_features(model, path, digest):
    # Consume exactly the verified bytes and disable arbitrary pickle globals.
    limit = 24 * 1024 * 1024
    with path.open("rb") as file:
        payload = file.read(limit + 1)
    if len(payload) > limit or sha256(payload).hexdigest() != digest.lower():
        raise ValueError("Pretrained artifact checksum or size is invalid")
    source = mobilenet_v3_small(weights=None)
    state = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    source.load_state_dict(state, strict=True)
    if any(not tensor.isfinite().all() for tensor in source.state_dict().values()):
        raise ValueError("Pretrained artifact contains non-finite tensors")
    model.features.load_state_dict(source.features.state_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("docs/IMAGE_QUALITY_ANNOTATION.schema.json"))
    parser.add_argument("--execution", choices=("local", "cloud"), default="local")
    parser.add_argument("--checkpoint", type=Path, help="Supply only for an approved training run")
    parser.add_argument("--approved-manifest-sha256", help="Reviewed manifest checksum from the audit")
    parser.add_argument("--features", type=Path, help="Optional rights-reviewed TorchVision state dict")
    parser.add_argument("--features-sha256")
    parser.add_argument("--experiment-id", default="round4-eye-detector-pilot")
    parser.add_argument("--model-version", default="eye-detector-research-v2")
    parser.add_argument("--hard-negatives", type=Path, help="Reviewed JSON array of non-eye image IDs")
    parser.add_argument("--hard-negative-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--presence-positive-weight", type=float, default=1.0)
    parser.add_argument("--localization-positive-weight", type=float, default=1.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if bool(args.features) != bool(args.features_sha256):
        parser.error("Supply both a pretrained artifact and its approved SHA-256")
    try:
        validate_schema(args.manifest, args.schema)
        registry = json.loads(args.sources.read_text(encoding="utf-8"))
        report, selected = audit_dataset(args.manifest, args.images, registry, execution=args.execution)
        hard_ids = [] if args.hard_negatives is None else json.loads(args.hard_negatives.read_text())
        if not isinstance(hard_ids, list) or any(not isinstance(value, str) for value in hard_ids):
            raise ValueError("Hard negatives must be a JSON array of reviewed image IDs")
        if len(hard_ids) != len(set(hard_ids)) or not 1 <= args.hard_negative_weight <= 4:
            raise ValueError("Use unique hard-negative IDs and a weight between one and four")
        if hard_ids:
            records = load_records(args.manifest)
            controls = validate_hard_negative_ids(records, hard_ids)
            report["hard_negative_ids_sha256"] = sha256(args.hard_negatives.read_bytes()).hexdigest()
            report["hard_negatives_by_split"] = {
                split: sum(row.split == split and row.image_id in controls for row in records)
                for split in sorted({row.split for row in records})
            }
        if args.checkpoint:
            if args.checkpoint.exists():
                raise ValueError("Use a fresh checkpoint path for a new feasibility run")
            if not report["minimum_coverage_met"] or report["manifest_sha256"] != args.approved_manifest_sha256:
                raise ValueError(f"Approved manifest and minimum coverage required. {report['blockers']}")
            torch.manual_seed(args.seed)
            torch.set_num_threads(1)
            model = EyeLocalizationModel(DetectorConfig(imagenet_normalization=bool(args.features)))
            if args.features:
                load_features(model, args.features, args.features_sha256)
            batches = []
            for split in ("train", "validation"):
                dataset = EyeDetectionDataset(
                    args.manifest, args.images, split=split, hard_negative_ids=hard_ids,
                )
                subset = Subset(dataset, selected[split])
                generator = torch.Generator().manual_seed(args.seed)
                weights = [
                    args.hard_negative_weight if dataset.records[index].image_id in hard_ids else 1
                    for index in subset.indices
                ]
                sampler = (
                    WeightedRandomSampler(weights, len(weights), generator=generator)
                    if split == "train" and any(weight > 1 for weight in weights) else None
                )
                batches.append(DataLoader(
                    subset, batch_size=8, shuffle=split == "train" and sampler is None,
                    sampler=sampler, generator=generator,
                ))
            config = TrainingConfig(
                epochs=args.epochs, max_seconds=args.seconds, device=args.device,
                learning_rate=args.learning_rate, freeze_features=bool(args.features),
                max_train_batches=512, max_validation_batches=512,
                presence_positive_weight=args.presence_positive_weight,
                localization_positive_weight=args.localization_positive_weight,
            )
            if len(batches[1]) > config.max_validation_batches:
                raise ValueError("Validation exceeds the full-pass budget for this feasibility runner")
            digests = []

            def checkpoint_best(best_model, validation):
                digests.append(save_checkpoint(
                    args.checkpoint, best_model, data_kind="reviewed_research", provenance={
                        "experiment_id": args.experiment_id,
                        "model_version": args.model_version,
                        "dataset_manifest_sha256": report["manifest_sha256"],
                        "training_config": asdict(config),
                        "hard_negative_ids_sha256": report.get("hard_negative_ids_sha256"),
                        "initialization_sha256": args.features_sha256,
                        "evaluation_evidence": {"scope": "authentic_grouped_validation", **validation},
                    },
                ))

            history = fit(model, *batches, config, on_best=checkpoint_best)
            report["optimization"] = {
                "seed": args.seed, "device": args.device, "features_sha256": args.features_sha256,
                "history": history, "checkpoint_sha256": digests[-1],
            }
    except (OSError, ImportError, ValueError, RuntimeError, TimeoutError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
