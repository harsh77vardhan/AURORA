"""Audit annotated research data and optionally run the bounded detector pilot."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small

from aurora.quality.detector.data import (
    EyeDetectionDataset,
    load_records,
    validate_hard_negative_ids,
)
from aurora.quality.detector.human_review import audit_human_review
from aurora.quality.detector.inference import save_checkpoint
from aurora.quality.detector.model import DetectorConfig, EyeLocalizationModel
from aurora.quality.detector.readiness import audit_dataset
from aurora.quality.detector.training import TrainingConfig, detector_loss, fit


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


def measure_throughput(model, subset, *, device, freeze_features):
    """Time one backward pass on up to eight eligible images without updating parameters."""
    start = perf_counter()
    batch = next(iter(DataLoader(subset, batch_size=8, shuffle=False)))
    load_seconds = perf_counter() - start
    model.to(device).eval()
    if freeze_features:
        model.features.requires_grad_(False)
    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    detector_loss(model(batch["image"]), batch).backward()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    model.zero_grad(set_to_none=True)
    return {"samples": len(batch["image"]), "load_seconds": load_seconds, "step_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, help="Human review release bound to the manifest and registry")
    parser.add_argument("--approved-review-sha256", help="Human-approved review release digest")
    parser.add_argument("--schema", type=Path, default=Path("docs/IMAGE_QUALITY_ANNOTATION.schema.json"))
    parser.add_argument("--execution", choices=("local", "cloud"), default="local")
    parser.add_argument("--checkpoint", type=Path, help="Supply only for an approved training run")
    parser.add_argument("--approved-manifest-sha256", help="Reviewed manifest checksum from the audit")
    parser.add_argument("--features", type=Path, help="Optional rights-reviewed TorchVision state dict")
    parser.add_argument("--features-sha256")
    parser.add_argument("--features-review-reference", help="Independent source and terms review for pretrained weights")
    parser.add_argument("--experiment-id", default="round6-eye-detector-pilot")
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
    if args.features:
        if not args.features_sha256 or not (args.features_review_reference and args.features_review_reference.strip()):
            parser.error("Supply a pretrained artifact SHA-256 and rights-review reference")
    elif args.features_sha256 or args.features_review_reference:
        parser.error("Pretrained approval options require --features")
    try:
        validate_schema(args.manifest, args.schema)
        reviewed_targets = {}
        if args.reviews:
            report, selected, reviewed_targets = audit_human_review(
                args.manifest, args.images, args.sources, args.reviews, execution=args.execution,
            )
        else:
            if args.checkpoint:
                raise ValueError("A pinned human review release is required before detector training")
            registry = json.loads(args.sources.read_text(encoding="utf-8"))
            report, selected = audit_dataset(args.manifest, args.images, registry, execution=args.execution)
            report["candidate_audit_only"] = True
            report["minimum_coverage_met"] = False
            report["blockers"] = ["Supply --reviews with a human review release to qualify supervision"]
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
            if report["review_sha256"] != args.approved_review_sha256:
                raise ValueError("Supply the exact approved human review SHA-256")
            if args.epochs > 5 or args.seconds > 1800:
                raise ValueError("Round 6 first-pilot budget is at most five epochs or 1800 seconds")
            torch.manual_seed(args.seed)
            torch.set_num_threads(1)
            model = EyeLocalizationModel(DetectorConfig(imagenet_normalization=bool(args.features)))
            if args.features:
                load_features(model, args.features, args.features_sha256)
            batches = []
            for split in ("train", "validation"):
                dataset = EyeDetectionDataset(
                    args.manifest, args.images, split=split, hard_negative_ids=hard_ids,
                    reviewed_localizability=reviewed_targets,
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
            if sha256(args.manifest.read_bytes()).hexdigest() != report["manifest_sha256"]:
                raise ValueError("Manifest changed after the audited subset was constructed")
            throughput = measure_throughput(
                model, batches[0].dataset, device=args.device, freeze_features=config.freeze_features,
            )
            digests = []

            def checkpoint_best(best_model, validation):
                digests.append(save_checkpoint(
                    args.checkpoint, best_model, data_kind="reviewed_research", provenance={
                        "experiment_id": args.experiment_id,
                        "model_version": args.model_version,
                        "dataset_manifest_sha256": report["manifest_sha256"],
                        "human_review_sha256": report["review_sha256"],
                        "source_registry_sha256": report["source_registry_sha256"],
                        "training_config": asdict(config),
                        "seed": args.seed,
                        "execution": args.execution,
                        "hard_negative_ids_sha256": report.get("hard_negative_ids_sha256"),
                        "initialization_sha256": args.features_sha256,
                        "initialization_review_reference": args.features_review_reference,
                        "evaluation_evidence": {"scope": "authentic_grouped_validation", **validation},
                    },
                ))

            history = fit(model, *batches, config, on_best=checkpoint_best)
            report["optimization"] = {
                "seed": args.seed, "device": args.device, "features_sha256": args.features_sha256,
                "history": history, "checkpoint_sha256": digests[-1], "throughput": throughput,
            }
    except (OSError, ImportError, ValueError, TypeError, RuntimeError, TimeoutError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
