"""Evaluate a frozen, independently approved detector on an untouched grouped holdout."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from run_eye_detector_pilot import validate_schema
from torch.utils.data import DataLoader, Subset

from aurora.quality.artifacts import ResearchApproval
from aurora.quality.detector.data import EyeDetectionDataset
from aurora.quality.detector.inference import load_research_model
from aurora.quality.detector.readiness import audit_dataset
from aurora.quality.detector.training import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "images", "sources", "checkpoint", "approval"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--frozen-manifest-sha256", required=True)
    parser.add_argument("--split", required=True, choices=("internal_test", "external_test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Use a fresh output path to preserve prior evaluations")
        validate_schema(args.manifest, Path("docs/IMAGE_QUALITY_ANNOTATION.schema.json"))
        source_registry = json.loads(args.sources.read_text())
        report, indices = audit_dataset(args.manifest, args.images, source_registry)
        if report["manifest_sha256"] != args.frozen_manifest_sha256:
            raise ValueError("Manifest differs from the frozen run")
        retained = indices.get(args.split, [])
        if not retained:
            raise ValueError("No independently reviewable authentic holdout rows")
        hard = [] if args.hard_negatives is None else json.loads(args.hard_negatives.read_text())
        if not isinstance(hard, list) or any(not isinstance(item, str) for item in hard):
            raise ValueError("Hard negatives must be a JSON list of reviewed image IDs")
        approval = ResearchApproval(**json.loads(args.approval.read_text()))
        model, artifact, provenance = load_research_model(
            args.checkpoint, expected_sha256=args.checkpoint_sha256, approval=approval,
        )
        if provenance["dataset_manifest_sha256"] != report["manifest_sha256"]:
            raise ValueError("Holdout must belong to the same grouped manifest frozen at training")
        dataset = EyeDetectionDataset(
            args.manifest, args.images, split=args.split,
            image_size=model.config.image_size, hard_negative_ids=hard,
        )
        counts = report["splits"][args.split]["coverage"]
        if args.split == "external_test" and not counts.get("phone_box"):
            raise ValueError("External holdout requires reviewed smartphone eye boxes")
        if not counts.get("negative") or not (counts.get("phone_box") or counts.get("other_box")):
            raise ValueError("Holdout must include reviewed non-eye negatives and reference boxes")
        loader = DataLoader(Subset(dataset, retained), batch_size=8, shuffle=False)
        torch.set_num_threads(1)
        evidence = {
            "split": args.split, "manifest_sha256": report["manifest_sha256"],
            "checkpoint": artifact, "frozen_detector_config": asdict(model.config),
            "coverage": counts, "metrics": evaluate(model, loader, failure_limit=12),
        }
        encoded = json.dumps(evidence, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as file:
            file.write(encoded)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
