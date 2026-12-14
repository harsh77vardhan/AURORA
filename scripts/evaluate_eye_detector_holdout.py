"""Evaluate a frozen, independently approved detector on an untouched grouped holdout."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from run_eye_detector_pilot import validate_schema
from torch.utils.data import DataLoader, Subset

from aurora.quality.artifacts import ResearchApproval
from aurora.quality.detector.data import EyeDetectionDataset, load_records, validate_split_groups
from aurora.quality.detector.human_review import audit_human_review
from aurora.quality.detector.inference import load_research_model
from aurora.quality.detector.training import evaluate


def check_frozen_scope(args, report, provenance):
    """Bind internal evaluation to training evidence and check a later external release."""
    if provenance["dataset_manifest_sha256"] == report["manifest_sha256"]:
        if provenance.get("human_review_sha256") != report["review_sha256"]:
            raise ValueError("Holdout review release differs from the one frozen at training")
        if args.development_manifest or args.external_isolation_reference:
            raise ValueError("A jointly frozen holdout does not need separate-package options")
        return
    if args.split != "external_test" or not args.development_manifest or not (
        args.external_isolation_reference and args.external_isolation_reference.strip()
    ):
        raise ValueError("Holdout must belong to the same grouped manifest frozen at training "
                         "or supply separately reviewed external isolation evidence")
    if sha256(args.development_manifest.read_bytes()).hexdigest() != provenance["dataset_manifest_sha256"]:
        raise ValueError("Development manifest differs from the checkpoint training fingerprint")
    development = load_records(args.development_manifest)
    external = load_records(args.manifest)
    if any(record.split != "external_test" for record in external):
        raise ValueError("A separate external package must contain only external_test rows")
    # Renamed files can still collide by patient, duplicate group, or encoded-image digest.
    validate_split_groups((*development, *external))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "images", "sources", "reviews", "checkpoint", "approval"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--frozen-manifest-sha256", required=True)
    parser.add_argument("--split", required=True, choices=("internal_test", "external_test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path)
    parser.add_argument("--development-manifest", type=Path, help="Frozen training manifest for a separate external package")
    parser.add_argument("--external-isolation-reference", help="Reviewed cross-release overlap audit reference")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Use a fresh output path to preserve prior evaluations")
        validate_schema(args.manifest, Path("docs/IMAGE_QUALITY_ANNOTATION.schema.json"))
        report, indices, reviewed_targets = audit_human_review(
            args.manifest, args.images, args.sources, args.reviews, splits=(args.split,),
        )
        if report["manifest_sha256"] != args.frozen_manifest_sha256:
            raise ValueError("Manifest differs from the frozen run")
        if not report["minimum_coverage_met"]:
            raise ValueError(f"Holdout reviewed capture coverage does not pass: {report['blockers']}")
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
        check_frozen_scope(args, report, provenance)
        dataset = EyeDetectionDataset(
            args.manifest, args.images, split=args.split,
            image_size=model.config.image_size, hard_negative_ids=hard,
            reviewed_localizability=reviewed_targets,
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
            "human_review_sha256": report["review_sha256"],
            "development_manifest_sha256": provenance["dataset_manifest_sha256"],
            "external_isolation_reference": args.external_isolation_reference,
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
