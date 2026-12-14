"""Bind human review evidence to the existing v1 detector manifest."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image

from .data import EyeDetectionDataset, _unique_json_object, load_records
from .readiness import _documented_permission

_TARGETS = {"yes", "no", "unknown"}
_PROTOCOLS = {"smartphone_rgb", "other_external_rgb"}


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _review_error(record, review):
    """Return the first field that needs correction, or None."""
    if not isinstance(review, dict):
        return "review record must be an object"
    if review.get("image_sha256") != record.sha256:
        return "image_sha256 differs from annotation bytes"
    if record.annotation_method not in {"manual", "mixed"}:
        return "annotation_method must be manual or mixed after human confirmation"
    if not _text(review.get("review_reference")):
        return "review_reference must identify the retained human review evidence"
    reviewer_ids = review.get("reviewer_ids")
    if (
        not isinstance(reviewer_ids, list) or not reviewer_ids
        or any(not _text(item) for item in reviewer_ids)
        or len(set(reviewer_ids)) != len(reviewer_ids)
    ):
        return "reviewer_ids must contain distinct pseudonymous human reviewer IDs"
    agreement = record.reviewer_agreement
    if agreement not in {"single_review", "agreed", "adjudicated"}:
        return "reviewer_agreement is unresolved; adjudicate or leave the row out"
    if review.get("decision") != agreement:
        return "decision does not match reviewer_agreement"
    adjudicator = review.get("adjudicator_id")
    if agreement == "single_review":
        if record.split != "train" or len(reviewer_ids) != 1 or adjudicator is not None:
            return "single_review is allowed only for training with one reviewer"
    elif len(reviewer_ids) < 2:
        return "agreed or adjudicated labels require two distinct initial reviewers"
    if agreement == "adjudicated":
        if not _text(adjudicator) or adjudicator in reviewer_ids:
            return "adjudicator_id must identify a reviewer independent of the initial reviewers"
    elif adjudicator is not None:
        return "adjudicator_id is only valid for an adjudicated record"
    protocol = review.get("capture_protocol")
    if not isinstance(protocol, str) or protocol not in _PROTOCOLS:
        return "capture_protocol must document authentic external RGB or smartphone RGB"
    if record.split != "train" and protocol != "smartphone_rgb":
        return "primary validation and holdout require smartphone_rgb capture provenance"
    if not _text(review.get("capture_cohort")):
        return "capture_cohort must identify a matched acquisition protocol"
    if record.capture_modality not in {
        "smartphone_external_eye", "other_external_eye", "full_face", "non_eye_photo",
    }:
        return "capture_modality is unknown or outside the external RGB task"
    if record.capture_modality == "smartphone_external_eye" and protocol != "smartphone_rgb":
        return "smartphone_external_eye requires smartphone_rgb provenance"
    if record.capture_modality == "other_external_eye" and protocol == "smartphone_rgb":
        return "correct smartphone eye rows to smartphone_external_eye in the manifest"
    target = review.get("localizable")
    if not isinstance(target, str) or target not in _TARGETS:
        return "localizable must be yes, no, or unknown"
    if record.eye_present == "unknown":
        if target != "unknown":
            return "unknown eye presence requires unknown localizability"
    elif record.eye_present == "no":
        if record.capture_modality != "non_eye_photo" or target != "no":
            return "a confirmed non-eye requires non_eye_photo and localizable=no"
    elif record.capture_modality == "full_face":
        if record.eye_bbox_xyxy is not None or target != "no":
            return "full-face controls require a null box and localizable=no"
    elif (record.eye_bbox_xyxy is not None) != (target == "yes"):
        return "localizable=yes requires a corrected box and other targets require a null box"
    if record.duplicate_group is None or (
        record.eye_present != "no" and record.patient_group is None
    ):
        return "record the checked duplicate family and, for eyes, subject or recording group"
    return None


def _coverage_blockers(split, counts, cohorts):
    blockers = []
    if not counts["phone_box"]:
        blockers.append(f"{split}: add human-reviewed smartphone boxes")
    if not counts["negative"]:
        blockers.append(f"{split}: add explicitly reviewed non-eye negatives")
    if not counts["face_control"]:
        blockers.append(f"{split}: add presence-positive full-face controls with no target")
    paired = sorted(name for name, targets in cohorts.items() if {"phone_box", "negative"} <= targets)
    if not paired:
        blockers.append(f"{split}: add smartphone positives and negatives from a matched capture cohort")
    unmatched = sorted(name for name, targets in cohorts.items()
                       if targets.intersection({"phone_box", "negative"}) and name not in paired)
    if split != "train" and unmatched:
        blockers.append(f"{split}: add the missing review class or hold unmatched cohorts {unmatched}")
    return blockers, paired


def audit_human_review(manifest, image_root, sources_path, reviews_path, *,
                       splits=("train", "validation"), execution="local"):
    """Return audit evidence, approved row indices and explicit localizability targets."""
    if execution not in {"local", "cloud"}:
        raise ValueError("Local or cloud execution scope is required")
    manifest_sha = sha256(Path(manifest).read_bytes()).hexdigest()
    sources_bytes = Path(sources_path).read_bytes()
    sources_sha = sha256(sources_bytes).hexdigest()
    registry = json.loads(sources_bytes, object_pairs_hook=_unique_json_object)
    if not isinstance(registry, dict):
        raise TypeError("Source registry must be keyed by source_id")
    review_bytes = Path(reviews_path).read_bytes()
    reviews = json.loads(review_bytes, object_pairs_hook=_unique_json_object)
    if not isinstance(reviews, dict) or type(reviews.get("schema_version")) is not int or reviews["schema_version"] != 1:
        raise ValueError("Expected human review schema_version 1")
    if reviews.get("manifest_sha256") != manifest_sha or reviews.get("source_registry_sha256") != sources_sha:
        raise ValueError("Review release must pin the exact annotation manifest and source registry hashes")
    if not _text(reviews.get("group_audit_reference")):
        raise ValueError("Add the verified subject, recording and near-duplicate split audit reference")
    attested = reviews.get("records")
    if not isinstance(attested, dict):
        raise TypeError("Review release records must be keyed by v1 image_id")
    records = load_records(manifest)
    unknown = set(attested) - {record.image_id for record in records}
    if unknown:
        raise ValueError(f"Review record image_id is absent from the manifest: {min(unknown)}")
    report = {
        "manifest_sha256": manifest_sha,
        "source_registry_sha256": sources_sha,
        "review_sha256": sha256(review_bytes).hexdigest(),
        "group_audit_reference": reviews["group_audit_reference"],
        "splits": {}, "blockers": [], "rejected_examples": [], "reason_counts": Counter(),
    }
    selected, localizability = {}, {}
    for split in splits:
        rows = [record for record in records if record.split == split]
        dataset = EyeDetectionDataset(manifest, image_root, split=split) if rows else None
        selected[split] = []
        counts = Counter()
        cohorts = defaultdict(set)
        for index, record in enumerate(rows):
            review = attested.get(record.image_id)
            if record.synthetic:
                error = "synthetic row is excluded from authentic pilot"
            elif review is None:
                error = "missing human review record"
            elif not _documented_permission(record, registry, execution):
                error = "source rights or license evidence is absent for this execution scope"
            else:
                error = _review_error(record, review)
                if error is None:
                    try:
                        dataset.read_image(record)
                    except (OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError) as exc:
                        error = f"image bytes, checksum or oriented dimensions invalid ({type(exc).__name__})"
            if error:
                report["reason_counts"][error] += 1
                if len(report["rejected_examples"]) < 12:
                    report["rejected_examples"].append({
                        "image_id": record.image_id, "split": split, "reason": error,
                    })
                continue
            if record.eye_present == "unknown":
                counts["unknown_held"] += 1
                continue
            selected[split].append(index)
            target = review["localizable"]
            localizability[record.image_id] = target
            counts["presence_positive" if record.eye_present == "yes" else "presence_negative"] += 1
            counts[f"localizable_{target}"] += 1
            counts["box_targets"] += record.eye_bbox_xyxy is not None
            category = (
                "negative" if record.eye_present == "no" else
                "face_control" if record.capture_modality == "full_face" else
                "phone_box" if record.eye_bbox_xyxy is not None and review["capture_protocol"] == "smartphone_rgb"
                else "other_eye"
            )
            counts[category] += 1
            if review["capture_protocol"] == "smartphone_rgb":
                cohorts[review["capture_cohort"]].add(category)
        blockers, paired = _coverage_blockers(split, counts, cohorts)
        report["blockers"].extend(blockers)
        report["splits"][split] = {
            "records": len(rows), "eligible": len(selected[split]), "coverage": dict(counts),
            "matched_smartphone_cohorts": paired,
        }
    if sha256(Path(manifest).read_bytes()).hexdigest() != manifest_sha:
        raise ValueError("Manifest changed during review audit")
    report["minimum_coverage_met"] = not report["blockers"]
    return report, selected, localizability
