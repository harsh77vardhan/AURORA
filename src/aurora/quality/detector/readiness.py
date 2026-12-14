"""Audit a delivered dataset before it can enter a detector feasibility run."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from .data import EyeDetectionDataset, load_records


def reviewed_mask_box(mask, *, image_size, foreground_ids):
    """Convert an already oriented and reviewed indexed mask to half-open edges."""
    pixels = np.asarray(mask)
    ids = tuple(foreground_ids)
    if (
        pixels.ndim != 2 or mask.size != image_size or pixels.dtype.kind not in "bui"
        or not ids or any(type(value) is not int or not 1 <= value <= 254 for value in ids)
    ):
        raise ValueError("Provide an aligned indexed mask and reviewed foreground class IDs")
    y, x = np.nonzero(np.isin(pixels, ids))
    if not len(x):
        return None
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def _documented_permission(record, registry, execution):
    source = registry.get(record.source_id)
    if not isinstance(source, dict) or source.get("license_id") != record.license_id:
        return False
    for evidence in ("terms_url", "review_reference"):
        value = source.get(evidence)
        if not isinstance(value, str) or not value.strip():
            return False
    url = urlsplit(source["terms_url"])
    return (
        url.scheme == "https" and bool(url.netloc)
        and source.get("local_research_allowed") is True
        and (execution == "local" or source.get("cloud_processing_allowed") is True)
    )


def audit_dataset(manifest, image_root, registry, *, execution="local"):
    """Validate split relationships and audit files before reporting usable row indices."""
    if execution not in ("local", "cloud") or not isinstance(registry, dict):
        raise ValueError("Provide a source registry and a local or cloud execution scope")
    digest = sha256(Path(manifest).read_bytes()).hexdigest()
    records = load_records(manifest)
    report = {
        "manifest_sha256": digest,
        "execution": execution, "rows": len(records),
        "status_counts": dict.fromkeys(("usable", "excluded", "uncertain", "unavailable"), 0),
        "reason_counts": Counter(),
        "splits": {},
    }
    selected = {}
    for split in sorted({record.split for record in records}):
        counts, designs, groups = Counter(), Counter(), defaultdict(set)
        rows = [record for record in records if record.split == split]
        dataset = EyeDetectionDataset(manifest, image_root, split=split) if (
            split != "unassigned" and Path(image_root).is_dir()
        ) else None
        selected[split] = []
        for index, record in enumerate(rows):
            if split == "unassigned":
                status, reason = "uncertain", "split_unassigned"
            elif record.synthetic:
                status, reason = "excluded", "synthetic_not_authentic"
            elif dataset is None:
                status, reason = "unavailable", "image_root_absent"
            elif not _documented_permission(record, registry, execution):
                status, reason = "uncertain", "permission_evidence_missing"
            elif not (dataset.image_root / record.image_id).exists():
                status, reason = "unavailable", "image_missing"
            else:
                try:
                    dataset.read_image(record)
                except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as error:
                    status, reason = "excluded", f"image_invalid_{type(error).__name__}"
                else:
                    supervised = (
                        record.eye_present == "no" and record.capture_modality == "non_eye_photo"
                    ) or (
                        record.eye_present == "yes" and record.capture_modality == "full_face"
                        and record.eye_bbox_xyxy is None
                    ) or (
                        record.eye_present == "yes" and record.eye_bbox_xyxy is not None
                        and record.capture_modality in {"smartphone_external_eye", "other_external_eye"}
                    )
                    group = record.patient_group
                    if group is None and record.eye_present == "no" and record.duplicate_group:
                        group = f"duplicate:{record.duplicate_group}"
                    if record.reviewer_agreement not in {"agreed", "adjudicated", "single_review"}:
                        status, reason = "uncertain", "review_incomplete"
                    elif not supervised or group is None:
                        status, reason = "uncertain", "target_or_subject_group_missing"
                    else:
                        status, reason = "usable", "reviewed_authentic"
                        selected[split].append(index)
                        category = (
                            "negative" if record.eye_present == "no" else
                            "phone_box" if record.capture_modality == "smartphone_external_eye" else
                            "face_control" if record.capture_modality == "full_face" else "other_box"
                        )
                        groups[category].add(group)
                        designs[category] += 1
                        designs[f"source:{record.source_id}"] += 1
                        for field in ("partial_crop", "obstruction", "eye_closed"):
                            if getattr(record, field) == "yes":
                                designs[field] += 1
            counts[status] += 1
            report["status_counts"][status] += 1
            report["reason_counts"][reason] += 1
        report["splits"][split] = {
            "status_counts": dict(counts), "coverage": dict(designs),
            "subject_groups_by_target": {key: len(values) for key, values in groups.items()},
        }
    report["blockers"] = []
    for split in ("train", "validation"):
        summary = report["splits"].get(split, {})
        by_subject = summary.get("subject_groups_by_target", {})
        for category in ("phone_box", "negative"):
            if by_subject.get(category, 0) < 2:
                report["blockers"].append(f"{split}: fewer than two reviewed subject groups for {category}")
        if not summary.get("coverage", {}).get("face_control"):
            report["blockers"].append(f"{split}: missing reviewed full-face controls")
    if sha256(Path(manifest).read_bytes()).hexdigest() != digest:
        raise ValueError("Manifest changed during the dataset audit")
    report["minimum_coverage_met"] = not report["blockers"]
    return report, selected


def orient_reviewed_box(box, *, original_size, exif_orientation, format_name="xyxy"):
    """Transform a reviewed source box into oriented half-open integer pixel bounds."""
    import math

    width, height = original_size
    if any(type(v) is not int or v < 1 for v in (width, height)):
        raise ValueError("Original raster dimensions must be positive integers")
    if type(exif_orientation) is not int or not 1 <= exif_orientation <= 8:
        raise ValueError("EXIF orientation must be an integer from 1 through 8")
    left, top, right, bottom = box
    if not all(type(value) in (int, float) and math.isfinite(value) for value in box):
        raise ValueError("Bounding-box edges must be finite")
    if format_name == "xywh":
        right, bottom = left + right, top + bottom
    elif format_name != "xyxy":
        raise ValueError("Use xyxy pixel edges or COCO xywh")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Source box lies outside the original raster or is degenerate")

    def orient(x, y):
        return (
            (x, y), (width - x, y), (width - x, height - y), (x, height - y),
            (y, x), (height - y, x), (height - y, width - x), (y, width - x),
        )[exif_orientation - 1]

    xs, ys = zip(*(orient(x, y) for x in (left, right) for y in (top, bottom)), strict=True)
    return math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))
