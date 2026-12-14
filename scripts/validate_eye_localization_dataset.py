#!/usr/bin/env python3
"""Validate AURORA eye localization v1 manifest & generate readiness reports."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MAX_FILE_BYTES = 10_000_000
MAX_IMAGE_PIXELS = 16_000_000
DHASH_THRESHOLD = 3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

VALID_EYE_PRESENT = {"yes", "no", "unknown"}
VALID_MODALITIES = {
    "smartphone_external_eye",
    "other_external_eye",
    "full_face",
    "non_eye_photo",
    "unsupported_imaging",
    "unknown",
}
VALID_SPLITS = {"unassigned", "train", "validation", "internal_test", "external_test"}
VALID_YNU = {"yes", "no", "unknown"}
VALID_VISIBILITY = {"adequate", "inadequate", "unknown"}
VALID_ELIGIBILITY = {"usable", "unusable", "uncertain"}

REQUIRED_FIELDS = {
    "schema_version",
    "image_id",
    "source_id",
    "source_url",
    "license_id",
    "sha256",
    "patient_group",
    "duplicate_group",
    "parent_image_id",
    "synthetic",
    "synthetic_method",
    "capture_modality",
    "device_group",
    "width",
    "height",
    "eye_present",
    "eye_bbox_xyxy",
    "visibility",
    "quality_grade",
    "blur_type",
    "exposure_issue",
    "glare",
    "obstruction",
    "partial_crop",
    "eye_closed",
    "eligibility",
    "eligibility_task",
    "annotation_method",
    "annotation_guideline_version",
    "reviewer_role",
    "reviewer_agreement",
    "split",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_pair(img: Image.Image) -> tuple[int, int]:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    m_arr = arr[:, ::-1]
    m_bits = (m_arr[:, 1:] > m_arr[:, :-1]).flatten()
    return (
        int(sum((1 << i) for i, b in enumerate(bits) if b)),
        int(sum((1 << i) for i, b in enumerate(m_bits) if b)),
    )


def validate_record_schema(obj: dict[str, Any], line_no: int) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_FIELDS - set(obj.keys())
    if missing:
        errors.append(f"line {line_no}: missing fields {sorted(missing)}")
        return errors

    if obj["schema_version"] != 1:
        errors.append(f"line {line_no}: schema_version != 1")

    image_id = obj["image_id"]
    if (
        not isinstance(image_id, str)
        or not image_id
        or any(c in image_id for c in ("/", "\\", ":"))
        or Path(image_id).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
    ):
        errors.append(f"line {line_no}: invalid flat image_id {image_id!r}")

    src_url = obj["source_url"]
    if not isinstance(src_url, str) or ("://" not in src_url and not src_url.startswith("urn:")):
        errors.append(f"line {line_no}: invalid source_url {src_url!r}")

    if not isinstance(obj["sha256"], str) or not HEX64_RE.match(obj["sha256"]):
        errors.append(f"line {line_no}: invalid sha256 {obj['sha256']!r}")

    w, h = obj["width"], obj["height"]
    if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
        errors.append(f"line {line_no}: invalid dims {w}x{h}")

    ep = obj["eye_present"]
    if ep not in VALID_EYE_PRESENT:
        errors.append(f"line {line_no}: invalid eye_present {ep!r}")

    bbox = obj["eye_bbox_xyxy"]
    if ep != "yes" and bbox is not None:
        errors.append(f"line {line_no}: eye_bbox_xyxy must be null when eye_present != 'yes'")
    elif bbox is not None and (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or not all(isinstance(v, int) for v in bbox)
        or not (0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h)
    ):
        errors.append(f"line {line_no}: invalid eye_bbox_xyxy {bbox!r} for {w}x{h}")

    mod = obj["capture_modality"]
    if mod not in VALID_MODALITIES:
        errors.append(f"line {line_no}: invalid capture_modality {mod!r}")
    if mod == "non_eye_photo" and ep == "yes":
        errors.append(f"line {line_no}: non_eye_photo cannot have eye_present == 'yes'")

    vis = obj["visibility"]
    if vis not in VALID_VISIBILITY:
        errors.append(f"line {line_no}: invalid visibility {vis!r}")
    if ep != "yes" and vis != "unknown":
        errors.append(f"line {line_no}: visibility must be 'unknown' when eye_present != 'yes'")
    if obj["eligibility"] == "usable" and vis != "adequate":
        errors.append(f"line {line_no}: usable record must have visibility == 'adequate'")

    ec = obj["eye_closed"]
    if ec not in VALID_YNU:
        errors.append(f"line {line_no}: invalid eye_closed {ec!r}")
    if ep != "yes" and ec != "unknown":
        errors.append(f"line {line_no}: eye_closed must be 'unknown' when eye_present != 'yes'")

    if obj["eligibility"] not in VALID_ELIGIBILITY:
        errors.append(f"line {line_no}: invalid eligibility {obj['eligibility']!r}")
    if obj["split"] not in VALID_SPLITS:
        errors.append(f"line {line_no}: invalid split {obj['split']!r}")

    return errors


def validate_dataset(
    jsonl_path: Path,
    images_dir: Path,
    report_dir: Path | None = None,
    verify_pixels: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    seen_ids_lower: set[str] = set()
    pg_splits: dict[str, set[str]] = collections.defaultdict(set)
    dg_splits: dict[str, set[str]] = collections.defaultdict(set)
    sha_splits: dict[str, set[str]] = collections.defaultdict(set)

    counts = {
        "total_records": 0,
        "by_split": collections.Counter(),
        "by_source": collections.Counter(),
        "by_eye_present": collections.Counter(),
        "by_has_bbox": collections.Counter(),
        "by_modality": collections.Counter(),
        "by_eye_closed": collections.Counter(),
        "by_license": collections.Counter(),
    }

    dhash_entries: list[tuple[str, int, int]] = []  # (split, dhash, mirror_dhash)
    rows_for_review: list[dict[str, Any]] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            counts["total_records"] += 1

            rec_errs = validate_record_schema(obj, line_no)
            errors.extend(rec_errs)

            img_id = str(obj.get("image_id", ""))
            low = img_id.lower()
            if low in seen_ids_lower:
                errors.append(f"line {line_no}: duplicate case-insensitive image_id {img_id!r}")
            seen_ids_lower.add(low)

            sp = obj.get("split", "unknown")
            if obj.get("patient_group"):
                pg_splits[obj["patient_group"]].add(sp)
            if obj.get("duplicate_group"):
                dg_splits[obj["duplicate_group"]].add(sp)
            if obj.get("sha256"):
                sha_splits[obj["sha256"]].add(sp)

            img_path = images_dir / img_id
            if not img_path.exists():
                errors.append(f"line {line_no}: missing image file {img_path}")
            elif verify_pixels:
                if img_path.stat().st_size > MAX_FILE_BYTES:
                    errors.append(f"line {line_no}: file exceeds {MAX_FILE_BYTES} bytes")
                actual_sha = sha256_file(img_path)
                if actual_sha != obj.get("sha256"):
                    errors.append(f"line {line_no}: sha256 mismatch on disk for {img_id}")
                with Image.open(img_path) as im:
                    oriented = ImageOps.exif_transpose(im)
                    if oriented.size != (obj["width"], obj["height"]):
                        errors.append(
                            f"line {line_no}: dims mismatch {oriented.size} != {(obj['width'], obj['height'])}"
                        )
                    dh, mdh = dhash_pair(oriented)
                    dhash_entries.append((sp, dh, mdh))

            counts["by_split"][sp] += 1
            counts["by_source"][obj["source_id"]] += 1
            counts["by_eye_present"][obj["eye_present"]] += 1
            counts["by_has_bbox"][str(obj["eye_bbox_xyxy"] is not None)] += 1
            counts["by_modality"][obj["capture_modality"]] += 1
            counts["by_eye_closed"][obj["eye_closed"]] += 1
            counts["by_license"][obj["license_id"]] += 1
            rows_for_review.append(obj)

    cross_split_pg = sum(1 for s in pg_splits.values() if len(s) > 1)
    cross_split_dg = sum(1 for s in dg_splits.values() if len(s) > 1)
    cross_split_sha = sum(1 for s in sha_splits.values() if len(s) > 1)
    if cross_split_pg:
        errors.append(f"cross-split patient_group leaks: {cross_split_pg}")
    if cross_split_dg:
        errors.append(f"cross-split duplicate_group leaks: {cross_split_dg}")
    if cross_split_sha:
        errors.append(f"cross-split sha256 leaks: {cross_split_sha}")

    # Cross-split perceptual dHash <= 3 check using 16-bit 4-band index
    cross_split_dhash = 0
    if dhash_entries:
        buckets: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for i, (_, dh, _) in enumerate(dhash_entries):
            for band in range(4):
                buckets[(band, (dh >> (band * 16)) & 0xFFFF)].append(i)
        for i, (spi, dhi, mdhi) in enumerate(dhash_entries):
            cands: set[int] = set()
            for hv in (dhi, mdhi):
                for band in range(4):
                    cands.update(buckets.get((band, (hv >> (band * 16)) & 0xFFFF), ()))
            for j in cands:
                if j <= i:
                    continue
                spj, dhj, mdhj = dhash_entries[j]
                if spi == spj:
                    continue
                if (dhi ^ dhj).bit_count() <= DHASH_THRESHOLD or (dhi ^ mdhj).bit_count() <= DHASH_THRESHOLD:
                    cross_split_dhash += 1
    if cross_split_dhash:
        errors.append(f"cross-split perceptual dHash<={DHASH_THRESHOLD} pairs: {cross_split_dhash}")

    summary = {
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "sample_errors": errors[:20],
        "cross_split_leaks": {
            "patient_group": cross_split_pg,
            "duplicate_group": cross_split_dg,
            "sha256": cross_split_sha,
            "dhash_le_3": cross_split_dhash,
        },
        "counts": {k: dict(v) if isinstance(v, collections.Counter) else v for k, v in counts.items()},
    }

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Generate technical review packages (metadata CSVs, no raw images committed)
        rev_dir = report_dir / "review_packages"
        rev_dir.mkdir(parents=True, exist_ok=True)
        strata = {
            "bbox_spotcheck_sample.csv": [r for r in rows_for_review if r["eye_bbox_xyxy"] is not None][:50],
            "full_face_controls_sample.csv": [r for r in rows_for_review if r["capture_modality"] == "full_face"][:50],
            "closed_eyes_sample.csv": [r for r in rows_for_review if r["eye_closed"] == "yes"][:50],
            "non_eye_negatives_sample.csv": [r for r in rows_for_review if r["capture_modality"] == "non_eye_photo"][:50],
        }
        cols = [
            "image_id",
            "source_id",
            "split",
            "capture_modality",
            "eye_present",
            "eye_bbox_xyxy",
            "eye_closed",
            "width",
            "height",
            "license_id",
        ]
        for fname, subset in strata.items():
            with (rev_dir / fname).open("w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(cols)
                for r in subset:
                    w.writerow([r[c] for c in cols])

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path("data/localization_prepared/v1/annotations.jsonl"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/localization_prepared/v1/images"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/localization_v1"))
    parser.add_argument("--skip-pixel-verify", action="store_true")
    args = parser.parse_args()

    summary = validate_dataset(
        jsonl_path=args.jsonl,
        images_dir=args.images_dir,
        report_dir=args.report_dir,
        verify_pixels=not args.skip_pixel_verify,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
