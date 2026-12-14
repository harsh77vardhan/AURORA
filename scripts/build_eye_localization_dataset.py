#!/usr/bin/env python3
"""Build AURORA eye localization v1 dataset in Codex's v1 JSONL schema.

Safely extracts pinned archives from data/localization_archives/, combines them
with the materialized aurora_public_v1 corpus (without modifying v1 splits),
filters non-eye negatives to exclude eyewear, runs exact + flip-aware dHash
deduplication, assigns connected patient/duplicate families to single splits,
and writes flat images + annotations.jsonl to data/localization_prepared/v1/.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MAX_FILE_BYTES = 10_000_000
MAX_IMAGE_PIXELS = 16_000_000
DHASH_THRESHOLD = 3
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SOURCE_PRIORITY = {
    "aurora_public_v1": 0,
    "drowsiness_yolo_v4": 1,
    "mrl_eyes_v1": 2,
    "household_objects_v4": 3,
}
V1_SPLIT_MAP = {
    "train": "train",
    "val": "validation",
    "test": "internal_test",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract zip safely without path traversal or symlinks."""
    if dest_dir.exists() and any(dest_dir.iterdir()):
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            # Reject symlinks (Unix mode S_IFLNK = 0o120000)
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                continue
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def compute_hashes_and_dims(path: Path) -> dict[str, Any] | None:
    """Decode image with EXIF orientation, enforce bounds, and compute hashes."""
    size_bytes = path.stat().st_size
    if size_bytes <= 0 or size_bytes > MAX_FILE_BYTES:
        return None
    try:
        with Image.open(path) as img:
            oriented = ImageOps.exif_transpose(img)
            w, h = oriented.size
            if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                return None
            rgb = oriented.convert("RGB")
            pixel_sha256 = hashlib.sha256(rgb.tobytes()).hexdigest()
            gray = oriented.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.uint8)
            dhash_bits = (arr[:, 1:] > arr[:, :-1]).flatten()
            mirror_arr = arr[:, ::-1]
            mirror_bits = (mirror_arr[:, 1:] > mirror_arr[:, :-1]).flatten()
            dhash_int = int(sum((1 << i) for i, b in enumerate(dhash_bits) if b))
            mirror_int = int(sum((1 << i) for i, b in enumerate(mirror_bits) if b))
    except (OSError, ValueError):
        return None

    return {
        "sha256": sha256_file(path),
        "pixel_sha256": pixel_sha256,
        "dhash_int": dhash_int,
        "mirror_int": mirror_int,
        "dhash_hex": f"{dhash_int:016x}",
        "width": w,
        "height": h,
        "size_bytes": size_bytes,
    }


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class CandidateRecord:
    source_id: str
    source_url: str
    license_id: str
    local_path: Path
    ext: str
    eye_present: str
    eye_bbox_xyxy: list[int] | None
    capture_modality: str
    eye_closed: str
    visibility: str
    quality_grade: str
    eligibility: str
    patient_group: str | None
    duplicate_group: str | None
    locked_split: str | None
    notes: str
    # Populated after image inspection
    sha256: str = ""
    pixel_sha256: str = ""
    dhash_int: int = 0
    mirror_int: int = 0
    width: int = 0
    height: int = 0


def collect_drowsiness_yolo(raw_dir: Path, meta: dict[str, Any]) -> tuple[list[CandidateRecord], dict[str, int]]:
    stats = collections.Counter()
    # Map base stem -> list of (split_priority, image_path, label_path)
    split_prio = {"train": 0, "valid": 1, "test": 2}
    stem_groups: dict[str, list[tuple[int, Path, Path]]] = collections.defaultdict(list)
    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        if img_path.parent.name != "images":
            continue
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            stats["skipped_missing_label"] += 1
            continue
        base_stem = img_path.name.split(".rf.")[0]
        sp_name = img_path.parent.parent.name
        stem_groups[base_stem].append((split_prio.get(sp_name, 9), img_path, lbl_path))

    records: list[CandidateRecord] = []
    for base_stem, variants in sorted(stem_groups.items()):
        variants.sort(key=lambda x: (x[0], x[1].name))
        _, img_path, lbl_path = variants[0]
        stats["collapsed_rf_variants"] += len(variants) - 1

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        eye_boxes: list[tuple[int, float, float, float, float]] = []
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id in (0, 1):
                xc, yc, bw, bh = map(float, parts[1:5])
                eye_boxes.append((cls_id, xc, yc, bw, bh))

        if len(eye_boxes) == 0:
            stats["skipped_zero_eye_boxes"] += 1
            continue
        if len(eye_boxes) > 2:
            stats["skipped_gt2_eye_boxes"] += 1
            continue

        info = compute_hashes_and_dims(img_path)
        if info is None:
            stats["skipped_invalid_image"] += 1
            continue

        w, h = info["width"], info["height"]
        if len(eye_boxes) == 1:
            cls_id, xc, yc, bw, bh = eye_boxes[0]
            x0 = max(0, min(w - 1, math.floor((xc - bw / 2.0) * w)))
            y0 = max(0, min(h - 1, math.floor((yc - bh / 2.0) * h)))
            x1 = max(x0 + 1, min(w, math.ceil((xc + bw / 2.0) * w)))
            y1 = max(y0 + 1, min(h, math.ceil((yc + bh / 2.0) * h)))
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                stats["skipped_invalid_bbox"] += 1
                continue
            bbox = [x0, y0, x1, y1]
            modality = "other_external_eye"
            eye_closed = "yes" if cls_id == 0 else "no"
            stats["retained_single_eye_bbox"] += 1
        else:
            bbox = None
            modality = "full_face"
            cls_set = {b[0] for b in eye_boxes}
            eye_closed = "yes" if cls_set == {0} else ("no" if cls_set == {1} else "unknown")
            stats["retained_full_face_2box"] += 1

        records.append(
            CandidateRecord(
                source_id=meta["source_id"],
                source_url=meta["source_url"],
                license_id=meta["license_id"],
                local_path=img_path,
                ext=img_path.suffix.lower(),
                eye_present="yes",
                eye_bbox_xyxy=bbox,
                capture_modality=modality,
                eye_closed=eye_closed,
                visibility="adequate",
                quality_grade="medium",
                eligibility="usable",
                patient_group=None,
                duplicate_group=f"drowsy_{base_stem}",
                locked_split=None,
                notes=f"stem={base_stem}",
                sha256=info["sha256"],
                pixel_sha256=info["pixel_sha256"],
                dhash_int=info["dhash_int"],
                mirror_int=info["mirror_int"],
                width=w,
                height=h,
            )
        )
    return records, dict(stats)


def collect_mrl_eyes(raw_dir: Path, meta: dict[str, Any]) -> tuple[list[CandidateRecord], dict[str, int]]:
    stats = collections.Counter()
    records: list[CandidateRecord] = []
    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        parent_name = img_path.parent.name
        if parent_name == "Closed_Eyes":
            eye_closed = "yes"
            stats["closed_eyes"] += 1
        elif parent_name == "Open_Eyes":
            eye_closed = "no"
            stats["open_eyes"] += 1
        else:
            stats["skipped_unknown_dir"] += 1
            continue

        info = compute_hashes_and_dims(img_path)
        if info is None:
            stats["skipped_invalid_image"] += 1
            continue

        subject_id = img_path.name.split("_")[0]
        records.append(
            CandidateRecord(
                source_id=meta["source_id"],
                source_url=meta["source_url"],
                license_id=meta["license_id"],
                local_path=img_path,
                ext=img_path.suffix.lower(),
                eye_present="yes",
                eye_bbox_xyxy=None,
                capture_modality="other_external_eye",
                eye_closed=eye_closed,
                visibility="adequate",
                quality_grade="low",
                eligibility="uncertain",
                patient_group=f"mrl_{subject_id}",
                duplicate_group=None,
                locked_split=None,
                notes=f"subject={subject_id}",
                sha256=info["sha256"],
                pixel_sha256=info["pixel_sha256"],
                dhash_int=info["dhash_int"],
                mirror_int=info["mirror_int"],
                width=info["width"],
                height=info["height"],
            )
        )
    stats["retained"] = len(records)
    return records, dict(stats)


def collect_household_objects(raw_dir: Path, meta: dict[str, Any]) -> tuple[list[CandidateRecord], dict[str, int]]:
    stats = collections.Counter()
    records: list[CandidateRecord] = []
    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        # Map .../images/<split>/<name>.ext -> .../labels/<split>/<name>.txt
        parts = list(img_path.parts)
        try:
            idx = parts.index("images")
        except ValueError:
            stats["skipped_non_images_dir"] += 1
            continue
        lbl_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
        lbl_path = Path(*lbl_parts).with_suffix(".txt")
        if not lbl_path.exists():
            stats["skipped_missing_label"] += 1
            continue
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        cls_ids = {int(float(ln.split()[0])) for ln in lines if ln.split()}
        if 8 in cls_ids:
            stats["excluded_glasses_class"] += 1
            continue
        if not cls_ids:
            stats["skipped_empty_label"] += 1
            continue

        info = compute_hashes_and_dims(img_path)
        if info is None:
            stats["skipped_invalid_image"] += 1
            continue

        records.append(
            CandidateRecord(
                source_id=meta["source_id"],
                source_url=meta["source_url"],
                license_id=meta["license_id"],
                local_path=img_path,
                ext=img_path.suffix.lower(),
                eye_present="no",
                eye_bbox_xyxy=None,
                capture_modality="non_eye_photo",
                eye_closed="unknown",
                visibility="unknown",
                quality_grade="high",
                eligibility="unusable",
                patient_group=None,
                duplicate_group=None,
                locked_split=None,
                notes="non_eye_household_negative",
                sha256=info["sha256"],
                pixel_sha256=info["pixel_sha256"],
                dhash_int=info["dhash_int"],
                mirror_int=info["mirror_int"],
                width=info["width"],
                height=info["height"],
            )
        )
    stats["retained"] = len(records)
    return records, dict(stats)


def collect_aurora_public_v1(
    manifest_csv: Path, prepared_root: Path, meta: dict[str, Any]
) -> tuple[list[CandidateRecord], dict[str, int]]:
    stats = collections.Counter()
    records: list[CandidateRecord] = []
    with manifest_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "research_retained":
                continue
            rel = row.get("prepared_path", "")
            img_path = prepared_root / rel
            if not img_path.exists():
                stats["skipped_missing_file"] += 1
                continue
            info = compute_hashes_and_dims(img_path)
            if info is None:
                stats["skipped_invalid_image"] += 1
                continue
            mapped_split = V1_SPLIT_MAP.get(row.get("split", ""), "train")
            pg = row.get("participant_id") or None
            dg = row.get("group_id") or None
            lic = row.get("license") or meta["license_id"]
            if lic == "CC BY 4.0":
                lic = "CC-BY-4.0"
            records.append(
                CandidateRecord(
                    source_id=f"aurora_v1_{row.get('source_id', 'public')}",
                    source_url=row.get("source_url") or meta["source_url"],
                    license_id=lic,
                    local_path=img_path,
                    ext=img_path.suffix.lower(),
                    eye_present="yes",
                    eye_bbox_xyxy=None,
                    capture_modality="other_external_eye",
                    eye_closed="unknown",
                    visibility="adequate" if row.get("quality_status") == "ok" else "unknown",
                    quality_grade="low" if row.get("resolution_band") == "lt_100" else "medium",
                    eligibility="uncertain",
                    patient_group=f"v1_{pg}" if pg else None,
                    duplicate_group=f"v1_{dg}" if dg else None,
                    locked_split=mapped_split,
                    notes=f"v1_id={row.get('image_id')}",
                    sha256=info["sha256"],
                    pixel_sha256=info["pixel_sha256"],
                    dhash_int=info["dhash_int"],
                    mirror_int=info["mirror_int"],
                    width=info["width"],
                    height=info["height"],
                )
            )
    stats["retained"] = len(records)
    return records, dict(stats)


def deduplicate_exact(records: list[CandidateRecord]) -> tuple[list[CandidateRecord], int]:
    """Remove exact sha256 or pixel_sha256 duplicates, keeping highest priority."""
    def prio(r: CandidateRecord) -> tuple[int, int, str]:
        base_src = "aurora_public_v1" if r.source_id.startswith("aurora_v1_") else r.source_id
        has_box = 0 if r.eye_bbox_xyxy is not None else 1
        return (SOURCE_PRIORITY.get(base_src, 99), has_box, r.local_path.name)

    sorted_recs = sorted(records, key=prio)
    seen_sha: set[str] = set()
    seen_pix: set[str] = set()
    kept: list[CandidateRecord] = []
    dropped = 0
    for r in sorted_recs:
        if r.sha256 in seen_sha or r.pixel_sha256 in seen_pix:
            dropped += 1
            continue
        seen_sha.add(r.sha256)
        seen_pix.add(r.pixel_sha256)
        kept.append(r)
    return kept, dropped


def cluster_and_assign_splits(records: list[CandidateRecord]) -> tuple[list[str], dict[str, int]]:
    """Cluster by flip-aware dHash <= 3 + patient/duplicate groups; assign splits."""
    n = len(records)
    uf = UnionFind(n)

    # 16-bit 4-band multi-index for fast exact <= 3 bit Hamming lookup
    buckets: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(records):
        for band in range(4):
            key = (band, (r.dhash_int >> (band * 16)) & 0xFFFF)
            buckets[key].append(i)

    dhash_edges = 0
    for i, r in enumerate(records):
        candidates: set[int] = set()
        for h_val in (r.dhash_int, r.mirror_int):
            for band in range(4):
                key = (band, (h_val >> (band * 16)) & 0xFFFF)
                candidates.update(buckets.get(key, ()))
        for j in candidates:
            if j <= i:
                continue
            rj = records[j]
            if (
                hamming64(r.dhash_int, rj.dhash_int) <= DHASH_THRESHOLD
                or hamming64(r.dhash_int, rj.mirror_int) <= DHASH_THRESHOLD
            ):
                uf.union(i, j)
                dhash_edges += 1

    # Union by patient_group and duplicate_group
    pg_first: dict[str, int] = {}
    dg_first: dict[str, int] = {}
    for i, r in enumerate(records):
        if r.patient_group:
            if r.patient_group in pg_first:
                uf.union(i, pg_first[r.patient_group])
            else:
                pg_first[r.patient_group] = i
        if r.duplicate_group:
            if r.duplicate_group in dg_first:
                uf.union(i, dg_first[r.duplicate_group])
            else:
                dg_first[r.duplicate_group] = i

    comps: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)

    splits = ["train"] * n
    split_conflicts = 0
    for root, idxs in comps.items():
        # Propagate duplicate_group if component has >1 member
        if len(idxs) > 1:
            existing_dg = next((records[i].duplicate_group for i in idxs if records[i].duplicate_group), None)
            dg_name = existing_dg or f"loc_cluster_{root:06d}"
            for i in idxs:
                if not records[i].duplicate_group:
                    records[i].duplicate_group = dg_name

        locked = [records[i].locked_split for i in idxs if records[i].locked_split]
        if locked:
            chosen = collections.Counter(locked).most_common(1)[0][0]
            if len(set(locked)) > 1:
                split_conflicts += 1
        else:
            # Deterministic 70 / 15 / 15 split per component
            comp_key = f"{records[idxs[0]].source_id}:{records[idxs[0]].sha256}"
            bucket = int(hashlib.sha256(comp_key.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket < 70:
                chosen = "train"
            elif bucket < 85:
                chosen = "validation"
            else:
                chosen = "internal_test"
        for i in idxs:
            splits[i] = chosen

    return splits, {
        "total_components": len(comps),
        "dhash_edges": dhash_edges,
        "locked_split_conflicts": split_conflicts,
    }


def build_jsonl_record(
    r: CandidateRecord,
    image_id: str,
    split: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "image_id": image_id,
        "source_id": r.source_id,
        "source_url": r.source_url,
        "license_id": r.license_id,
        "sha256": r.sha256,
        "patient_group": r.patient_group,
        "duplicate_group": r.duplicate_group,
        "parent_image_id": None,
        "synthetic": False,
        "synthetic_method": None,
        "capture_modality": r.capture_modality,
        "device_group": None,
        "width": r.width,
        "height": r.height,
        "eye_present": r.eye_present,
        "eye_bbox_xyxy": r.eye_bbox_xyxy,
        "visibility": r.visibility,
        "quality_grade": r.quality_grade,
        "blur_type": "unknown",
        "exposure_issue": "unknown",
        "glare": "unknown",
        "obstruction": "unknown",
        "partial_crop": "unknown",
        "eye_closed": r.eye_closed,
        "eligibility": r.eligibility,
        "eligibility_task": "single-external-eye-v1",
        "annotation_method": "imported",
        "annotation_guideline_version": "phase-6.2-eye-localization-v1",
        "reviewer_role": "unknown",
        "reviewer_agreement": "unknown",
        "split": split,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/localization_data.json"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/localization_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/localization_prepared/v1"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/localization_v1"))
    parser.add_argument("--v1-manifest", type=Path, default=Path("reports/public_data/v1/manifest.csv"))
    parser.add_argument("--v1-prepared", type=Path, default=Path("data/public_prepared/v1"))
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sources_by_id = {s["source_id"]: s for s in cfg["sources"]}

    # 1. Verify archive checksums & safely extract
    for sid in ("drowsiness_yolo_v4", "mrl_eyes_v1", "household_objects_v4"):
        meta = sources_by_id[sid]
        arc = Path(meta["archive_path"])
        if not arc.exists():
            raise FileNotFoundError(f"Missing archive: {arc}")
        actual_sha = sha256_file(arc)
        if actual_sha != meta["archive_sha256"]:
            raise ValueError(f"Archive checksum mismatch for {sid}: {actual_sha} != {meta['archive_sha256']}")
        safe_extract_zip(arc, args.raw_root / sid)

    # 2. Collect candidates from each approved source
    all_records: list[CandidateRecord] = []
    source_stats: dict[str, Any] = {}

    d_recs, d_stats = collect_drowsiness_yolo(args.raw_root / "drowsiness_yolo_v4", sources_by_id["drowsiness_yolo_v4"])
    all_records.extend(d_recs)
    source_stats["drowsiness_yolo_v4"] = d_stats

    m_recs, m_stats = collect_mrl_eyes(args.raw_root / "mrl_eyes_v1", sources_by_id["mrl_eyes_v1"])
    all_records.extend(m_recs)
    source_stats["mrl_eyes_v1"] = m_stats

    h_recs, h_stats = collect_household_objects(args.raw_root / "household_objects_v4", sources_by_id["household_objects_v4"])
    all_records.extend(h_recs)
    source_stats["household_objects_v4"] = h_stats

    v_recs, v_stats = collect_aurora_public_v1(args.v1_manifest, args.v1_prepared, sources_by_id["aurora_public_v1"])
    all_records.extend(v_recs)
    source_stats["aurora_public_v1"] = v_stats

    # 3. Exact deduplication + perceptual clustering & group-aware splitting
    dedup_records, exact_dropped = deduplicate_exact(all_records)
    splits, cluster_stats = cluster_and_assign_splits(dedup_records)

    # 4. Materialize flat images + annotations.jsonl
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = args.output_dir / "annotations.jsonl"
    conv_log_path = args.report_dir / "conversion_log.csv"

    with (
        jsonl_path.open("w", encoding="utf-8") as jf,
        conv_log_path.open("w", newline="", encoding="utf-8") as cf,
    ):
        writer = csv.writer(cf)
        writer.writerow(["image_id", "source_id", "split", "original_path", "eye_present", "has_bbox", "notes"])
        for idx, (rec, sp) in enumerate(zip(dedup_records, splits, strict=True)):
            ext = rec.ext if rec.ext in SUPPORTED_IMAGE_EXTS else ".png"
            image_id = f"loc-{idx:06d}-{rec.sha256[:10]}{ext}"
            dst_img = images_dir / image_id
            if not dst_img.exists():
                shutil.copyfile(rec.local_path, dst_img)
            obj = build_jsonl_record(rec, image_id=image_id, split=sp)
            jf.write(json.dumps(obj, ensure_ascii=True) + "\n")
            writer.writerow([
                image_id,
                rec.source_id,
                sp,
                str(rec.local_path),
                rec.eye_present,
                rec.eye_bbox_xyxy is not None,
                rec.notes,
            ])

    build_summary = {
        "total_collected": len(all_records),
        "exact_duplicates_dropped": exact_dropped,
        "final_retained": len(dedup_records),
        "source_stats": source_stats,
        "cluster_stats": cluster_stats,
        "output_jsonl": str(jsonl_path),
        "images_dir": str(images_dir),
    }
    (args.report_dir / "build_summary.json").write_text(json.dumps(build_summary, indent=2), encoding="utf-8")
    print(json.dumps(build_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
