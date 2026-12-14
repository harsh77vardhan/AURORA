#!/usr/bin/env python3
"""Prepare a 400-image stratified human-review pilot queue for the 5-member team,
and export reviewed CSVs into Codex's v1 JSONL schema without fabricating reviews.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

REVIEWERS = ("reviewer_1", "reviewer_2", "reviewer_3", "reviewer_4", "reviewer_5")

QUEUE_COLUMNS = [
    "queue_stratum",
    "image_id",
    "source_id",
    "split",
    "capture_modality",
    "proposed_eye_present",
    "proposed_eye_bbox_xyxy",
    "reviewer_primary",
    "reviewer_secondary",
    "review_eye_present",
    "review_eye_bbox_xyxy",
    "review_eye_closed",
    "review_partial_crop",
    "review_obstruction",
    "review_glare",
    "review_decision",
    "reviewer_agreement",
    "reviewer_notes",
]


def build_pilot_queues(
    jsonl_path: Path,
    out_dir: Path,
    per_stratum: int = 100,
) -> dict[str, Any]:
    strata: dict[str, list[dict[str, Any]]] = {
        "bbox_candidates": [],
        "eye_presence_candidates": [],
        "full_face_controls": [],
        "non_eye_negatives": [],
    }
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("eye_bbox_xyxy") is not None:
                strata["bbox_candidates"].append(obj)
            elif obj.get("capture_modality") == "full_face":
                strata["full_face_controls"].append(obj)
            elif obj.get("capture_modality") == "non_eye_photo":
                strata["non_eye_negatives"].append(obj)
            else:
                strata["eye_presence_candidates"].append(obj)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_counts: dict[str, int] = {}
    reviewer_load: collections.Counter[str] = collections.Counter()
    master_rows: list[dict[str, Any]] = []

    for stratum_name, rows in strata.items():
        # Deterministic stratified selection across splits
        rows_sorted = sorted(rows, key=lambda r: (r["split"], r["source_id"], r["image_id"]))
        step = max(1, len(rows_sorted) // per_stratum)
        selected = rows_sorted[::step][:per_stratum]
        summary_counts[stratum_name] = len(selected)

        stratum_rows: list[dict[str, Any]] = []
        for idx, obj in enumerate(selected):
            primary = REVIEWERS[idx % len(REVIEWERS)]
            # 20% double-annotation overlap for independent agreement tracking
            secondary = REVIEWERS[(idx + 1) % len(REVIEWERS)] if (idx % 5 == 0) else ""
            reviewer_load[primary] += 1
            if secondary:
                reviewer_load[secondary] += 1
            row = {
                "queue_stratum": stratum_name,
                "image_id": obj["image_id"],
                "source_id": obj["source_id"],
                "split": obj["split"],
                "capture_modality": obj["capture_modality"],
                "proposed_eye_present": obj["eye_present"],
                "proposed_eye_bbox_xyxy": json.dumps(obj["eye_bbox_xyxy"]),
                "reviewer_primary": primary,
                "reviewer_secondary": secondary,
                "review_eye_present": "",
                "review_eye_bbox_xyxy": "",
                "review_eye_closed": "",
                "review_partial_crop": "",
                "review_obstruction": "",
                "review_glare": "",
                "review_decision": "",
                "reviewer_agreement": "",
                "reviewer_notes": "",
            }
            stratum_rows.append(row)
            master_rows.append(row)

        with (out_dir / f"{stratum_name}_queue.csv").open("w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=QUEUE_COLUMNS)
            w.writeheader()
            w.writerows(stratum_rows)

    with (out_dir / "pilot_master_queue.csv").open("w", encoding="utf-8", newline="") as mf:
        w = csv.DictWriter(mf, fieldnames=QUEUE_COLUMNS)
        w.writeheader()
        w.writerows(master_rows)

    summary = {
        "total_queued": len(master_rows),
        "strata_counts": summary_counts,
        "reviewer_assignments": dict(sorted(reviewer_load.items())),
        "double_annotated_count": sum(1 for r in master_rows if r["reviewer_secondary"]),
        "status": "awaiting_human_review",
    }
    (out_dir / "pilot_queue_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_reviewed_jsonl(
    source_jsonl: Path,
    reviewed_csv: Path,
    output_jsonl: Path,
) -> int:
    """Export only human-approved rows from a completed review CSV into Codex v1 JSONL."""
    by_id: dict[str, dict[str, Any]] = {}
    with source_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                by_id[obj["image_id"]] = obj

    exported = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with (
        reviewed_csv.open("r", encoding="utf-8", newline="") as cf,
        output_jsonl.open("w", encoding="utf-8") as out_f,
    ):
        for row in csv.DictReader(cf):
            decision = (row.get("review_decision") or "").strip().lower()
            if decision not in {"approve", "correct"}:
                continue
            img_id = row["image_id"]
            if img_id not in by_id:
                continue
            obj = dict(by_id[img_id])
            if (row.get("review_eye_present") or "").strip() in {"yes", "no", "unknown"}:
                obj["eye_present"] = row["review_eye_present"].strip()
            raw_bbox = (row.get("review_eye_bbox_xyxy") or "").strip()
            if raw_bbox:
                obj["eye_bbox_xyxy"] = json.loads(raw_bbox)
            if obj["eye_present"] != "yes":
                obj["eye_bbox_xyxy"] = None
            obj["annotation_method"] = "human_reviewed"
            obj["reviewer_role"] = "trained_team_reviewer"
            obj["reviewer_agreement"] = (row.get("reviewer_agreement") or "single_reviewer").strip()
            out_f.write(json.dumps(obj, ensure_ascii=True) + "\n")
            exported += 1
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path("data/localization_prepared/v1/annotations.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/localization_v1/human_review_pilot"))
    parser.add_argument("--per-stratum", type=int, default=100)
    parser.add_argument("--export-reviewed-csv", type=Path, default=None)
    parser.add_argument("--export-jsonl", type=Path, default=None)
    args = parser.parse_args()

    if args.export_reviewed_csv is not None and args.export_jsonl is not None:
        count = export_reviewed_jsonl(args.jsonl, args.export_reviewed_csv, args.export_jsonl)
        print(json.dumps({"exported_reviewed_records": count, "output": str(args.export_jsonl)}))
        return 0

    summary = build_pilot_queues(args.jsonl, args.out_dir, per_stratum=args.per_stratum)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
