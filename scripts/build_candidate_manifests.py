#!/usr/bin/env python3
"""Build versioned candidate dataset manifests and summary statistics for AURORA Phase 4.4.

All generated manifests are experimental candidate datasets for research and ablation
studies only — NOT clinically validated or approved medical training datasets.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEAN_MANIFEST = REPO_ROOT / "data" / "processed" / "metadata" / "clean_manifest.csv"
DEFAULT_V1_MANIFEST = REPO_ROOT / "reports" / "public_data" / "v1" / "manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "candidate_datasets" / "v1"

SPLITS = ("train", "val", "test")
RESOLUTION_BANDS = ("below_100px", "100_to_223px", "224px_or_more")

VARIANT_FIELDNAMES = [
    "variant_id",
    "image_id",
    "source_id",
    "split",
    "label",
    "binary_label",
    "intended_label_column",
    "original_label",
    "label_status",
    "curation_status",
    "label_provenance",
    "medical_review_status",
    "research_eligibility",
    "clinical_validation_status",
    "patient_id_available",
    "group_id",
    "sha256",
    "width",
    "height",
    "min_side",
    "resolution_band",
    "image_path",
    "source_path",
]


def compute_resolution_band(width: int, height: int) -> tuple[int, str]:
    """Return (min_side, resolution_band) using canonical Phase 4.4 thresholds."""
    min_side = min(int(width), int(height))
    if min_side < 100:
        return min_side, "below_100px"
    if min_side < 224:
        return min_side, "100_to_223px"
    return min_side, "224px_or_more"


def _curation_fields_for_variant(variant_id: str, label_status: str) -> dict[str, str]:
    is_leaky_ref = variant_id == "01_original_baseline_reference"
    intended_col = "binary_label" if variant_id in {"04_resolution_balanced_v1", "05_binary_normal_vs_abnormal_v1"} else "label"
    return {
        "intended_label_column": intended_col,
        "curation_status": "leaky_reference_only" if is_leaky_ref else "research_retained",
        "label_provenance": label_status or "upstream_public_label",
        "medical_review_status": "unreviewed",
        "research_eligibility": "prohibited_leaky_reference" if is_leaky_ref else "research_only",
        "clinical_validation_status": "not_clinically_validated",
        "patient_id_available": "false",
    }


def _normalize_row(
    *,
    variant_id: str,
    image_id: str,
    source_id: str,
    split: str,
    label: str,
    original_label: str,
    label_status: str,
    group_id: str,
    sha256: str,
    width: int,
    height: int,
    image_path: str,
    source_path: str,
) -> dict[str, Any]:
    min_side, resolution_band = compute_resolution_band(width, height)
    binary_label = "Normal" if label == "Normal" else "Abnormal"
    curation = _curation_fields_for_variant(variant_id, label_status)
    return {
        "variant_id": variant_id,
        "image_id": image_id,
        "source_id": source_id,
        "split": split,
        "label": label,
        "binary_label": binary_label,
        "original_label": original_label,
        "label_status": label_status,
        **curation,
        "group_id": group_id,
        "sha256": sha256,
        "width": int(width),
        "height": int(height),
        "min_side": min_side,
        "resolution_band": resolution_band,
        "image_path": image_path,
        "source_path": source_path,
    }


def load_v1_manifest(v1_manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, str]]]]:
    """Load `research_retained` rows from v1 manifest and index all v1 rows by sha256."""
    retained_rows: list[dict[str, Any]] = []
    by_sha256: dict[str, list[dict[str, str]]] = collections.defaultdict(list)

    with v1_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            sha256 = raw.get("sha256", "")
            if sha256:
                by_sha256[sha256].append(raw)
            if raw.get("status") != "research_retained":
                continue
            retained_rows.append(
                _normalize_row(
                    variant_id="02_expanded_v1_corpus",
                    image_id=raw["image_id"],
                    source_id=raw["source_id"],
                    split=raw["split"],
                    label=raw["label"],
                    original_label=raw.get("original_label", raw["label"]),
                    label_status=raw.get("label_status", "upstream_public_label"),
                    group_id=raw["group_id"],
                    sha256=sha256,
                    width=int(raw["width"]),
                    height=int(raw["height"]),
                    image_path=raw.get("prepared_path", ""),
                    source_path=raw.get("source_path", ""),
                )
            )
    return retained_rows, by_sha256


def load_clean_manifest(
    clean_manifest_path: Path,
    v1_by_sha256: dict[str, list[dict[str, str]]],
) -> list[dict[str, Any]]:
    """Load baseline cleaned manifest, enriching group_id/source_id from v1 by sha256 when available."""
    rows: list[dict[str, Any]] = []
    with clean_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, raw in enumerate(reader):
            sha256 = raw.get("sha256", "")
            matches = v1_by_sha256.get(sha256, [])
            v1_match = matches[0] if matches else {}
            label = raw["class"]
            split = raw["split"]
            rows.append(
                _normalize_row(
                    variant_id="01_original_baseline_reference",
                    image_id=v1_match.get("image_id") or f"clean_{idx:05d}_{raw.get('filename', '')}",
                    source_id=v1_match.get("source_id") or "primary",
                    split=split,
                    label=label,
                    original_label=v1_match.get("original_label") or label,
                    label_status=v1_match.get("label_status") or "upstream_public_label",
                    group_id=v1_match.get("group_id") or sha256 or f"clean_group_{idx:05d}",
                    sha256=sha256,
                    width=int(raw["width"]),
                    height=int(raw["height"]),
                    image_path=raw.get("split_path") or raw.get("clean_path", ""),
                    source_path=raw.get("raw_path", ""),
                )
            )
    return rows


def _clone_with_variant(rows: list[dict[str, Any]], variant_id: str) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "variant_id": variant_id,
            **_curation_fields_for_variant(variant_id, str(row.get("label_status", "upstream_public_label"))),
        }
        for row in rows
    ]


def build_resolution_balanced_rows(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Balance Normal vs Abnormal within each (split, resolution_band) without duplicating samples."""
    rng = random.Random(seed)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["resolution_band"], row["binary_label"])].append(row)

    balanced: list[dict[str, Any]] = []
    for split in SPLITS:
        for band in RESOLUTION_BANDS:
            normal_rows = sorted(
                grouped[(split, band, "Normal")],
                key=lambda r: (r["image_id"], r["sha256"], r["image_path"]),
            )
            abnormal_rows = sorted(
                grouped[(split, band, "Abnormal")],
                key=lambda r: (r["image_id"], r["sha256"], r["image_path"]),
            )
            target_n = min(len(normal_rows), len(abnormal_rows))
            if target_n == 0:
                continue
            sampled_normal = (
                normal_rows if len(normal_rows) == target_n else rng.sample(normal_rows, target_n)
            )
            sampled_abnormal = (
                abnormal_rows if len(abnormal_rows) == target_n else rng.sample(abnormal_rows, target_n)
            )
            balanced.extend(sampled_normal)
            balanced.extend(sampled_abnormal)

    balanced.sort(key=lambda r: (SPLITS.index(r["split"]) if r["split"] in SPLITS else 99, r["resolution_band"], r["binary_label"], r["image_id"]))
    return _clone_with_variant(balanced, "04_resolution_balanced_v1")


def compute_variant_stats(
    variant_id: str,
    description: str,
    rows: list[dict[str, Any]],
    *,
    target_label_field: str = "label",
    confounding_risks: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact statistics and leakage checks for a candidate variant."""
    split_counts = {s: 0 for s in SPLITS}
    per_class_per_split: dict[str, dict[str, int]] = {s: collections.Counter() for s in SPLITS}
    overall_class_counts: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()
    label_status_counts: collections.Counter[str] = collections.Counter()
    res_band_counts: dict[str, int] = {b: 0 for b in RESOLUTION_BANDS}
    res_by_class: dict[str, dict[str, int]] = collections.defaultdict(lambda: {b: 0 for b in RESOLUTION_BANDS})
    min_sides: list[int] = []
    group_splits: dict[str, set[str]] = collections.defaultdict(set)

    for row in rows:
        split = row["split"]
        lbl = row[target_label_field]
        band = row["resolution_band"]

        split_counts[split] = split_counts.get(split, 0) + 1
        if split not in per_class_per_split:
            per_class_per_split[split] = collections.Counter()
        per_class_per_split[split][lbl] += 1
        overall_class_counts[lbl] += 1
        source_counts[row["source_id"]] += 1
        label_status_counts[row["label_status"]] += 1
        res_band_counts[band] = res_band_counts.get(band, 0) + 1
        res_by_class[lbl][band] += 1
        min_sides.append(int(row["min_side"]))
        group_splits[row["group_id"]].add(split)

    cross_split_groups = sorted(gid for gid, sp_set in group_splits.items() if len(sp_set) > 1)
    min_side_stats = (
        {
            "min": min(min_sides),
            "median": float(statistics.median(min_sides)),
            "max": max(min_sides),
        }
        if min_sides
        else {"min": None, "median": None, "max": None}
    )

    return {
        "variant_id": variant_id,
        "description": description,
        "target_label_field": target_label_field,
        "total_images": len(rows),
        "split_counts": split_counts,
        "class_counts": dict(sorted(overall_class_counts.items())),
        "per_class_per_split": {
            split: dict(sorted(counts.items()))
            for split, counts in per_class_per_split.items()
        },
        "source_distribution": dict(sorted(source_counts.items())),
        "label_provenance": dict(sorted(label_status_counts.items())),
        "resolution_distribution": {
            "bands": res_band_counts,
            "min_side_px": min_side_stats,
            "by_class": {cls: dict(bands) for cls, bands in sorted(res_by_class.items())},
        },
        "unique_group_ids": len(group_splits),
        "cross_split_group_leakage_count": len(cross_split_groups),
        "zero_cross_split_leakage_verified": len(cross_split_groups) == 0,
        "cross_split_leaked_group_ids": cross_split_groups,
        "confounding_risks": confounding_risks or [],
    }


def write_variant_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a candidate variant manifest CSV with canonical columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VARIANT_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in VARIANT_FIELDNAMES})


def build_all_candidate_variants(
    *,
    clean_manifest_path: Path,
    v1_manifest_path: Path,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate all 6 candidate dataset CSVs and summary JSON."""
    v1_retained, v1_by_sha256 = load_v1_manifest(v1_manifest_path)
    clean_rows = load_clean_manifest(clean_manifest_path, v1_by_sha256)

    v1_highres = _clone_with_variant(
        [r for r in v1_retained if int(r["min_side"]) >= 224],
        "03_high_resolution_v1",
    )
    v1_balanced = build_resolution_balanced_rows(v1_retained, seed=seed)
    v1_binary = _clone_with_variant(v1_retained, "05_binary_normal_vs_abnormal_v1")
    v1_class_restricted = _clone_with_variant(
        [r for r in v1_highres if r["label"] != "Eyelid"],
        "06_class_restricted_highres_v1",
    )

    variants_spec: list[tuple[str, str, list[dict[str, Any]], str, list[str]]] = [
        (
            "01_original_baseline_reference",
            "Original cleaned Phase 4 baseline reference from clean_manifest.csv.",
            clean_rows,
            "label",
            [
                "Contains 6 cross-split similarity group_id leaks (resolved in v1).",
                "100% of Normal images are low-resolution thumbnails (<100 px).",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
        (
            "02_expanded_v1_corpus",
            "Expanded Phase 4 v1 research_retained corpus from public_data/v1/manifest.csv.",
            v1_retained,
            "label",
            [
                "Strong resolution confounding: 648/1020 Normal images are <100 px and 0/1020 are 100-223 px.",
                "Eyelid class is heavily skewed to 100-223 px (only 1 image >= 224 px).",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
        (
            "03_high_resolution_v1",
            "Subset of 02_expanded_v1_corpus with min(width, height) >= 224 px.",
            v1_highres,
            "label",
            [
                "Eyelid class collapses to 1 train / 0 val / 0 test image >= 224 px.",
                "All 224px_or_more Normal images originate from the mobile source; source/disease confounding remains.",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
        (
            "04_resolution_balanced_v1",
            "Subset of 02_expanded_v1_corpus downsampled per (split, resolution_band) to balance Normal vs Abnormal.",
            v1_balanced,
            "binary_label",
            [
                "100_to_223px band drops completely (0 Normal images in that band).",
                "Abnormal group is an aggregate of 4 heterogeneous conditions.",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
        (
            "05_binary_normal_vs_abnormal_v1",
            "Full 02_expanded_v1_corpus relabeled as binary Normal vs Abnormal.",
            v1_binary,
            "binary_label",
            [
                "Retains severe Normal vs Abnormal resolution shortcut (<100 px vs >=100 px).",
                "Abnormal aggregates 4 distinct conditions without clinical severity stratification.",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
        (
            "06_class_restricted_highres_v1",
            "Subset of 03_high_resolution_v1 excluding Eyelid (1 train / 0 val / 0 test >= 224 px).",
            v1_class_restricted,
            "label",
            [
                "Drops Eyelid class entirely; cannot screen for eyelid conditions.",
                "Does not resolve source-level domain differences across remaining 4 classes.",
                "Upstream public Kaggle labels only; no clinical adjudication.",
            ],
        ),
    ]

    variants_dir = output_dir / "variants"
    variant_summaries: dict[str, Any] = {}
    for variant_id, desc, rows, target_field, risks in variants_spec:
        csv_path = variants_dir / f"{variant_id}.csv"
        write_variant_csv(csv_path, rows)
        stats = compute_variant_stats(
            variant_id,
            desc,
            rows,
            target_label_field=target_field,
            confounding_risks=risks,
        )
        stats["manifest_path"] = str(csv_path.relative_to(output_dir)) if csv_path.is_relative_to(output_dir) else str(csv_path)
        variant_summaries[variant_id] = stats

    summary = {
        "schema_version": "1.0.0",
        "status": "experimental_candidate_datasets_not_clinically_validated",
        "disclaimer": (
            "These candidate dataset variants are experimental research artifacts derived from "
            "unverified public Kaggle datasets. They are NOT approved medical training datasets "
            "and MUST NOT be used to claim clinical or diagnostic performance."
        ),
        "seed": seed,
        "inputs": {
            "clean_manifest": str(clean_manifest_path),
            "v1_manifest": str(v1_manifest_path),
        },
        "variants": variant_summaries,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "candidate_variants_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AURORA Phase 4.4 candidate dataset manifests.")
    parser.add_argument("--clean-manifest", type=Path, default=DEFAULT_CLEAN_MANIFEST)
    parser.add_argument("--v1-manifest", type=Path, default=DEFAULT_V1_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_all_candidate_variants(
        clean_manifest_path=args.clean_manifest,
        v1_manifest_path=args.v1_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    for vid, stats in summary["variants"].items():
        print(
            f"{vid}: total={stats['total_images']} "
            f"splits={stats['split_counts']} "
            f"leaks={stats['cross_split_group_leakage_count']}"
        )


if __name__ == "__main__":
    main()
