"""Clean the primary anterior eye dataset and create leakage-free splits.

This script reads the raw primary dataset configured under ``datasets.primary``
in ``configs/dataset_config.yaml`` without modifying any raw files, applies
deterministic data cleaning, isolates duplicates and pre-augmented images, and
produces class-stratified 70% / 15% / 15% splits in ``data/train/``,
``data/val/``, and ``data/test/``.

Cleaning & Isolation Rules:
    1. Exact duplicates (SHA-256) are removed (canonical copy retained).
    2. Flip-invariant perceptual near-duplicates (64-bit dHash, Hamming <= 3):
       - Cross-class conflicts are isolated in ``data/processed/isolated/cross_class_conflicts/``.
       - Intra-class redundant copies are isolated in ``data/processed/isolated/intra_class_near_duplicates/``
         while retaining the highest-resolution canonical image.
    3. Pre-existing augmented files (``aug_*``) are isolated in
       ``data/processed/isolated/augmented_aug_prefix/`` so they never leak into
       validation/test or distort split proportions.
    4. All retained images are EXIF-orientation normalized and converted to 3-channel
       ``RGB`` (e.g., converting 4-channel ``RGBA`` PNGs to ``RGB``).
    5. No resizing, synthetic image generation, or model preprocessing is performed.

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --config configs/dataset_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

DEFAULT_CONFIG_PATH = Path("configs/dataset_config.yaml")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
NEAR_DUP_HAMMING_THRESHOLD = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML dataset configuration from a relative path."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_dataset_root(raw_base_dir: Path, subdir: str) -> Path:
    """Locate the directory containing class subdirectories inside a raw dataset path."""
    target = raw_base_dir / subdir
    if not target.exists():
        raise FileNotFoundError(f"Dataset directory not found: {target}")
    subdirs = [p for p in sorted(target.iterdir()) if p.is_dir()]
    direct_files = [p for p in target.iterdir() if p.is_file()]
    if len(subdirs) == 1 and not direct_files:
        nested_subdirs = [p for p in sorted(subdirs[0].iterdir()) if p.is_dir()]
        if nested_subdirs:
            return subdirs[0]
    return target


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from an already-oriented image."""
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS,
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def scan_raw_images(dataset_root: Path) -> pd.DataFrame:
    """Scan all raw images and extract hashes, EXIF orientation, mode, and size."""
    records: list[dict[str, Any]] = []
    class_dirs = sorted(p for p in dataset_root.iterdir() if p.is_dir())

    for class_dir in class_dirs:
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_dir() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            sha256 = compute_sha256(file_path)
            with Image.open(file_path) as img:
                exif = img.getexif()
                exif_orientation = int(exif.get(274, 1)) if exif else 1
                original_mode = img.mode
                original_format = img.format or "UNKNOWN"
                oriented = ImageOps.exif_transpose(img)
                width, height = oriented.size
                dhash = compute_dhash(oriented)
                mirror_dhash = compute_dhash(ImageOps.mirror(oriented))

            records.append(
                {
                    "class": class_name,
                    "filename": file_path.name,
                    "raw_path": str(file_path),
                    "extension": file_path.suffix.lower(),
                    "original_format": original_format,
                    "original_mode": original_mode,
                    "exif_orientation": exif_orientation,
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "size_bytes": file_path.stat().st_size,
                    "is_aug": file_path.name.startswith("aug_"),
                    "sha256": sha256,
                    "dhash": dhash,
                    "mirror_dhash": mirror_dhash,
                }
            )

    return pd.DataFrame(records)


def cluster_near_duplicates(df: pd.DataFrame, threshold: int = NEAR_DUP_HAMMING_THRESHOLD) -> list[list[int]]:
    """Group indices into connected components using flip-invariant dHash distance."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    dhashes = df["dhash"].tolist()
    mhashes = df["mirror_dhash"].tolist()
    for i in range(n):
        hi = dhashes[i]
        mi = mhashes[i]
        for j in range(i + 1, n):
            hj = dhashes[j]
            mj = mhashes[j]
            if (
                min(
                    hamming_distance(hi, hj),
                    hamming_distance(hi, mj),
                    hamming_distance(mi, hj),
                )
                <= threshold
            ):
                union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    return list(comps.values())


def clean_and_deduplicate(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Remove exact duplicates, isolate conflicts/aug_/near-dups, and return clean frame."""
    # Sort deterministically so non-aug files are preferred over aug_ files on exact ties.
    ordered = raw_df.sort_values(["is_aug", "class", "filename"]).reset_index(drop=True)

    # Step 1: Remove exact SHA-256 duplicates.
    dup_mask = ordered.duplicated(subset=["sha256"], keep="first")
    removed_exact_df = ordered[dup_mask].copy()
    if not removed_exact_df.empty:
        canonical_map = (
            ordered[~dup_mask]
            .set_index("sha256")["raw_path"]
            .to_dict()
        )
        removed_exact_df["retained_canonical_path"] = removed_exact_df["sha256"].map(canonical_map)
        removed_exact_df["removal_reason"] = "exact_sha256_duplicate"

    active_df = ordered[~dup_mask].reset_index(drop=True)

    # Step 2: Detect cross-class near-duplicate conflicts across ALL active images.
    all_clusters = cluster_near_duplicates(active_df)
    isolated_records: list[dict[str, Any]] = []
    cross_conflict_indices: set[int] = set()

    for cluster_id, idxs in enumerate(all_clusters):
        if len(idxs) > 1 and active_df.iloc[idxs]["class"].nunique() > 1:
            classes_involved = sorted(active_df.iloc[idxs]["class"].unique().tolist())
            for idx in idxs:
                cross_conflict_indices.add(idx)
                row = active_df.iloc[idx].to_dict()
                row["isolation_category"] = "cross_class_conflicts"
                row["isolation_reason"] = f"cross_class_near_duplicate:{'+'.join(classes_involved)}"
                row["cluster_id"] = f"cross_{cluster_id}"
                isolated_records.append(row)

    remaining_df = active_df.drop(index=list(cross_conflict_indices)).reset_index(drop=True)

    # Step 3: Isolate pre-existing aug_* files so they cannot leak into val/test.
    aug_df = remaining_df[remaining_df["is_aug"]].copy()
    for _, aug_row in aug_df.iterrows():
        rec = aug_row.to_dict()
        rec["isolation_category"] = "augmented_aug_prefix"
        rec["isolation_reason"] = "pre_augmented_aug_prefix"
        rec["cluster_id"] = "aug_prefix"
        isolated_records.append(rec)

    non_aug_df = remaining_df[~remaining_df["is_aug"]].reset_index(drop=True)

    # Step 4: Detect and isolate intra-class near-duplicates among non-aug images.
    intra_clusters = cluster_near_duplicates(non_aug_df)
    keep_indices: list[int] = []
    for cluster_id, idxs in enumerate(intra_clusters):
        sorted_idxs = sorted(
            idxs,
            key=lambda idx: (-int(non_aug_df.iloc[idx]["pixels"]), non_aug_df.iloc[idx]["filename"]),
        )
        canonical_idx = sorted_idxs[0]
        keep_indices.append(canonical_idx)
        canonical_path = non_aug_df.iloc[canonical_idx]["raw_path"]

        for dup_idx in sorted_idxs[1:]:
            rec = non_aug_df.iloc[dup_idx].to_dict()
            rec["isolation_category"] = "intra_class_near_duplicates"
            rec["isolation_reason"] = f"intra_class_near_duplicate_of:{canonical_path}"
            rec["cluster_id"] = f"intra_{cluster_id}"
            isolated_records.append(rec)

    clean_df = non_aug_df.iloc[sorted(keep_indices)].reset_index(drop=True)
    isolated_df = pd.DataFrame(isolated_records)
    return clean_df, removed_exact_df, isolated_df


def assign_stratified_splits(
    clean_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Assign deterministic class-stratified 70/15/15 splits."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    split_labels = [""] * len(clean_df)

    for cls_name in sorted(clean_df["class"].unique()):
        cls_indices = clean_df.index[clean_df["class"] == cls_name].to_numpy()
        shuffled = cls_indices.copy()
        rng.shuffle(shuffled)

        n_cls = len(shuffled)
        n_val = int(round(n_cls * val_ratio))
        n_test = int(round(n_cls * test_ratio))
        n_train = n_cls - n_val - n_test

        for idx in shuffled[:n_train]:
            split_labels[idx] = "train"
        for idx in shuffled[n_train : n_train + n_val]:
            split_labels[idx] = "val"
        for idx in shuffled[n_train + n_val :]:
            split_labels[idx] = "test"

    result = clean_df.copy()
    result["split"] = split_labels
    return result


def materialize_rgb_image(src_path: Path, dst_path: Path, original_mode: str, exif_orientation: int) -> str:
    """Copy or normalize an image to 3-channel RGB with EXIF orientation applied."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if original_mode == "RGB" and exif_orientation == 1:
        shutil.copy2(src_path, dst_path)
        return "copied_rgb_already_oriented"

    with Image.open(src_path) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode == "RGBA":
            background = Image.new("RGB", oriented.size, (255, 255, 255))
            background.paste(oriented, mask=oriented.split()[3])
            rgb_img = background
        elif oriented.mode != "RGB":
            rgb_img = oriented.convert("RGB")
        else:
            rgb_img = oriented

        if dst_path.suffix.lower() == ".png":
            rgb_img.save(dst_path, format="PNG")
        else:
            rgb_img.save(dst_path, format="JPEG", quality=95)

    actions = []
    if original_mode != "RGB":
        actions.append(f"converted_{original_mode}_to_RGB")
    if exif_orientation != 1:
        actions.append(f"exif_transposed_from_{exif_orientation}")
    return "+".join(actions) if actions else "resaved_rgb"


def reset_output_directories(processed_dir: Path, split_dirs: list[Path]) -> None:
    """Clear previously generated outputs in processed/train/val/test while preserving READMEs."""
    for target_dir in [processed_dir, *split_dirs]:
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            continue
        for item in target_dir.iterdir():
            if item.name == "README.md":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()


def verify_splits_on_disk(split_dirs: dict[str, Path], expected_total: int) -> dict[str, Any]:
    """Independently scan data/train, data/val, and data/test to verify zero leakage."""
    split_hashes: dict[str, set[str]] = {name: set() for name in split_dirs}
    split_dhashes: dict[str, list[tuple[int, int]]] = {name: [] for name in split_dirs}
    split_counts: dict[str, dict[str, int]] = {}
    aug_violations: list[str] = []
    non_rgb_violations: list[str] = []

    total_found = 0
    for split_name, split_dir in split_dirs.items():
        class_counts: dict[str, int] = {}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = sorted(p for p in class_dir.iterdir() if p.is_file())
            class_counts[class_dir.name] = len(files)
            total_found += len(files)
            for fp in files:
                if fp.name.startswith("aug_"):
                    aug_violations.append(str(fp))
                split_hashes[split_name].add(compute_sha256(fp))
                with Image.open(fp) as img:
                    if img.mode != "RGB":
                        non_rgb_violations.append(f"{fp}:{img.mode}")
                    exif = img.getexif()
                    ori = int(exif.get(274, 1)) if exif else 1
                    if ori != 1:
                        non_rgb_violations.append(f"{fp}:exif_{ori}")
                    oriented = ImageOps.exif_transpose(img)
                    split_dhashes[split_name].append(
                        (compute_dhash(oriented), compute_dhash(ImageOps.mirror(oriented)))
                    )
        split_counts[split_name] = class_counts

    # Cross-split exact hash overlaps
    exact_overlaps = {
        "train_val": len(split_hashes["train"] & split_hashes["val"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "val_test": len(split_hashes["val"] & split_hashes["test"]),
    }

    # Cross-split near-duplicate dHash <= 3 overlaps
    def count_cross_near_dups(list_a: list[tuple[int, int]], list_b: list[tuple[int, int]]) -> int:
        matches = 0
        for ha, _ in list_a:
            for hb, mb in list_b:
                if min(hamming_distance(ha, hb), hamming_distance(ha, mb)) <= NEAR_DUP_HAMMING_THRESHOLD:
                    matches += 1
        return matches

    near_overlaps = {
        "train_val": count_cross_near_dups(split_dhashes["train"], split_dhashes["val"]),
        "train_test": count_cross_near_dups(split_dhashes["train"], split_dhashes["test"]),
        "val_test": count_cross_near_dups(split_dhashes["val"], split_dhashes["test"]),
    }

    if total_found != expected_total:
        raise AssertionError(f"Expected {expected_total} split images on disk, found {total_found}")
    if aug_violations:
        raise AssertionError(f"Found aug_ files in splits: {aug_violations[:5]}")
    if non_rgb_violations:
        raise AssertionError(f"Found non-RGB/unoriented images in splits: {non_rgb_violations[:5]}")
    if any(v > 0 for v in exact_overlaps.values()):
        raise AssertionError(f"Cross-split SHA-256 overlap detected: {exact_overlaps}")
    if any(v > 0 for v in near_overlaps.values()):
        raise AssertionError(f"Cross-split near-duplicate overlap detected: {near_overlaps}")

    return {
        "verified_total_images": total_found,
        "split_class_counts": split_counts,
        "aug_files_in_splits": len(aug_violations),
        "non_rgb_or_unoriented_in_splits": len(non_rgb_violations),
        "cross_split_exact_sha256_overlaps": exact_overlaps,
        "cross_split_near_duplicate_dhash_le3_overlaps": near_overlaps,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Clean primary dataset and create leakage-free train/val/test splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to dataset_config.yaml (default: configs/dataset_config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute dataset cleaning, isolation, splitting, metadata export, and verification."""
    args = parse_args()
    config = load_config(args.config)

    paths_cfg = config.get("paths", {})
    datasets_cfg = config.get("datasets", {})
    splits_cfg = config.get("splits", {})

    raw_base_dir = Path(paths_cfg.get("raw_dir", "data/raw"))
    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    split_dirs = {
        "train": Path(paths_cfg.get("train_dir", "data/train")),
        "val": Path(paths_cfg.get("val_dir", "data/val")),
        "test": Path(paths_cfg.get("test_dir", "data/test")),
    }

    primary_cfg = datasets_cfg.get("primary", {})
    primary_subdir = primary_cfg.get("output_subdir") or primary_cfg.get("name", "eye-diseases-classification")
    primary_root = resolve_dataset_root(raw_base_dir, primary_subdir)

    train_ratio = float(splits_cfg.get("train", 0.70))
    val_ratio = float(splits_cfg.get("val", 0.15))
    test_ratio = float(splits_cfg.get("test", 0.15))
    seed = int(splits_cfg.get("random_seed", 42))

    logger.info("Scanning raw primary dataset (read-only): %s", primary_root)
    raw_df = scan_raw_images(primary_root)
    logger.info("Found %d raw images across %d classes.", len(raw_df), raw_df["class"].nunique())

    clean_df, removed_exact_df, isolated_df = clean_and_deduplicate(raw_df)
    split_df = assign_stratified_splits(clean_df, train_ratio, val_ratio, test_ratio, seed)

    reset_output_directories(processed_dir, list(split_dirs.values()))

    clean_root = processed_dir / "clean"
    isolated_root = processed_dir / "isolated"
    metadata_root = processed_dir / "metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)

    # Materialize clean dataset & train/val/test splits
    clean_actions: list[str] = []
    clean_paths: list[str] = []
    split_paths: list[str] = []

    for _, row in split_df.iterrows():
        src = Path(row["raw_path"])
        cls_name = row["class"]
        fname = row["filename"]
        clean_dst = clean_root / cls_name / fname
        split_dst = split_dirs[row["split"]] / cls_name / fname

        action = materialize_rgb_image(
            src,
            clean_dst,
            str(row["original_mode"]),
            int(row["exif_orientation"]),
        )
        split_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clean_dst, split_dst)

        clean_actions.append(action)
        clean_paths.append(str(clean_dst))
        split_paths.append(str(split_dst))

    split_df["clean_action"] = clean_actions
    split_df["clean_path"] = clean_paths
    split_df["split_path"] = split_paths

    # Materialize isolated images so they are physically separated for auditability
    isolated_paths: list[str] = []
    if not isolated_df.empty:
        for _, row in isolated_df.iterrows():
            src = Path(row["raw_path"])
            iso_dst = isolated_root / str(row["isolation_category"]) / str(row["class"]) / str(row["filename"])
            iso_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, iso_dst)
            isolated_paths.append(str(iso_dst))
        isolated_df["isolated_path"] = isolated_paths

    # Export metadata manifests
    export_cols = [
        "class",
        "split",
        "filename",
        "raw_path",
        "clean_path",
        "split_path",
        "original_format",
        "original_mode",
        "exif_orientation",
        "width",
        "height",
        "size_bytes",
        "sha256",
        "clean_action",
    ]
    split_df[export_cols].to_csv(metadata_root / "clean_manifest.csv", index=False)
    removed_exact_df.drop(columns=["dhash", "mirror_dhash"], errors="ignore").to_csv(
        metadata_root / "removed_exact_duplicates.csv", index=False
    )
    isolated_df.drop(columns=["dhash", "mirror_dhash"], errors="ignore").to_csv(
        metadata_root / "isolated_files_manifest.csv", index=False
    )

    # Independent on-disk verification
    verification = verify_splits_on_disk(split_dirs, expected_total=len(split_df))

    split_totals = {
        s: int((split_df["split"] == s).sum()) for s in ("train", "val", "test")
    }
    class_split_table = (
        split_df.groupby(["class", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    )
    class_split_table["total"] = class_split_table.sum(axis=1)

    summary = {
        "seed": seed,
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "raw_images_scanned": int(len(raw_df)),
        "exact_duplicates_removed": int(len(removed_exact_df)),
        "isolated_counts": (
            isolated_df["isolation_category"].value_counts().to_dict()
            if not isolated_df.empty
            else {}
        ),
        "clean_images_retained": int(len(split_df)),
        "rgba_converted_to_rgb": int((split_df["original_mode"] == "RGBA").sum()),
        "exif_transposed_count": int((split_df["exif_orientation"] != 1).sum()),
        "split_totals": split_totals,
        "per_class_splits": class_split_table.to_dict(orient="index"),
        "verification": verification,
    }
    with (metadata_root / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    logger.info(
        "Preparation complete: %d clean images -> train=%d, val=%d, test=%d. Verification passed.",
        len(split_df),
        split_totals["train"],
        split_totals["val"],
        split_totals["test"],
    )


if __name__ == "__main__":
    main()
