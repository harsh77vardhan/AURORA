"""Run reproducible Exploratory Data Analysis (EDA) for AURORA datasets.

This script inspects the PRIMARY anterior eye dataset configured under
``datasets.primary`` in ``configs/dataset_config.yaml`` (and collects a brief
read-only reference summary for the BASELINE ODIR-5K dataset). It does not
modify any raw dataset files, perform preprocessing, or train models.

Outputs are written under ``reports/eda/``:
    - ``eda_summary.json``: Complete structured metrics and quality findings.
    - ``class_distribution.csv``: Per-class counts, percentages, and imbalance stats.
    - ``duplicates_summary.csv``: Exact (SHA-256) and near-duplicate (dHash) groups.
    - ``class_distribution.png``: Class distribution bar chart.
    - ``sample_images_grid.png``: Reproducible sample grid across all classes.
    - ``image_resolution_analysis.png``: Dimensions, aspect ratio, and file size plots.

Usage:
    python scripts/run_eda.py
    python scripts/run_eda.py --config configs/dataset_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_CONFIG_PATH = Path("configs/dataset_config.yaml")
DEFAULT_OUTPUT_DIR = Path("reports/eda")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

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

    # Handle datasets nested inside a single top-level extracted folder.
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
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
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


def inspect_primary_dataset(
    dataset_root: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect all classes, images, metadata, and corruption status in primary dataset."""
    records: list[dict[str, Any]] = []
    corrupted: list[dict[str, Any]] = []
    unusual_files: list[dict[str, Any]] = []

    class_dirs = sorted(p for p in dataset_root.iterdir() if p.is_dir())
    root_files = sorted(p for p in dataset_root.iterdir() if p.is_file())
    for rf in root_files:
        unusual_files.append(
            {
                "path": str(rf),
                "reason": "unexpected_file_at_dataset_root",
                "size_bytes": rf.stat().st_size,
            }
        )

    for class_dir in class_dirs:
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_dir():
                continue
            ext = file_path.suffix.lower()
            size_bytes = file_path.stat().st_size

            if ext not in IMAGE_EXTENSIONS:
                unusual_files.append(
                    {
                        "path": str(file_path),
                        "class": class_name,
                        "reason": f"non_image_extension:{ext or 'none'}",
                        "size_bytes": size_bytes,
                    }
                )
                continue

            if size_bytes == 0:
                corrupted.append(
                    {
                        "path": str(file_path),
                        "class": class_name,
                        "error": "zero_byte_file",
                    }
                )
                continue

            sha256 = compute_sha256(file_path)
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img_loaded:
                    img_loaded.load()
                    pil_format = img_loaded.format or "UNKNOWN"
                    mode = img_loaded.mode
                    width, height = img_loaded.size
                    dhash = compute_dhash(img_loaded)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted.append(
                    {
                        "path": str(file_path),
                        "class": class_name,
                        "error": str(exc),
                    }
                )
                continue

            channels = len(mode) if mode in {"L", "RGB", "RGBA", "CMYK"} else (1 if mode == "P" else 0)
            records.append(
                {
                    "class": class_name,
                    "filename": file_path.name,
                    "relative_path": str(file_path),
                    "extension": ext,
                    "pil_format": pil_format,
                    "mode": mode,
                    "channels": channels,
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "aspect_ratio": round(width / height, 4) if height else 0.0,
                    "size_kb": round(size_bytes / 1024.0, 2),
                    "sha256": sha256,
                    "dhash": dhash,
                }
            )

    return pd.DataFrame(records), corrupted, unusual_files


def analyze_duplicates(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Detect exact SHA-256 duplicates and exact/near dHash duplicates."""
    dup_rows: list[dict[str, Any]] = []

    sha_groups = df.groupby("sha256")
    exact_groups = 0
    exact_extra_files = 0
    exact_cross_class_groups = 0
    for sha, group in sha_groups:
        if len(group) > 1:
            exact_groups += 1
            exact_extra_files += len(group) - 1
            classes = sorted(group["class"].unique().tolist())
            is_cross_class = len(classes) > 1
            if is_cross_class:
                exact_cross_class_groups += 1
            dup_rows.append(
                {
                    "type": "exact_sha256",
                    "signature": sha[:16],
                    "count": len(group),
                    "classes": ", ".join(classes),
                    "cross_class": is_cross_class,
                    "sample_paths": " | ".join(group["relative_path"].head(4).tolist()),
                }
            )

    dhash_groups = df.groupby("dhash")
    dhash_exact_groups = 0
    dhash_exact_extra_files = 0
    dhash_cross_class_groups = 0
    for dhash_val, group in dhash_groups:
        if len(group) > 1:
            dhash_exact_groups += 1
            dhash_exact_extra_files += len(group) - 1
            classes = sorted(group["class"].unique().tolist())
            is_cross_class = len(classes) > 1
            if is_cross_class:
                dhash_cross_class_groups += 1
            dup_rows.append(
                {
                    "type": "perceptual_dhash_0",
                    "signature": f"{dhash_val:016x}",
                    "count": len(group),
                    "classes": ", ".join(classes),
                    "cross_class": is_cross_class,
                    "sample_paths": " | ".join(group["relative_path"].head(4).tolist()),
                }
            )

    # Near-duplicate scan (Hamming distance <= 3) among unique perceptual hashes.
    unique_hashes = df[["dhash", "class", "relative_path"]].drop_duplicates(subset=["dhash"])
    hashes_list = unique_hashes["dhash"].tolist()
    classes_list = unique_hashes["class"].tolist()
    near_pairs = 0
    near_cross_class_pairs = 0
    for i in range(len(hashes_list)):
        h_i = hashes_list[i]
        c_i = classes_list[i]
        for j in range(i + 1, len(hashes_list)):
            dist = hamming_distance(h_i, hashes_list[j])
            if 0 < dist <= 3:
                near_pairs += 1
                if c_i != classes_list[j]:
                    near_cross_class_pairs += 1

    copy_name_count = int(df["filename"].str.contains(r"\(\d+\)", regex=True).sum())

    summary = {
        "exact_sha256_duplicate_groups": exact_groups,
        "exact_sha256_redundant_files": exact_extra_files,
        "exact_sha256_cross_class_groups": exact_cross_class_groups,
        "perceptual_dhash0_groups": dhash_exact_groups,
        "perceptual_dhash0_redundant_files": dhash_exact_extra_files,
        "perceptual_dhash0_cross_class_groups": dhash_cross_class_groups,
        "near_duplicate_dhash_le3_hash_pairs": near_pairs,
        "near_duplicate_dhash_le3_cross_class_pairs": near_cross_class_pairs,
        "filenames_with_parenthetical_suffix": copy_name_count,
    }
    return summary, pd.DataFrame(dup_rows)


def compute_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-class counts, shares, and imbalance metrics."""
    counts = df["class"].value_counts().sort_values(ascending=False)
    total = int(counts.sum())
    max_count = int(counts.max())
    min_count = int(counts.min())

    rows = []
    for cls_name, count in counts.items():
        count_int = int(count)
        rows.append(
            {
                "class": cls_name,
                "count": count_int,
                "percentage": round(100.0 * count_int / total, 2),
                "ratio_to_majority": round(count_int / max_count, 3),
                "ratio_to_minority": round(count_int / min_count, 2),
                "deficit_from_majority": max_count - count_int,
            }
        )
    return pd.DataFrame(rows)


def inspect_baseline_odir5k(raw_base_dir: Path, baseline_cfg: dict[str, Any]) -> dict[str, Any]:
    """Gather a read-only reference summary for the baseline ODIR-5K dataset."""
    subdir = baseline_cfg.get("output_subdir", "odir-5k")
    baseline_dir = raw_base_dir / subdir
    if not baseline_dir.exists():
        return {"present": False, "path": str(baseline_dir)}

    ann_file = baseline_dir / baseline_cfg.get("annotations_file", "full_df.csv")
    summary: dict[str, Any] = {
        "present": True,
        "path": str(baseline_dir),
        "role": baseline_cfg.get("role", "baseline"),
        "modality": baseline_cfg.get("modality", "retinal_fundus"),
    }
    if ann_file.exists():
        ann_df = pd.read_csv(ann_file)
        summary["annotations_file"] = str(ann_file)
        summary["annotation_rows"] = int(len(ann_df))
        summary["annotation_columns"] = list(ann_df.columns)
    preprocessed_dir = baseline_dir / "preprocessed_images"
    if preprocessed_dir.exists():
        summary["preprocessed_image_files"] = sum(
            1 for p in preprocessed_dir.iterdir() if p.is_file()
        )
    return summary


def plot_class_distribution(dist_df: pd.DataFrame, output_path: Path) -> None:
    """Create and save class distribution bar chart."""
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    palette = ["#2b5c8f", "#3a7ca5", "#5c9ead", "#d9822b", "#b84a39"]
    colors = palette[: len(dist_df)]

    bars = ax.bar(dist_df["class"], dist_df["count"], color=colors, edgecolor="#1f2933", linewidth=0.8)
    mean_count = dist_df["count"].mean()
    ax.axhline(mean_count, color="#475569", linestyle="--", linewidth=1.2, label=f"Mean ({mean_count:.0f} images)")

    for bar, (_, row) in zip(bars, dist_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 12,
            f"{row['count']}\n({row['percentage']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
        )

    imbalance_ratio = dist_df["count"].max() / dist_df["count"].min()
    ax.set_title(
        "AURORA Primary Anterior Dataset — Class Distribution\n"
        f"(Total: {int(dist_df['count'].sum())} images | Max/Min Imbalance Ratio: {imbalance_ratio:.2f}x)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Eye Condition Class", fontsize=10.5)
    ax.set_ylabel("Number of Images", fontsize=10.5)
    ax.set_ylim(0, dist_df["count"].max() * 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_sample_grid(
    df: pd.DataFrame,
    output_path: Path,
    seed: int = 42,
    samples_per_class: int = 4,
) -> None:
    """Create a reproducible grid of sample images from every class."""
    classes = sorted(df["class"].unique().tolist())
    rng = random.Random(seed)

    fig, axes = plt.subplots(
        len(classes),
        samples_per_class,
        figsize=(samples_per_class * 3.2, len(classes) * 2.8),
        dpi=150,
    )
    if len(classes) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cls_name in enumerate(classes):
        cls_df = df[df["class"] == cls_name]
        paths = cls_df["relative_path"].tolist()
        chosen = rng.sample(paths, min(samples_per_class, len(paths)))
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(chosen):
                continue
            img_path = Path(chosen[col_idx])
            with Image.open(img_path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                w, h = img.size
            ax.imshow(rgb)
            prefix = f"{cls_name} | " if col_idx == 0 else ""
            ax.set_title(f"{prefix}{img_path.name} ({w}x{h})", fontsize=8.5, pad=4)

    fig.suptitle(
        f"Representative Anterior Eye Samples by Class (seed={seed})",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path)
    plt.close(fig)


def plot_resolution_analysis(df: pd.DataFrame, output_path: Path) -> None:
    """Create multi-panel visualization of resolution, aspect ratio, file size, and modes."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=150)

    classes = sorted(df["class"].unique().tolist())
    colors = ["#2b5c8f", "#d9822b", "#3a7ca5", "#5c9ead", "#b84a39"]

    # Panel 1: Width vs Height scatter by class
    ax_scatter = axes[0, 0]
    for cls_name, color in zip(classes, colors):
        sub = df[df["class"] == cls_name]
        ax_scatter.scatter(
            sub["width"],
            sub["height"],
            alpha=0.55,
            s=18,
            label=cls_name,
            color=color,
        )
    ax_scatter.set_title("Image Dimensions (Width vs. Height)", fontweight="bold")
    ax_scatter.set_xlabel("Width (px)")
    ax_scatter.set_ylabel("Height (px)")
    ax_scatter.grid(True, linestyle=":", alpha=0.5)
    ax_scatter.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Aspect ratio distribution
    ax_aspect = axes[0, 1]
    clipped_ar = df["aspect_ratio"].clip(upper=3.0)
    ax_aspect.hist(clipped_ar, bins=30, color="#3a7ca5", edgecolor="#1f2933", alpha=0.85)
    ax_aspect.axvline(1.0, color="#b84a39", linestyle="--", linewidth=1.2, label="Square (1.0)")
    ax_aspect.axvline(df["aspect_ratio"].median(), color="#111827", linestyle="-.", linewidth=1.2, label=f"Median ({df['aspect_ratio'].median():.2f})")
    ax_aspect.set_title("Aspect Ratio (Width / Height, clipped at 3.0)", fontweight="bold")
    ax_aspect.set_xlabel("Aspect Ratio")
    ax_aspect.set_ylabel("Image Count")
    ax_aspect.grid(axis="y", linestyle=":", alpha=0.5)
    ax_aspect.legend(fontsize=8.5)

    # Panel 3: File size (KB) boxplot by class
    ax_size = axes[1, 0]
    box_data = [df[df["class"] == c]["size_kb"].values for c in classes]
    ax_size.boxplot(box_data, tick_labels=classes, showfliers=False)
    ax_size.set_title("File Size Distribution by Class (outliers hidden)", fontweight="bold")
    ax_size.set_xlabel("Class")
    ax_size.set_ylabel("File Size (KB)")
    ax_size.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 4: Color mode & PIL format counts
    ax_meta = axes[1, 1]
    mode_counts = df["mode"].value_counts()
    format_counts = df["pil_format"].value_counts()
    labels = [f"Mode: {m}" for m in mode_counts.index] + [f"Format: {f}" for f in format_counts.index]
    values = list(mode_counts.values) + list(format_counts.values)
    y_pos = np.arange(len(labels))
    bars = ax_meta.barh(y_pos, values, color="#5c9ead", edgecolor="#1f2933")
    ax_meta.set_yticks(y_pos)
    ax_meta.set_yticklabels(labels, fontsize=9.5)
    ax_meta.invert_yaxis()
    for bar, val in zip(bars, values):
        ax_meta.text(val + 25, bar.get_y() + bar.get_height() / 2.0, str(val), va="center", fontsize=9)
    ax_meta.set_xlim(0, max(values) * 1.15)
    ax_meta.set_title("Color Mode & Decoded Image Format Counts", fontweight="bold")
    ax_meta.set_xlabel("Image Count")
    ax_meta.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle("AURORA Primary Anterior Dataset — Image Properties Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path)
    plt.close(fig)


def summarize_statistics(df: pd.DataFrame, corrupted: list[dict[str, Any]], unusual: list[dict[str, Any]], dup_summary: dict[str, Any], dist_df: pd.DataFrame, baseline_summary: dict[str, Any], dataset_root: Path) -> dict[str, Any]:
    """Assemble structured JSON summary for downstream reporting."""
    ar = df["aspect_ratio"]
    return {
        "primary_dataset": {
            "resolved_root": str(dataset_root),
            "total_valid_images": int(len(df)),
            "num_classes": int(df["class"].nunique()),
            "classes": dist_df.to_dict(orient="records"),
            "imbalance_ratio_max_min": round(float(dist_df["count"].max() / dist_df["count"].min()), 3),
            "file_extensions": {k: int(v) for k, v in Counter(df["extension"]).items()},
            "pil_formats": {k: int(v) for k, v in Counter(df["pil_format"]).items()},
            "color_modes": {k: int(v) for k, v in Counter(df["mode"]).items()},
            "dimensions": {
                "width": {
                    "min": int(df["width"].min()),
                    "p25": float(df["width"].quantile(0.25)),
                    "median": float(df["width"].median()),
                    "mean": round(float(df["width"].mean()), 2),
                    "p75": float(df["width"].quantile(0.75)),
                    "max": int(df["width"].max()),
                },
                "height": {
                    "min": int(df["height"].min()),
                    "p25": float(df["height"].quantile(0.25)),
                    "median": float(df["height"].median()),
                    "mean": round(float(df["height"].mean()), 2),
                    "p75": float(df["height"].quantile(0.75)),
                    "max": int(df["height"].max()),
                },
                "unique_resolutions_count": int(df[["width", "height"]].drop_duplicates().shape[0]),
                "top_5_resolutions": [
                    {"width": int(w), "height": int(h), "count": int(c)}
                    for (w, h), c in df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()
                ],
                "images_below_224px_min_side": int(((df["width"] < 224) | (df["height"] < 224)).sum()),
            },
            "aspect_ratio": {
                "min": round(float(ar.min()), 4),
                "median": round(float(ar.median()), 4),
                "mean": round(float(ar.mean()), 4),
                "max": round(float(ar.max()), 4),
                "landscape_gt_1_05": int((ar > 1.05).sum()),
                "near_square_0_95_to_1_05": int(((ar >= 0.95) & (ar <= 1.05)).sum()),
                "portrait_lt_0_95": int((ar < 0.95).sum()),
            },
            "file_size_kb": {
                "min": round(float(df["size_kb"].min()), 2),
                "median": round(float(df["size_kb"].median()), 2),
                "mean": round(float(df["size_kb"].mean()), 2),
                "max": round(float(df["size_kb"].max()), 2),
                "total_mb": round(float(df["size_kb"].sum() / 1024.0), 2),
            },
            "per_class_resolution_summary": [
                {
                    "class": cls,
                    "count": int(len(g)),
                    "aug_prefixed_count": int(g["filename"].str.startswith("aug_").sum()),
                    "lt_100px_both_sides": int(((g["width"] < 100) & (g["height"] < 100)).sum()),
                    "png_rgba_count": int((g["pil_format"] == "PNG").sum()),
                    "mean_w": round(float(g["width"].mean()), 1),
                    "mean_h": round(float(g["height"].mean()), 1),
                    "min_w": int(g["width"].min()),
                    "min_h": int(g["height"].min()),
                    "max_w": int(g["width"].max()),
                    "max_h": int(g["height"].max()),
                    "median_ar": round(float(g["aspect_ratio"].median()), 3),
                    "mean_size_kb": round(float(g["size_kb"].mean()), 2),
                }
                for cls, g in df.groupby("class")
            ],
            "data_quality": {
                "corrupted_count": len(corrupted),
                "corrupted_files": corrupted,
                "unusual_files_count": len(unusual),
                "unusual_files": unusual,
                "aug_prefixed_total": int(df["filename"].str.startswith("aug_").sum()),
                "duplicates": dup_summary,
            },
        },
        "baseline_dataset_reference": baseline_summary,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run reproducible EDA for AURORA datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Relative path to dataset_config.yaml (default: configs/dataset_config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Relative output directory for EDA artifacts (default: reports/eda).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute complete EDA pipeline."""
    args = parse_args()
    config = load_config(args.config)

    paths_cfg = config.get("paths", {})
    datasets_cfg = config.get("datasets", {})
    splits_cfg = config.get("splits", {})

    raw_base_dir = Path(paths_cfg.get("raw_dir", "data/raw"))
    primary_cfg = datasets_cfg.get("primary", {})
    baseline_cfg = datasets_cfg.get("baseline", {})
    seed = int(splits_cfg.get("random_seed", 42))

    primary_subdir = primary_cfg.get("output_subdir") or primary_cfg.get("name", "eye-diseases-classification")
    primary_root = resolve_dataset_root(raw_base_dir, primary_subdir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Inspecting primary dataset at: %s", primary_root)

    df, corrupted, unusual = inspect_primary_dataset(primary_root)
    if df.empty:
        raise RuntimeError(f"No valid images found in primary dataset: {primary_root}")

    dist_df = compute_class_distribution(df)
    dup_summary, dup_df = analyze_duplicates(df)
    baseline_summary = inspect_baseline_odir5k(raw_base_dir, baseline_cfg)
    summary = summarize_statistics(df, corrupted, unusual, dup_summary, dist_df, baseline_summary, primary_root)

    # Save structured tabular & JSON outputs
    dist_df.to_csv(args.output_dir / "class_distribution.csv", index=False)
    df.drop(columns=["dhash"]).to_csv(args.output_dir / "image_metadata.csv", index=False)
    dup_df.to_csv(args.output_dir / "duplicates_summary.csv", index=False)
    with (args.output_dir / "eda_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Generate visualizations
    plot_class_distribution(dist_df, args.output_dir / "class_distribution.png")
    plot_sample_grid(df, args.output_dir / "sample_images_grid.png", seed=seed, samples_per_class=4)
    plot_resolution_analysis(df, args.output_dir / "image_resolution_analysis.png")

    logger.info("EDA complete. Outputs written to: %s", args.output_dir)


if __name__ == "__main__":
    main()
