#!/usr/bin/env python3
"""CPU-only confounding-mitigation evaluation for AURORA datasets.

Measures how non-medical shortcut predictability (LogisticRegression and
DecisionTreeClassifier(max_depth=4) for 5-class and binary Normal-vs-Abnormal)
changes under lightweight preprocessing mitigations applied to `train` -> `val`
on both `v1` (`data/public_prepared/v1/` + `reports/public_data/v1/manifest.csv`)
and the original disk dataset (`data/{train,val}/`).

Strictly evaluates on `val` splits only; never touches any `test` split and
never retrains any CNN. Deterministic with seed=42.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLASSES_5 = ("Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis")
RAW_FEATURES = (
    "width",
    "height",
    "aspect_ratio",
    "min_side",
    "max_side",
    "size_bytes",
    "bytes_per_pixel",
    "brightness",
    "contrast",
    "edge_energy",
)
INTENSITY_FEATURES = ("brightness", "contrast", "edge_energy")
FILESIZE_FEATURES = ("size_bytes", "bytes_per_pixel")
Q85_FULL_FEATURES = (
    "size_bytes",
    "bytes_per_pixel",
    "brightness",
    "contrast",
    "edge_energy",
)
RANDOM_STATE = 42
TARGET_SIZE = 224


def _compute_intensity_features_from_rgb_array(arr_rgb: np.ndarray) -> dict[str, float]:
    """Compute brightness, contrast, edge_energy (at 128x128) and edge_energy_224."""
    # Luminance matching PIL convert("L") coefficients: 0.299 R + 0.587 G + 0.114 B
    gray_224 = (
        0.299 * arr_rgb[:, :, 0]
        + 0.587 * arr_rgb[:, :, 1]
        + 0.114 * arr_rgb[:, :, 2]
    ).astype(np.float32)

    edge_energy_224 = float(
        np.mean(np.diff(gray_224, axis=0) ** 2)
        + np.mean(np.diff(gray_224, axis=1) ** 2)
    )

    gray_128_img = Image.fromarray(np.clip(gray_224, 0, 255).astype(np.uint8), mode="L").resize(
        (128, 128), Image.Resampling.BILINEAR
    )
    arr_128 = np.asarray(gray_128_img, dtype=np.float32)
    edge_energy = float(
        np.mean(np.diff(arr_128, axis=0) ** 2)
        + np.mean(np.diff(arr_128, axis=1) ** 2)
    )
    return {
        "brightness": float(np.mean(arr_128)),
        "contrast": float(np.std(arr_128)),
        "edge_energy": edge_energy,
        "edge_energy_224": edge_energy_224,
    }


def _build_circular_mask(size: int = TARGET_SIZE, radius_ratio: float = 0.45) -> np.ndarray:
    """Return boolean mask (size, size) True inside centered circle."""
    yy, xx = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    radius = radius_ratio * size
    return ((xx - center) ** 2 + (yy - center) ** 2) <= (radius**2)


CIRCULAR_MASK_224 = _build_circular_mask(TARGET_SIZE, radius_ratio=0.45)


def _apply_circular_mean_mask(arr_rgb: np.ndarray) -> np.ndarray:
    """Mask outer border outside centered circle with inside-circle channel means."""
    masked = arr_rgb.copy()
    inside = CIRCULAR_MASK_224
    mean_rgb = arr_rgb[inside].mean(axis=0)
    masked[~inside] = np.clip(mean_rgb, 0, 255).astype(arr_rgb.dtype)
    return masked


def _downscale_upscale_rgb(arr_rgb: np.ndarray, low_size: int) -> np.ndarray:
    """Downscale 224x224 RGB array to low_size x low_size and upscale back to 224x224."""
    pil_img = Image.fromarray(arr_rgb, mode="RGB")
    down = pil_img.resize((low_size, low_size), Image.Resampling.BILINEAR)
    up = down.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(up, dtype=np.uint8)


def _jpeg_reencode_224(arr_rgb: np.ndarray, quality: int = 85) -> tuple[int, np.ndarray]:
    """Re-encode 224x224 RGB array as in-memory JPEG and return (size_bytes, decoded_rgb)."""
    buf = io.BytesIO()
    Image.fromarray(arr_rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    size_bytes = len(buf.getvalue())
    buf.seek(0)
    with Image.open(buf) as dec:
        decoded = np.asarray(dec.convert("RGB"), dtype=np.uint8)
    return size_bytes, decoded


def _jitter_and_blur_rgb(arr_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random downscale-upscale blur + brightness/contrast jitter."""
    out = arr_rgb
    if rng.random() < 0.7:
        low_size = int(rng.integers(48, 161))
        out = _downscale_upscale_rgb(out, low_size)
    b_factor = float(rng.uniform(0.75, 1.25))
    c_factor = float(rng.uniform(0.75, 1.25))
    f_arr = out.astype(np.float32)
    mean_val = float(np.mean(f_arr))
    f_arr = (f_arr - mean_val) * c_factor + mean_val * b_factor
    return np.clip(f_arr, 0.0, 255.0).astype(np.uint8)


def _process_single_image(
    img_path: Path,
    raw_meta: dict[str, Any],
    is_train: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Open one image once and extract features across all mitigation regimes."""
    with Image.open(img_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        sq_224 = img.crop((left, top, left + side, top + side)).resize(
            (TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR
        )
        arr_224 = np.asarray(sq_224, dtype=np.uint8)

    # b) Center-square 224x224
    feats_b = _compute_intensity_features_from_rgb_array(arr_224)

    # c) Circular / border masking
    arr_circ = _apply_circular_mean_mask(arr_224)
    feats_c = _compute_intensity_features_from_rgb_array(arr_circ)

    # d1) Matched 64x64 -> 224x224
    arr_64 = _downscale_upscale_rgb(arr_224, 64)
    feats_d64 = _compute_intensity_features_from_rgb_array(arr_64)
    mse_64 = float(np.mean((arr_224.astype(np.float32) - arr_64.astype(np.float32)) ** 2))
    psnr_64 = float(20.0 * math.log10(255.0 / math.sqrt(mse_64))) if mse_64 > 0 else 100.0

    # d2) Matched 112x112 -> 224x224
    arr_112 = _downscale_upscale_rgb(arr_224, 112)
    feats_d112 = _compute_intensity_features_from_rgb_array(arr_112)
    mse_112 = float(np.mean((arr_224.astype(np.float32) - arr_112.astype(np.float32)) ** 2))
    psnr_112 = float(20.0 * math.log10(255.0 / math.sqrt(mse_112))) if mse_112 > 0 else 100.0

    # e) JPEG Q=85 normalization
    q85_bytes, arr_q85 = _jpeg_reencode_224(arr_224, quality=85)
    feats_q85 = _compute_intensity_features_from_rgb_array(arr_q85)
    feats_q85["size_bytes"] = float(q85_bytes)
    feats_q85["bytes_per_pixel"] = float(q85_bytes) / float(TARGET_SIZE * TARGET_SIZE)

    # f) Training-time downscale-blur & jitter (applied to train only; val stays clean 224)
    if is_train:
        arr_jit = _jitter_and_blur_rgb(arr_224, rng)
        feats_f = _compute_intensity_features_from_rgb_array(arr_jit)
    else:
        feats_f = feats_b

    return {
        "label": raw_meta["label"],
        "binary_label": raw_meta["binary_label"],
        "source_id": raw_meta.get("source_id", ""),
        "min_side": float(raw_meta["min_side"]),
        "aspect_ratio": float(raw_meta["aspect_ratio"]),
        "raw": raw_meta["raw"],
        "b_center_square_224": feats_b,
        "c_circular_mask_224": feats_c,
        "d1_matched_64_to_224": feats_d64,
        "d2_matched_112_to_224": feats_d112,
        "e_jpeg_q85_224": feats_q85,
        "f_blur_jitter_train": feats_f,
        "detail_loss": {
            "edge_224_orig": feats_b["edge_energy_224"],
            "edge_224_d64": feats_d64["edge_energy_224"],
            "edge_224_d112": feats_d112["edge_energy_224"],
            "psnr_d64": psnr_64,
            "psnr_d112": psnr_112,
        },
    }


def load_v1_records(
    manifest_path: Path, prepared_dir: Path, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and process all research_retained train/val images from v1."""
    rng = np.random.default_rng(seed)
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("status") != "research_retained":
                continue
            split = raw.get("split", "")
            if split not in ("train", "val"):
                continue  # Never touch test
            width = float(raw["width"])
            height = float(raw["height"])
            size_bytes = float(raw["size_bytes"])
            min_side = min(width, height)
            max_side = max(width, height)
            aspect_ratio = width / height if height > 0 else 0.0
            label = raw["label"]
            raw_meta = {
                "label": label,
                "binary_label": "Normal" if label == "Normal" else "Abnormal",
                "source_id": raw.get("source_id", ""),
                "min_side": min_side,
                "aspect_ratio": aspect_ratio,
                "raw": {
                    "width": width,
                    "height": height,
                    "aspect_ratio": aspect_ratio,
                    "min_side": min_side,
                    "max_side": max_side,
                    "size_bytes": size_bytes,
                    "bytes_per_pixel": size_bytes / (width * height) if width * height > 0 else 0.0,
                    "brightness": float(raw["brightness"]),
                    "contrast": float(raw["contrast"]),
                    "edge_energy": float(raw["edge_energy"]),
                },
            }
            img_path = prepared_dir / raw["prepared_path"]
            rec = _process_single_image(img_path, raw_meta, is_train=(split == "train"), rng=rng)
            if split == "train":
                train_recs.append(rec)
            else:
                val_recs.append(rec)
    return train_recs, val_recs


def load_original_records(
    data_dir: Path, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and process all train/val images from original data/{train,val}/."""
    rng = np.random.default_rng(seed + 1)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}

    for split in ("train", "val"):
        split_dir = data_dir / split
        for label in CLASSES_5:
            class_dir = split_dir / label
            if not class_dir.is_dir():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if not img_path.is_file():
                    continue
                size_bytes = float(img_path.stat().st_size)
                with Image.open(img_path) as raw_img:
                    img = ImageOps.exif_transpose(raw_img)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    w, h = img.size
                    arr_orig = np.asarray(img, dtype=np.uint8)
                raw_int = _compute_intensity_features_from_rgb_array(arr_orig)
                min_side = float(min(w, h))
                max_side = float(max(w, h))
                aspect_ratio = float(w / h) if h > 0 else 0.0
                raw_meta = {
                    "label": label,
                    "binary_label": "Normal" if label == "Normal" else "Abnormal",
                    "source_id": "original",
                    "min_side": min_side,
                    "aspect_ratio": aspect_ratio,
                    "raw": {
                        "width": float(w),
                        "height": float(h),
                        "aspect_ratio": aspect_ratio,
                        "min_side": min_side,
                        "max_side": max_side,
                        "size_bytes": size_bytes,
                        "bytes_per_pixel": size_bytes / float(w * h) if w * h > 0 else 0.0,
                        "brightness": raw_int["brightness"],
                        "contrast": raw_int["contrast"],
                        "edge_energy": raw_int["edge_energy"],
                    },
                }
                rec = _process_single_image(
                    img_path, raw_meta, is_train=(split == "train"), rng=rng
                )
                splits[split].append(rec)
    return splits["train"], splits["val"]


def _eval_preds(
    y_true: list[str],
    y_pred: list[str],
    y_prob: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if is_binary and y_prob is not None and classes is not None and len(set(y_true)) == 2:
        pos_label = "Abnormal" if "Abnormal" in classes else str(classes[-1])
        pos_idx = int(np.where(classes == pos_label)[0][0])
        y_bin = [1 if y == pos_label else 0 for y in y_true]
        out["roc_auc"] = round(float(roc_auc_score(y_bin, y_prob[:, pos_idx])), 4)
    return out


def evaluate_feature_regime(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    regime_key: str,
    feature_names: tuple[str, ...],
    class_weight: str | None = None,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train LogReg & DT(max_depth=4) on regime_key features and evaluate on val."""
    x_tr = np.asarray(
        [[float(r[regime_key][f]) for f in feature_names] for r in train_recs],
        dtype=np.float64,
    )
    x_va = np.asarray(
        [[float(r[regime_key][f]) for f in feature_names] for r in val_recs],
        dtype=np.float64,
    )

    out: dict[str, Any] = {
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "features": list(feature_names),
        "class_weight": class_weight,
        "tasks": {},
    }

    for task_name, target_key, is_binary in (
        ("5_class", "label", False),
        ("binary_normal_vs_abnormal", "binary_label", True),
    ):
        y_tr = [str(r[target_key]) for r in train_recs]
        y_va = [str(r[target_key]) for r in val_recs]

        if len(set(y_tr)) < 2 or not y_va:
            out["tasks"][task_name] = {
                "skipped": True,
                "reason": "insufficient_classes_in_train" if len(set(y_tr)) < 2 else "empty_val",
                "train_class_counts": dict(sorted(Counter(y_tr).items())),
                "val_class_counts": dict(sorted(Counter(y_va).items())),
            }
            continue

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(x_tr, y_tr)
        maj = _eval_preds(y_va, dummy.predict(x_va).tolist(), is_binary=False)

        logreg = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, class_weight=class_weight, random_state=seed
                    ),
                ),
            ]
        )
        logreg.fit(x_tr, y_tr)
        lr_res = _eval_preds(
            y_va,
            logreg.predict(x_va).tolist(),
            y_prob=logreg.predict_proba(x_va),
            classes=logreg.named_steps["clf"].classes_,
            is_binary=is_binary,
        )

        tree = DecisionTreeClassifier(
            max_depth=4, class_weight=class_weight, random_state=seed
        )
        tree.fit(x_tr, y_tr)
        dt_res = _eval_preds(
            y_va,
            tree.predict(x_va).tolist(),
            y_prob=tree.predict_proba(x_va),
            classes=tree.classes_,
            is_binary=is_binary,
        )
        top_feats = sorted(
            (
                {"feature": fn, "importance": round(float(imp), 4)}
                for fn, imp in zip(feature_names, tree.feature_importances_)
                if imp > 0.0
            ),
            key=lambda x: x["importance"],
            reverse=True,
        )[:5]

        out["tasks"][task_name] = {
            "majority_baseline": maj,
            "logistic_regression": lr_res,
            "decision_tree_depth4": dt_res,
            "decision_tree_top_features": top_feats,
        }
    return out


def summarize_detail_loss(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify clinical detail loss under 64x64 and 112x112 downscale-upscale."""
    orig_e = np.asarray([r["detail_loss"]["edge_224_orig"] for r in recs], dtype=np.float64)
    d64_e = np.asarray([r["detail_loss"]["edge_224_d64"] for r in recs], dtype=np.float64)
    d112_e = np.asarray([r["detail_loss"]["edge_224_d112"] for r in recs], dtype=np.float64)
    psnr_64 = np.asarray([r["detail_loss"]["psnr_d64"] for r in recs], dtype=np.float64)
    psnr_112 = np.asarray([r["detail_loss"]["psnr_d112"] for r in recs], dtype=np.float64)
    return {
        "n_images": len(recs),
        "orig_mean_edge_energy_224": round(float(np.mean(orig_e)), 3),
        "matched_64_mean_edge_energy_224": round(float(np.mean(d64_e)), 3),
        "matched_64_edge_retention_ratio": round(float(np.mean(d64_e) / np.mean(orig_e)), 4),
        "matched_64_mean_psnr_db": round(float(np.mean(psnr_64)), 2),
        "matched_112_mean_edge_energy_224": round(float(np.mean(d112_e)), 3),
        "matched_112_edge_retention_ratio": round(float(np.mean(d112_e) / np.mean(orig_e)), 4),
        "matched_112_mean_psnr_db": round(float(np.mean(psnr_112)), 2),
    }


def summarize_aspect_ratio_and_eye_feasibility(
    v1_train: list[dict[str, Any]], v1_val: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute aspect-ratio clipping exposure and detector dependency status."""
    all_recs = v1_train + v1_val
    by_class: dict[str, dict[str, Any]] = {}
    for cls in CLASSES_5:
        sub = [r for r in all_recs if r["label"] == cls]
        extreme = [r for r in sub if r["aspect_ratio"] > 1.5 or r["aspect_ratio"] < (1.0 / 1.5)]
        by_class[cls] = {
            "n": len(sub),
            "n_extreme_ar_gt_1_5": len(extreme),
            "pct_extreme_ar": round(100.0 * len(extreme) / len(sub), 2) if sub else 0.0,
            "mean_aspect_ratio": round(float(np.mean([r["aspect_ratio"] for r in sub])), 3),
        }
    return {
        "v1_train_plus_val_n": len(all_recs),
        "aspect_ratio_by_class": by_class,
        "installed_eye_detectors": {
            "cv2_installed": importlib.util.find_spec("cv2") is not None,
            "mediapipe_installed": importlib.util.find_spec("mediapipe") is not None,
        },
    }


def run_all_evaluations(
    data_dir: Path,
    prepared_v1_dir: Path,
    manifest_path: Path,
    output_path: Path,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run all confounding-mitigation experiments and write JSON output."""
    t0 = time.perf_counter()
    v1_train, v1_val = load_v1_records(manifest_path, prepared_v1_dir, seed=seed)
    orig_train, orig_val = load_original_records(data_dir, seed=seed)

    def _run_suite(tr: list[dict[str, Any]], va: list[dict[str, Any]]) -> dict[str, Any]:
        tr_hi = [r for r in tr if r["min_side"] >= 224]
        va_hi = [r for r in va if r["min_side"] >= 224]
        return {
            "a_baseline_raw": evaluate_feature_regime(tr, va, "raw", RAW_FEATURES, seed=seed),
            "b_center_square_224": evaluate_feature_regime(
                tr, va, "b_center_square_224", INTENSITY_FEATURES, seed=seed
            ),
            "c_circular_mask_224": evaluate_feature_regime(
                tr, va, "c_circular_mask_224", INTENSITY_FEATURES, seed=seed
            ),
            "d1_matched_64_to_224": evaluate_feature_regime(
                tr, va, "d1_matched_64_to_224", INTENSITY_FEATURES, seed=seed
            ),
            "d2_matched_112_to_224": evaluate_feature_regime(
                tr, va, "d2_matched_112_to_224", INTENSITY_FEATURES, seed=seed
            ),
            "d3_highres_224plus_cropped": evaluate_feature_regime(
                tr_hi, va_hi, "b_center_square_224", INTENSITY_FEATURES, seed=seed
            ),
            "e1_jpeg_q85_filesize_only": evaluate_feature_regime(
                tr, va, "e_jpeg_q85_224", FILESIZE_FEATURES, seed=seed
            ),
            "e2_jpeg_q85_full": evaluate_feature_regime(
                tr, va, "e_jpeg_q85_224", Q85_FULL_FEATURES, seed=seed
            ),
            "f_train_blur_jitter_to_clean_val": evaluate_feature_regime(
                tr, va, "f_blur_jitter_train", INTENSITY_FEATURES, seed=seed
            ),
        }

    # Class-aware sampling (balanced class weights) on v1
    class_aware_v1 = {
        "a_baseline_raw_balanced": evaluate_feature_regime(
            v1_train, v1_val, "raw", RAW_FEATURES, class_weight="balanced", seed=seed
        ),
        "b_center_square_224_balanced": evaluate_feature_regime(
            v1_train,
            v1_val,
            "b_center_square_224",
            INTENSITY_FEATURES,
            class_weight="balanced",
            seed=seed,
        ),
        "e2_jpeg_q85_full_balanced": evaluate_feature_regime(
            v1_train,
            v1_val,
            "e_jpeg_q85_224",
            Q85_FULL_FEATURES,
            class_weight="balanced",
            seed=seed,
        ),
    }

    # Source-aware cross-source validation on v1
    v1_tr_pri = [r for r in v1_train if r["source_id"] == "primary"]
    v1_va_pri = [r for r in v1_val if r["source_id"] == "primary"]
    v1_tr_mob = [r for r in v1_train if r["source_id"] == "mobile"]
    v1_va_mob = [r for r in v1_val if r["source_id"] == "mobile"]

    source_aware_v1: dict[str, Any] = {}
    for pair_name, tr_sub, va_sub in (
        ("primary_train_to_primary_val", v1_tr_pri, v1_va_pri),
        ("primary_train_to_mobile_val", v1_tr_pri, v1_va_mob),
        ("mobile_train_to_mobile_val", v1_tr_mob, v1_va_mob),
        ("mobile_train_to_primary_val", v1_tr_mob, v1_va_pri),
    ):
        source_aware_v1[pair_name] = {
            "a_baseline_raw": evaluate_feature_regime(
                tr_sub, va_sub, "raw", RAW_FEATURES, seed=seed
            ),
            "b_center_square_224": evaluate_feature_regime(
                tr_sub, va_sub, "b_center_square_224", INTENSITY_FEATURES, seed=seed
            ),
            "e2_jpeg_q85_full": evaluate_feature_regime(
                tr_sub, va_sub, "e_jpeg_q85_224", Q85_FULL_FEATURES, seed=seed
            ),
        }

    elapsed = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "random_state": seed,
        "runtime_seconds": elapsed,
        "evaluation_policy": {
            "test_split_touched": False,
            "evaluation_split": "val_only",
            "cnn_retrained": False,
        },
        "v1_mitigations": _run_suite(v1_train, v1_val),
        "original_disk_mitigations": _run_suite(orig_train, orig_val),
        "v1_clinical_detail_loss": summarize_detail_loss(v1_val),
        "v1_highres_224plus_class_counts": {
            "train": dict(sorted(Counter(r["label"] for r in v1_train if r["min_side"] >= 224).items())),
            "val": dict(sorted(Counter(r["label"] for r in v1_val if r["min_side"] >= 224).items())),
        },
        "original_highres_224plus_class_counts": {
            "train": dict(sorted(Counter(r["label"] for r in orig_train if r["min_side"] >= 224).items())),
            "val": dict(sorted(Counter(r["label"] for r in orig_val if r["min_side"] >= 224).items())),
        },
        "v1_class_aware_sampling": class_aware_v1,
        "v1_source_aware_validation": source_aware_v1,
        "standardized_eye_region_feasibility": summarize_aspect_ratio_and_eye_feasibility(
            v1_train, v1_val
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AURORA confounding mitigations.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--prepared-v1-dir", type=Path, default=Path("data/public_prepared/v1")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("reports/public_data/v1/manifest.csv")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/bias_audit/confounding_mitigation_metrics.json"),
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    report = run_all_evaluations(
        data_dir=args.data_dir,
        prepared_v1_dir=args.prepared_v1_dir,
        manifest_path=args.manifest,
        output_path=args.output,
        seed=args.seed,
    )
    print(f"Completed in {report['runtime_seconds']}s -> {args.output}")
    for suite_name in ("v1_mitigations", "original_disk_mitigations"):
        print(f"\n=== {suite_name} ===")
        for reg, res in report[suite_name].items():
            b = res["tasks"]["binary_normal_vs_abnormal"]
            c = res["tasks"]["5_class"]
            b_str = (
                f"SKIPPED ({b['reason']})"
                if b.get("skipped")
                else f"DT acc={b['decision_tree_depth4']['accuracy']} auc={b['decision_tree_depth4'].get('roc_auc')} (LR acc={b['logistic_regression']['accuracy']}, maj={b['majority_baseline']['accuracy']})"
            )
            c_str = (
                f"SKIPPED ({c['reason']})"
                if c.get("skipped")
                else f"DT acc={c['decision_tree_depth4']['accuracy']} (maj={c['majority_baseline']['accuracy']})"
            )
            print(f"[{reg}] n={res['n_train']}/{res['n_val']} | Bin {b_str} | 5-cls {c_str}")


if __name__ == "__main__":
    main()
