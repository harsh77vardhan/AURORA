#!/usr/bin/env python3
"""CPU-only shortcut-bias audit for AURORA datasets.

Evaluates whether non-medical image metadata and quality proxy features
(dimensions, aspect ratio, file size, compression density, brightness, contrast,
edge energy, and optional source_id) can predict 5-class disease labels or
binary Normal-vs-Abnormal labels without looking at clinical content.

Strictly evaluates on `val` splits (and `GroupKFold` on `v1` `train` only);
never touches any `test` split.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, ImageStat
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLASSES_5 = ("Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis")
NUMERIC_FEATURES = (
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
RESOLUTION_BANDS = ("under_100px", "100_to_223px", "224px_or_more")
RANDOM_STATE = 42


def resolution_band_for_min_side(min_side: int) -> str:
    """Return canonical resolution band matching aurora.public_data.pipeline."""
    if min_side < 100:
        return "under_100px"
    if min_side < 224:
        return "100_to_223px"
    return "224px_or_more"


def normalize_resolution_band(band: str, min_side: int) -> str:
    """Normalize resolution band labels (supporting below_100px alias)."""
    if band == "below_100px":
        return "under_100px"
    if band in RESOLUTION_BANDS:
        return band
    return resolution_band_for_min_side(min_side)


def extract_image_metadata_features(image_path: Path) -> dict[str, Any]:
    """Extract non-medical metadata and quality proxy features from an image file."""
    size_bytes = int(image_path.stat().st_size)
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        gray = img.convert("L").resize((128, 128))
        stats = ImageStat.Stat(gray)
        arr = np.asarray(gray, dtype=np.float32)
        edge_energy = float(
            np.mean(np.diff(arr, axis=0) ** 2) + np.mean(np.diff(arr, axis=1) ** 2)
        )
        brightness = float(stats.mean[0])
        contrast = float(stats.stddev[0])

    min_side = min(width, height)
    max_side = max(width, height)
    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / height) if height > 0 else 0.0,
        "min_side": float(min_side),
        "max_side": float(max_side),
        "size_bytes": float(size_bytes),
        "bytes_per_pixel": float(size_bytes / (width * height)) if width * height > 0 else 0.0,
        "brightness": brightness,
        "contrast": contrast,
        "edge_energy": edge_energy,
        "resolution_band": resolution_band_for_min_side(min_side),
    }


def load_directory_split(split_dir: Path) -> list[dict[str, Any]]:
    """Load non-medical features for all images in a class-subdirectory split."""
    rows: list[dict[str, Any]] = []
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    for label in CLASSES_5:
        class_dir = split_dir / label
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file():
                continue
            feats = extract_image_metadata_features(img_path)
            feats["label"] = label
            feats["binary_label"] = "Normal" if label == "Normal" else "Abnormal"
            feats["path"] = str(img_path)
            rows.append(feats)
    return rows


def load_v1_manifest_splits(manifest_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `research_retained` train and val rows from v1 manifest (never test)."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("status") != "research_retained":
                continue
            split = raw.get("split", "")
            if split not in ("train", "val"):
                continue  # Strictly never touch test
            width = float(raw["width"])
            height = float(raw["height"])
            size_bytes = float(raw["size_bytes"])
            min_side = min(width, height)
            max_side = max(width, height)
            label = raw["label"]
            row = {
                "image_id": raw.get("image_id", ""),
                "group_id": raw.get("group_id", "") or raw.get("image_id", ""),
                "source_id": raw.get("source_id", ""),
                "label": label,
                "binary_label": "Normal" if label == "Normal" else "Abnormal",
                "width": width,
                "height": height,
                "aspect_ratio": width / height if height > 0 else 0.0,
                "min_side": min_side,
                "max_side": max_side,
                "size_bytes": size_bytes,
                "bytes_per_pixel": size_bytes / (width * height) if width * height > 0 else 0.0,
                "brightness": float(raw["brightness"]),
                "contrast": float(raw["contrast"]),
                "edge_energy": float(raw["edge_energy"]),
                "resolution_band": normalize_resolution_band(
                    raw.get("resolution_band", ""), int(min_side)
                ),
            }
            if split == "train":
                train_rows.append(row)
            else:
                val_rows.append(row)
    return train_rows, val_rows


def build_high_res_subset(rows: list[dict[str, Any]], min_side_px: int = 224) -> list[dict[str, Any]]:
    """Filter rows to higher-resolution images with min(width, height) >= min_side_px."""
    return [r for r in rows if r["min_side"] >= min_side_px]


def build_resolution_balanced_subset(
    rows: list[dict[str, Any]], seed: int = RANDOM_STATE
) -> list[dict[str, Any]]:
    """Balance Normal vs Abnormal counts within each resolution_band."""
    rng = np.random.default_rng(seed)
    balanced: list[dict[str, Any]] = []
    for band in RESOLUTION_BANDS:
        band_rows = [r for r in rows if r["resolution_band"] == band]
        normals = [r for r in band_rows if r["binary_label"] == "Normal"]
        abnormals = [r for r in band_rows if r["binary_label"] == "Abnormal"]
        n_keep = min(len(normals), len(abnormals))
        if n_keep == 0:
            continue
        norm_idx = sorted(rng.choice(len(normals), size=n_keep, replace=False).tolist())
        abn_idx = sorted(rng.choice(len(abnormals), size=n_keep, replace=False).tolist())
        balanced.extend(normals[i] for i in norm_idx)
        balanced.extend(abnormals[i] for i in abn_idx)
    return balanced


def _build_design_matrix(rows: list[dict[str, Any]], include_source: bool) -> list[list[Any]]:
    """Build list-of-lists feature matrix without requiring pandas."""
    matrix: list[list[Any]] = []
    for r in rows:
        vec: list[Any] = [float(r[col]) for col in NUMERIC_FEATURES]
        if include_source:
            vec.append(str(r.get("source_id", "")))
        matrix.append(vec)
    return matrix


def _make_preprocessor(include_source: bool, scale_numeric: bool) -> ColumnTransformer:
    num_idx = list(range(len(NUMERIC_FEATURES)))
    transformers: list[tuple[str, Any, list[int]]] = [
        ("num", StandardScaler() if scale_numeric else "passthrough", num_idx)
    ]
    if include_source:
        transformers.append(
            ("src", OneHotEncoder(handle_unknown="ignore"), [len(NUMERIC_FEATURES)])
        )
    return ColumnTransformer(transformers=transformers)


def _evaluate_predictions(
    y_true: list[str],
    y_pred: list[str],
    y_prob: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    result: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
    }
    if is_binary and y_prob is not None and classes is not None and len(set(y_true)) == 2:
        pos_label = "Abnormal" if "Abnormal" in classes else str(classes[-1])
        pos_idx = int(np.where(classes == pos_label)[0][0])
        y_true_bin = [1 if y == pos_label else 0 for y in y_true]
        result["roc_auc"] = round(float(roc_auc_score(y_true_bin, y_prob[:, pos_idx])), 4)
    return result


def evaluate_regime(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    include_source: bool = False,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train shortcut baselines on train_rows and evaluate on val_rows."""
    x_train = np.asarray(_build_design_matrix(train_rows, include_source), dtype=object)
    x_val = np.asarray(_build_design_matrix(val_rows, include_source), dtype=object)

    results: dict[str, Any] = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "include_source_id": include_source,
        "train_class_counts": dict(sorted(Counter(r["label"] for r in train_rows).items())),
        "val_class_counts": dict(sorted(Counter(r["label"] for r in val_rows).items())),
        "train_binary_counts": dict(sorted(Counter(r["binary_label"] for r in train_rows).items())),
        "val_binary_counts": dict(sorted(Counter(r["binary_label"] for r in val_rows).items())),
        "tasks": {},
    }

    for task_name, target_key, is_binary in (
        ("5_class", "label", False),
        ("binary_normal_vs_abnormal", "binary_label", True),
    ):
        y_train = [str(r[target_key]) for r in train_rows]
        y_val = [str(r[target_key]) for r in val_rows]

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(x_train, y_train)
        dummy_pred = dummy.predict(x_val).tolist()

        logreg = Pipeline(
            steps=[
                ("prep", _make_preprocessor(include_source=include_source, scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        logreg.fit(x_train, y_train)
        logreg_pred = logreg.predict(x_val).tolist()
        logreg_prob = logreg.predict_proba(x_val)

        tree = Pipeline(
            steps=[
                ("prep", _make_preprocessor(include_source=include_source, scale_numeric=False)),
                ("clf", DecisionTreeClassifier(max_depth=4, random_state=seed)),
            ]
        )
        tree.fit(x_train, y_train)
        tree_pred = tree.predict(x_val).tolist()
        tree_prob = tree.predict_proba(x_val)

        task_out: dict[str, Any] = {
            "majority_baseline": _evaluate_predictions(y_val, dummy_pred, is_binary=False),
            "logistic_regression": _evaluate_predictions(
                y_val,
                logreg_pred,
                y_prob=logreg_prob,
                classes=logreg.named_steps["clf"].classes_,
                is_binary=is_binary,
            ),
            "decision_tree_depth4": _evaluate_predictions(
                y_val,
                tree_pred,
                y_prob=tree_prob,
                classes=tree.named_steps["clf"].classes_,
                is_binary=is_binary,
            ),
        }

        # Record top decision tree feature importances for interpretability
        feature_names = list(NUMERIC_FEATURES)
        if include_source:
            src_ohe = tree.named_steps["prep"].named_transformers_["src"]
            feature_names.extend([f"source_id={cat}" for cat in src_ohe.categories_[0]])
        importances = tree.named_steps["clf"].feature_importances_
        top_feats = sorted(
            (
                {"feature": fname, "importance": round(float(imp), 4)}
                for fname, imp in zip(feature_names, importances)
                if imp > 0.0
            ),
            key=lambda item: item["importance"],
            reverse=True,
        )
        task_out["decision_tree_top_features"] = top_feats[:5]
        results["tasks"][task_name] = task_out

    return results


def run_grouped_cv_check(
    train_rows: list[dict[str, Any]],
    include_source: bool = False,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run GroupKFold(n_splits=5) on v1 train only, grouped by group_id."""
    x_all = np.asarray(_build_design_matrix(train_rows, include_source), dtype=object)
    groups = np.asarray([str(r["group_id"]) for r in train_rows])
    gkf = GroupKFold(n_splits=n_splits)

    cv_out: dict[str, Any] = {
        "n_samples": len(train_rows),
        "n_unique_groups": len(set(groups.tolist())),
        "n_splits": n_splits,
        "include_source_id": include_source,
        "tasks": {},
    }

    for task_name, target_key, is_binary in (
        ("5_class", "label", False),
        ("binary_normal_vs_abnormal", "binary_label", True),
    ):
        y_all = np.asarray([str(r[target_key]) for r in train_rows])
        logreg_accs, logreg_f1s, logreg_aucs = [], [], []
        tree_accs, tree_f1s, tree_aucs = [], [], []

        for tr_idx, va_idx in gkf.split(x_all, y_all, groups):
            x_tr, x_va = x_all[tr_idx], x_all[va_idx]
            y_tr, y_va = y_all[tr_idx].tolist(), y_all[va_idx].tolist()

            logreg = Pipeline(
                steps=[
                    ("prep", _make_preprocessor(include_source=include_source, scale_numeric=True)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            )
            logreg.fit(x_tr, y_tr)
            lr_m = _evaluate_predictions(
                y_va,
                logreg.predict(x_va).tolist(),
                y_prob=logreg.predict_proba(x_va),
                classes=logreg.named_steps["clf"].classes_,
                is_binary=is_binary,
            )
            logreg_accs.append(lr_m["accuracy"])
            logreg_f1s.append(lr_m["macro_f1"])
            if "roc_auc" in lr_m:
                logreg_aucs.append(lr_m["roc_auc"])

            tree = Pipeline(
                steps=[
                    ("prep", _make_preprocessor(include_source=include_source, scale_numeric=False)),
                    ("clf", DecisionTreeClassifier(max_depth=4, random_state=seed)),
                ]
            )
            tree.fit(x_tr, y_tr)
            dt_m = _evaluate_predictions(
                y_va,
                tree.predict(x_va).tolist(),
                y_prob=tree.predict_proba(x_va),
                classes=tree.named_steps["clf"].classes_,
                is_binary=is_binary,
            )
            tree_accs.append(dt_m["accuracy"])
            tree_f1s.append(dt_m["macro_f1"])
            if "roc_auc" in dt_m:
                tree_aucs.append(dt_m["roc_auc"])

        def _summary(vals: list[float]) -> dict[str, float]:
            return {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

        task_res: dict[str, Any] = {
            "logistic_regression": {
                "accuracy": _summary(logreg_accs),
                "macro_f1": _summary(logreg_f1s),
            },
            "decision_tree_depth4": {
                "accuracy": _summary(tree_accs),
                "macro_f1": _summary(tree_f1s),
            },
        }
        if logreg_aucs:
            task_res["logistic_regression"]["roc_auc"] = _summary(logreg_aucs)
        if tree_aucs:
            task_res["decision_tree_depth4"]["roc_auc"] = _summary(tree_aucs)
        cv_out["tasks"][task_name] = task_res

    return cv_out


def run_audit(
    data_dir: Path,
    manifest_path: Path,
    output_path: Path,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run all 4 shortcut-bias regimes + GroupKFold check and write JSON report."""
    orig_train = load_directory_split(data_dir / "train")
    orig_val = load_directory_split(data_dir / "val")

    v1_train, v1_val = load_v1_manifest_splits(manifest_path)
    v1_highres_train = build_high_res_subset(v1_train, min_side_px=224)
    v1_highres_val = build_high_res_subset(v1_val, min_side_px=224)

    v1_balanced_train = build_resolution_balanced_subset(v1_train, seed=seed)
    v1_balanced_val = build_resolution_balanced_subset(v1_val, seed=seed)

    report: dict[str, Any] = {
        "random_state": seed,
        "features": {
            "numeric": list(NUMERIC_FEATURES),
            "categorical_optional": ["source_id"],
        },
        "evaluation_policy": {
            "test_split_touched": False,
            "evaluation_split": "val_only",
            "grouped_cv_split": "v1_train_only",
        },
        "regimes": {
            "1_original_baseline_disk": evaluate_regime(
                orig_train, orig_val, include_source=False, seed=seed
            ),
            "2a_v1_expanded_no_source": evaluate_regime(
                v1_train, v1_val, include_source=False, seed=seed
            ),
            "2b_v1_expanded_with_source": evaluate_regime(
                v1_train, v1_val, include_source=True, seed=seed
            ),
            "3a_v1_high_res_224plus_no_source": evaluate_regime(
                v1_highres_train, v1_highres_val, include_source=False, seed=seed
            ),
            "3b_v1_high_res_224plus_with_source": evaluate_regime(
                v1_highres_train, v1_highres_val, include_source=True, seed=seed
            ),
            "4a_v1_resolution_balanced_no_source": evaluate_regime(
                v1_balanced_train, v1_balanced_val, include_source=False, seed=seed
            ),
            "4b_v1_resolution_balanced_with_source": evaluate_regime(
                v1_balanced_train, v1_balanced_val, include_source=True, seed=seed
            ),
        },
        "grouped_cv_v1_train": {
            "no_source_id": run_grouped_cv_check(
                v1_train, include_source=False, n_splits=5, seed=seed
            ),
            "with_source_id": run_grouped_cv_check(
                v1_train, include_source=True, n_splits=5, seed=seed
            ),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AURORA dataset shortcut-bias audit.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("reports/public_data/v1/manifest.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/bias_audit/shortcut_bias_metrics.json")
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    report = run_audit(args.data_dir, args.manifest, args.output, seed=args.seed)
    print(f"Wrote shortcut-bias metrics to {args.output}")
    for name, res in report["regimes"].items():
        bin_res = res["tasks"]["binary_normal_vs_abnormal"]
        cls_res = res["tasks"]["5_class"]
        print(
            f"[{name}] n_train={res['n_train']}, n_val={res['n_val']} | "
            f"5-class DT acc={cls_res['decision_tree_depth4']['accuracy']} "
            f"(maj={cls_res['majority_baseline']['accuracy']}) | "
            f"Binary DT acc={bin_res['decision_tree_depth4']['accuracy']} "
            f"(auc={bin_res['decision_tree_depth4'].get('roc_auc')}, "
            f"maj={bin_res['majority_baseline']['accuracy']})"
        )


if __name__ == "__main__":
    main()
