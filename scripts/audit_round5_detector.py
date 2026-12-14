"""Audit the real detector manifest and measure development-only shortcut baselines."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from run_eye_detector_pilot import validate_schema
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aurora.quality.detector.data import EyeDetectionDataset, load_records
from aurora.quality.quality_metrics import measure


def _features(image):
    metrics = measure(image, 96)
    width, height = image.size
    thumb = np.asarray(image.convert("RGB").resize((24, 24), Image.Resampling.BILINEAR))
    border = np.concatenate((thumb[:3].reshape(-1, 3), thumb[-3:].reshape(-1, 3),
                             thumb[3:-3, :3].reshape(-1, 3), thumb[3:-3, -3:].reshape(-1, 3)))
    return [
        np.log(width), np.log(height), np.log(width / height),
        metrics["brightness"], metrics["contrast"], np.log1p(metrics["sharpness"]),
        *border.mean(axis=0), *border.std(axis=0),
    ]


def _development_audit(features, labels, sources):
    result = {}
    train_x = np.asarray(features["train"])
    val_x = np.asarray(features["validation"])
    train_y = np.array(labels["train"])
    truth = np.array(labels["validation"])
    for name, positions in {"geometry": slice(0, 3), "photometry": slice(3, 6),
                            "border": slice(6, None), "combined": slice(None)}.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
        model.fit(train_x[:, positions], train_y)
        probs = model.predict_proba(val_x[:, positions])[:, 1]
        prediction = probs >= 0.5
        result[name] = {"accuracy": accuracy_score(truth, prediction),
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "roc_auc": roc_auc_score(truth, probs),
                        "accuracy_by_source": {
                            source: accuracy_score(truth[mask], prediction[mask])
                            for source in sorted(set(sources["validation"]))
                            if (mask := np.array(sources["validation"]) == source).any()
                        }}
    prior = defaultdict(list)
    for source, label in zip(sources["train"], train_y, strict=True):
        prior[source].append(label)
    probs = np.array([np.mean(prior.get(source, train_y)) for source in sources["validation"]])
    result["source_only"] = {"accuracy": accuracy_score(truth, probs >= 0.5),
                             "roc_auc": roc_auc_score(truth, probs)}
    result["majority_accuracy"] = accuracy_score(truth, np.full_like(truth, train_y.mean() >= 0.5))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    digest = sha256(args.manifest.read_bytes()).hexdigest()
    if digest != args.expected_sha256:
        parser.error("Manifest SHA-256 differs from the pinned delivery")
    validate_schema(args.manifest, Path("docs/IMAGE_QUALITY_ANNOTATION.schema.json"))
    records = load_records(args.manifest)
    inventory = {path.name for path in args.images.iterdir() if path.is_file()}
    expected = {record.image_id for record in records}
    if inventory != expected:
        parser.error(f"Flat inventory differs: {len(expected - inventory)} missing, {len(inventory - expected)} extra")
    features, labels, sources = defaultdict(list), defaultdict(list), defaultdict(list)
    counts = {}
    errors = Counter()
    decoded = 0
    for split in sorted({record.split for record in records}):
        dataset = EyeDetectionDataset(args.manifest, args.images, split=split, image_size=96)
        cohorts = defaultdict(Counter)
        for record in dataset.records:
            count = cohorts[record.source_id]
            count["records"] += 1
            count["synthetic" if record.synthetic else "authentic_manifest_flag"] += 1
            count[f"present_{record.eye_present}"] += 1
            count[f"review_{record.reviewer_agreement}"] += 1
            count[f"modality_{record.capture_modality}"] += 1
            box = record.eye_bbox_xyxy is not None
            count["box"] += box
            if record.reviewer_agreement != "disagreed":
                count["candidate_presence_targets"] += record.eye_present != "unknown"
                count["candidate_localizability_targets"] += (
                    box or record.eye_present == "no" or (
                        record.eye_present == "yes" and record.capture_modality == "full_face"
                    )
                )
                count["candidate_box_targets"] += box
            count["missing_subject"] += record.patient_group is None
            count["missing_duplicate_group"] += record.duplicate_group is None
            if record.eye_closed != "unknown":
                count[f"closed_{record.eye_closed}"] += 1
            try:
                image = dataset.read_image(record)
            except (OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError) as error:
                errors[f"{split}/{record.source_id}/{type(error).__name__}"] += 1
                continue
            decoded += 1
            count["decoded"] += 1
            if split in {"train", "validation"} and record.eye_present in {"yes", "no"}:
                features[split].append(_features(image))
                labels[split].append(int(record.eye_present == "yes"))
                sources[split].append(record.source_id)
        loaded = dataset[0]
        assert tuple(loaded["image"].shape) == (3, 96, 96)
        counts[split] = {source: dict(count) for source, count in sorted(cohorts.items())}
    if sha256(args.manifest.read_bytes()).hexdigest() != digest:
        parser.error("Manifest changed during audit")
    print(json.dumps({
        "manifest_sha256": digest, "records": len(records), "decoded": decoded,
        "flat_images": len(inventory), "decode_errors": errors, "by_split_source": counts,
        "development_counts": {split: len(items) for split, items in labels.items()},
        "shortcut_results_unreviewed_delivery_labels": _development_audit(features, labels, sources),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
