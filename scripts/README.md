# Scripts

This directory contains standalone utility scripts for project automation, data acquisition, EDA, dataset preparation, verification, training, evaluation, and CLI inference.

## Running Scripts

Scripts import the `aurora` package from `src/aurora/`, so running them requires either an editable installation (`pip install -e .`) or setting `PYTHONPATH=src` (for example, `PYTHONPATH=src python scripts/predict.py path/to/eye_image.jpg`).

## Available Scripts

- `download_datasets.py`: Downloads the baseline ODIR-5K retinal dataset (`datasets.baseline`) from Kaggle into `data/raw/odir-5k/`.
- `download_anterior_dataset.py`: Downloads the primary anterior-segment eye dataset (`datasets.primary`, `orvile/eye-diseases-classification`) from Kaggle into `data/raw/eye-diseases-classification/`.
- `run_eda.py`: Runs reproducible Exploratory Data Analysis (EDA) on the primary dataset and writes outputs to `reports/eda/`.
- `prepare_dataset.py`: Performs data cleaning (`RGBA -> RGB`, EXIF normalization, duplicate & `aug_*` isolation) and generates leakage-free 70/15/15 splits in `data/train/`, `data/val/`, and `data/test/`.
- `verify_preprocessing.py`: Verifies CPU DataLoader batch generation, image readability, tensor shapes, and split isolation without model training.
- `train_baseline.py`: Trains and evaluates the baseline `MobileNetV3-Large` model using `configs/training_config.yaml` (supports `--config` and `--max-batches`).
- `evaluate_model.py`: Evaluates a saved model checkpoint on `val` or `test` splits (`--config`, `--checkpoint`, `--split`) and generates reports in `reports/model/`.
- `predict.py`: Runs single-image anterior eye risk screening inference from the CLI using the evaluation preprocessing transforms and a saved checkpoint (`python scripts/predict.py <image_path> [--config configs/training_config.yaml] [--checkpoint models/checkpoints/best_model.pt]`), printing the top predicted class, confidence percentage, and per-class softmax probabilities.
- `audit_incoming_data.py`: Audits separate incoming images and optional existing reference datasets; writes manifests, duplicate candidates, and a clinical/quality review sheet. See `docs/data_intake.md`. Does not assign clinical labels or training splits.
- `run_public_data_pipeline.py`: End-to-end pinned public acquisition, source-aware representation, global deduplication, research splits, RGB preparation, EDA, and CPU batch verification. See `docs/public_data_pipeline.md`.
- `verify_overlap_audits.py`: Verifies exact/pixel overlap against the existing public inventory and sampled perceptual matches against brute force; publishes aggregate audit evidence. See `reports/overlap_audit/v1/README.md`.
- `run_shortcut_bias_audit.py`: Runs lightweight CPU-only non-medical shortcut baselines (logistic regression & shallow decision tree on image dimensions, aspect ratio, file size, brightness, contrast, blur, and source) on `val` splits to quantify dataset shortcut availability. See `docs/DATASET_BIAS_REPORT.md`.
- `build_candidate_manifests.py`: Generates 6 versioned experimental candidate dataset manifests (`reports/candidate_datasets/v1/variants/*.csv`) and leakage/resolution summaries. See `docs/CANDIDATE_DATASET_VARIANTS.md`.
- `evaluate_confounding_mitigation.py`: Evaluates cropping, masking, resolution matching, JPEG `Q=85` normalization, and training-time blur/jitter mitigations on `val` splits without retraining the CNN. See `docs/CONFOUNDING_MITIGATION_REPORT.md`.
- `run_gpu_training_pipeline.py`: Reproducible two-stage (frozen + progressive fine-tuning) Colab/Kaggle GPU training workflow with `--smoke-test` synthetic CPU mode, class weighting, binary sensitivity/specificity, and SHA-256 export manifest. See `docs/GPU_TRAINING_WORKFLOW.md`.
- `build_eye_localization_dataset.py`: Safely extracts pinned eye-localization/negative archives (`configs/localization_data.json`), combines them with `aurora_public_v1`, runs exact + flip-aware dHash deduplication and group-aware splitting, and writes flat images + Codex v1 JSONL (`data/localization_prepared/v1/annotations.jsonl`).
- `validate_eye_localization_dataset.py`: Validates `data/localization_prepared/v1/annotations.jsonl` against Codex's v1 JSONL schema, disk SHA-256 checksums, EXIF dimensions, and cross-split leakage rules, and writes `reports/localization_v1/summary.json` and review package CSVs.
