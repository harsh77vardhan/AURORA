# Scripts

This directory contains standalone utility scripts for project automation, data acquisition, EDA, dataset preparation, and verification.

- `download_datasets.py`: Downloads the baseline ODIR-5K retinal dataset (`datasets.baseline`) from Kaggle into `data/raw/odir-5k/`.
- `download_anterior_dataset.py`: Downloads the primary anterior-segment eye dataset (`datasets.primary`, `orvile/eye-diseases-classification`) from Kaggle into `data/raw/eye-diseases-classification/`.
- `run_eda.py`: Runs reproducible Exploratory Data Analysis (EDA) on the primary dataset (and baseline reference checks) and writes outputs to `reports/eda/`.
- `prepare_dataset.py`: Performs data cleaning (exact/near duplicate handling, `RGBA -> RGB`, EXIF normalization, isolating `aug_*` files) and generates leakage-free 70/15/15 splits in `data/train/`, `data/val/`, and `data/test/`.
- `verify_preprocessing.py`: Verifies CPU DataLoader batch generation, image readability, tensor shapes, and split isolation without model training.

- `audit_incoming_data.py`: Audits separate incoming images and optional existing reference datasets; writes manifests, duplicate candidates and a clinical/quality review sheet. See `docs/data_intake.md`. Does not assign clinical labels or training splits.

- `run_public_data_pipeline.py`: End-to-end pinned public acquisition, source-aware representation, global deduplication, research splits, RGB preparation, EDA and CPU batch verification. See `docs/public_data_pipeline.md`.

- `verify_overlap_audits.py`: Verifies exact/pixel overlap against the existing public inventory and sampled perceptual matches against brute force; publishes aggregate audit evidence. See `reports/overlap_audit/v1/README.md`.
