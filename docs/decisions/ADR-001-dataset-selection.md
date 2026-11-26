# ADR-001: Dual-Dataset Strategy — ODIR-5K Baseline & Anterior Eye Primary Dataset

- **Status:** Accepted
- **Date:** 2026-11-27

## Context

AURORA's vision is a smartphone-based eye screening system in which a user captures an image of the **anterior segment** of the eye using a standard mobile camera and receives risk screening and clinical referral guidance.

During initial project setup, **ODIR-5K** (`andrewmvd/ocular-disease-recognition-odir5k`) was acquired via Kaggle. However, ODIR-5K consists exclusively of clinical **retinal fundus photographs** captured with specialized fundus cameras, which differ fundamentally in anatomy, viewpoint, lighting, and optics from normal smartphone anterior eye photographs.

## Decision

1. **Retain ODIR-5K as a baseline/reference dataset (`datasets.baseline`)**:
   - **Purpose:** Retinal AI baseline experimentation and pipeline verification only.
   - **Constraint:** ODIR-5K must **not** be used as AURORA's final production screening dataset.
2. **Adopt `orvile/eye-diseases-classification` as the primary anterior eye dataset (`datasets.primary`)**:
   - **Upstream Source:** *"Image Dataset on Eye Diseases Classification (Uveitis, Conjunctivitis, Cataract, Eyelid) with Symptoms and SMOTE Validation"* (Bitto & Ahmed, 2024, Mendeley Data DOI: `10.17632/n9zp473wfw.1`), medically reviewed by an ophthalmology specialist from Bangladesh Eye Hospital.
   - **License:** `CC BY 4.0`.
   - **Classes:** `Cataract` (544), `Conjunctivitis` (357), `Eyelid` (525), `Uveitis` (223), `Normal` (649) — 2,298 raw external/anterior-segment `.jpg` images.

## Rationale

- Matches AURORA's anterior-segment / external eye modality (visible lens opacity, conjunctival redness, eyelid abnormalities, anterior inflammation, and healthy eyes).
- Publicly available and reproducibly downloadable via the existing Kaggle API workflow (`scripts/download_anterior_dataset.py`).
- Includes open `CC BY 4.0` licensing and documented medical validation.

## Known Limitations & Consequences

- Images in the upstream dataset were web-sourced and clinically reviewed rather than uniformly captured from a single smartphone camera protocol; therefore, future phases will still require domain-specific smartphone-captured validation data and careful quality/out-of-distribution checks before any clinical deployment.
- Both datasets are declared cleanly in `configs/dataset_config.yaml` under `datasets.baseline` and `datasets.primary`.
