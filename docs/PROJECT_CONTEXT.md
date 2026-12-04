# AURORA Project Context

**Project:** AURORA — Automated Unified Retinal & Ocular Recognition Assistant  
**Evidence Tags Used Across Documentation:**
- `[VERIFIED]` Directly observed in repository code, configs, reports, or tool output on this branch.
- `[REPORTED]` Stated in project handbook (`AURORA_Project_Handbook.pdf`) or user/maintainer specifications.
- `[INFERRED]` Reasonable technical deduction from verified evidence.
- `[UNKNOWN]` Not established on this branch (e.g., clinical validity, external smartphone metrics).

---

## 1. Mission & Non-Diagnostic Scope

`[REPORTED]` / `[VERIFIED]` AURORA is a research project exploring **smartphone-based anterior eye screening and referral support**. A user captures a close-up photo of the front (anterior segment) of one eye on a standard mobile camera and answers short symptom questions to receive plain-language next-step guidance.

> **Critical Boundary:** AURORA is **NOT clinically validated**, **NOT a medical diagnostic device**, and **NOT a replacement for an ophthalmologist or optometrist**.

### Target User Journey `[REPORTED]` / `[VERIFIED]`

The intended end-to-end screening workflow spans:
1. **Language selection:** Hindi (`hi`) and English (`en`) support (implemented in the standalone frontend PWA).
2. **Symptom collection:** Structured questions covering duration, pain, vision changes, injury, and visible symptoms.
3. **Guided smartphone eye capture:** Framing guidance for close-up anterior eye photography.
4. **Image quality assessment (planned):** Automated checks for focus/blur, lighting, framing, and anterior-eye presence before model inference.
5. **Normal vs. abnormal screening & visible condition assessment (planned):** Experimental classification across visible anterior patterns (`Normal`, `Cataract`, `Conjunctivitis`, `Eyelid`, `Uveitis`).
6. **Uncertainty / abstention handling (planned):** Confidence calibration and out-of-distribution (OOD) / non-eye rejection so poor or ambiguous inputs yield `UNABLE TO ASSESS` rather than a forced guess.
7. **Medical risk assessment (planned):** Assignment into four triage bands:
   - `GREEN` — Low Risk
   - `YELLOW` — Moderate Risk
   - `RED` — High Risk
   - `UNABLE TO ASSESS` — Photo/input cannot be safely assessed
   - **Rule:** Risk assessment must **NEVER** depend solely on disease classification probabilities; it must combine symptom red flags, image eligibility/uncertainty, and calibrated model outputs.
8. **Next steps, referral, and report generation:** Actionable guidance, regional clinical referral lookup (currently placeholder only), and downloadable plain-text report.

---

## 2. Dataset Strategy & Provenance

`[VERIFIED]` As established in [ADR-001](decisions/ADR-001-dataset-selection.md) and configured in [`configs/dataset_config.yaml`](../configs/dataset_config.yaml):

### 2.1 `datasets.baseline` — ODIR-5K (Excluded from Anterior Pipeline)
- **Source:** `andrewmvd/ocular-disease-recognition-odir5k` (`data/raw/odir-5k/`).
- **Modality:** Clinical **retinal fundus** photography (`6,392` rows/images in `full_df.csv` and `preprocessed_images/`).
- **Role:** Reference/baseline benchmark only. Excluded from the anterior-segment pipeline because fundus optics and anatomy do not match smartphone external eye photography.

### 2.2 `datasets.primary` — Eye Diseases Classification (`orvile/eye-diseases-classification`)
- **Upstream Source:** Bitto & Ahmed (2024), Mendeley Data DOI `10.17632/n9zp473wfw.1`, license `CC BY 4.0`, downloaded via Kaggle (`data/raw/eye-diseases-classification/`).
- **Cleaning & Leakage-Free Splits (`scripts/prepare_dataset.py`, seed `42`):**
  - `2,298` raw images -> `-1` exact SHA-256 duplicate (`Cataract/534.JPG`), `-4` cross-class near-duplicate conflicts (`Conjunctivitis` vs. `Uveitis`), `-339` remaining `aug_*` pre-augmented files, `-67` intra-class near-duplicates (`dHash <= 3`).
  - **Clean canonical dataset:** **`1,887`** RGB EXIF-normalized images split deterministically (`70% / 15% / 15%`) into **`1,321` train / `283` val / `283` test** across 5 classes:
    - `Normal`: `649` (`455` train / `97` val / `97` test)
    - `Eyelid`: `386` (`270` train / `58` val / `58` test)
    - `Cataract`: `351` (`245` train / `53` val / `53` test)
    - `Conjunctivitis`: `314` (`220` train / `47` val / `47` test)
    - `Uveitis`: `187` (`131` train / `28` val / `28` test)
- **Candidate Expansion Datasets Reviewed (Phase 1):** Five public datasets were evaluated in [dataset_review.md](dataset_review.md) and rejected for direct merge on this branch due to pulled-down eyelid capture confounds, synthetic noise, or unclear licensing. *(Note: `origin/main` at `992ab9b` subsequently introduced a separate `v1` public data audit pipeline; see [CURRENT_STATUS.md](CURRENT_STATUS.md).)*

---

## 3. Critical Dataset & Domain Limitations (On This Branch)

`[VERIFIED]` Before trusting any model trained on `data/train|val|test`, account for four major limitations documented in [eda_report.md](eda_report.md) and [data_cleaning_report.md](data_cleaning_report.md):

1. **Severe `Normal`-Class Resolution & Aspect-Ratio Confounding:**
   - **100% (`649/649`)** of `Normal` images are small square thumbnails (`41×41` to `89×89 px`, mean `56.2×56.2 px`, median aspect ratio `1.000`, mean `3.60 KB`).
   - Pathological classes average `201.6–351.6 px` wide with median aspect ratios `1.252–1.412` (`Conjunctivitis` has `0` images `<100×100 px`).
   - Upscaling to `224×224` with letterbox padding creates an obvious **upscaling-blur / square-thumbnail shortcut** that can cause high-resolution healthy smartphone photos to be misclassified as diseased.
2. **Missing Non-Eye & Unusable Image Classes:** No non-eye, severely blurred, dark, or occluded images exist in the cleaned dataset to train/test rejection gates.
3. **Missing Patient & Source IDs:** Upstream folders lack patient identifiers, leaving residual patient or camera-source leakage risk even after `dHash <= 3` deduplication.
4. **No External Smartphone Evaluation Dataset:** Upstream images are web-sourced and medically reviewed rather than captured via a uniform smartphone protocol; real mobile camera performance is `[UNKNOWN]`.

---

## 4. Hardware, Environment & Governance Policies

- **Owner Machine:** `[VERIFIED]` ASUS VivoBook, AMD Ryzen 5, 16 GB RAM, no dedicated GPU, Linux CachyOS, Fish shell (`source .venv/bin/activate.fish`).
- **Training Policy:** `[USER CONSTRAINT]` Avoid prolonged local CPU training; offload substantial training runs to Google Colab or Kaggle GPUs.
- **Data & Privacy Policy:** `[VERIFIED]` Public datasets only in tracked pipelines; never commit personal eye photos, raw datasets, checkpoints, or API keys. Keep personal browser checks strictly in tab memory with zero persistence or telemetry.
