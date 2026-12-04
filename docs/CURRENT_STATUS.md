# AURORA Current Status (Phase 4.1 Stabilization)

**Branch:** `stabilize/phase-4.1-repo-handover` (branched from local `main` `b976e3d`)  
**Disclaimer:** AURORA is **NOT clinically validated**. All ML metrics below are internal research checks on cleaned public web images and must **not** be interpreted as clinical diagnostic reliability.

---

## 1. Git Branch Divergence & Stabilization State `[VERIFIED]`

- **Local `main` (`b976e3d`)** is **4 commits ahead and 5 commits behind** `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`).
  - Local commits `75fcd2c..b976e3d` built the standalone bilingual PWA in `frontend/`.
  - Uncommitted Phase 4 ML baseline work in the working tree added `src/aurora/models/`, `configs/training_config.yaml`, `scripts/{train_baseline,evaluate_model,predict}.py`, `tests/test_models.py`, `experiments/aurora_mobilenet_v3_large_baseline/`, `reports/model/`, and `docs/model_baseline_report.md`.
- **`stabilize/phase-4.1-repo-handover`** was created from local `b976e3d` so all local PWA + Phase 4 ML baseline work is preserved safely without discarding or force-merging anything.
- **What exists on unmerged `origin/main` (`992ab9b`) `[VERIFIED]`:**
  - Code & configs: `src/aurora/public_data/`, `configs/public_data.json`, `configs/data_sources.json`, `configs/public_preprocessing_config.yaml`, `requirements-data.txt`
  - Scripts & tests: `scripts/{audit_incoming_data,run_public_data_pipeline,verify_overlap_audits}.py`, `tests/{test_intake_audit,test_public_data_pipeline}.py`
  - Docs & reports: `docs/{healthy_eye_data_audit,data_intake,data_phase_status,public_data_card,public_data_pipeline}.md`, `reports/overlap_audit/v1/`, `reports/public_source_metadata/`, `reports/public_data/v1/`
  - Reported scope on `origin/main`: **`2,951` canonical images** across `orvile/eye-diseases-classification`, `orvile/mobile-eye-diseases-classification`, and `revengerdna/conjunctivitis-dataset`, including **`1,020` `Normal` images** (`372` with shortest side `>= 224 px`)—which reduces, but does not eliminate, `Normal` resolution confounding.
  - **Action required:** Reconciling `stabilize/phase-4.1-repo-handover` with `origin/main` (`992ab9b`) is a mandatory upcoming integration step (see [ENGINEERING_HANDOVER.md](ENGINEERING_HANDOVER.md)).

---

## 2. Data & Preprocessing Pipeline Status `[VERIFIED]`

- **Primary splits on this branch:** `1,887` clean RGB images (`1,321` train / `283` val / `283` test) in `data/{train,val,test}/` (gitignored; generated locally by `scripts/prepare_dataset.py`).
- **Preprocessing (`src/aurora/data/`, `configs/preprocessing_config.yaml`):** `224×224` letterbox RGB, ImageNet normalization, training-only flip/affine/color jitter (`hue=0.0` preserved), deterministic eval transforms.
- **Verification:** `scripts/verify_preprocessing.py` passed on all `1,887` images (`0` cross-split SHA-256 overlaps, deterministic eval tensors). `tests/test_preprocessing.py` (`4/4` tests) passed when local `data/train|val|test` were present, but line 51 fails on a fresh clone without data.

---

## 3. ML Baseline Status & Required Report Corrections `[VERIFIED]` / `[REPORTED]`

### 3.1 Architecture Correction to `docs/model_baseline_report.md` `[VERIFIED]`
- **Model:** `MobileNetV3-Large` (`4,208,437` total parameters, **`1,236,485` trainable = `29.38%`**).
- **Correction:** `docs/model_baseline_report.md` summarizes this run as having a "frozen backbone" (`freeze_backbone: true`). Inspecting `src/aurora/models/model.py:44-50` confirms that `model.features` is frozen, while **`classifier[0]` (`Linear(960, 1280)`, `1,230,080` params)** and **`classifier[1]` (`Hardswish()`)** remained **trainable** alongside the replaced **`classifier[2]` (`Dropout(0.2)`)** and **`classifier[3]` (`Linear(1280, 5)`, `6,405` params)**.

### 3.2 Training Run & Internal Test Metrics (`n=283`) `[VERIFIED]`
- **Run config (`configs/training_config.yaml`):** 2 CPU epochs, unweighted `CrossEntropyLoss`, `AdamW(lr=0.001, weight_decay=0.0001)`, `CosineAnnealingLR`, seed `42`.
- **Internal test metrics (`reports/model/metrics.json`):**
  - **Accuracy:** `85.51%` (`0.8551`) — **NOT diagnostic accuracy or clinical reliability.**
  - **Macro F1:** `82.10%` (`0.8210`) | **Macro Recall:** `81.33%` (`0.8133`) | **Macro ROC-AUC (OvR):** `97.12%` (`0.9712`)
  - **`Uveitis` (`n=28`):** Recall **`64.29%`**, Precision `66.67%`, F1 **`0.6545`**
  - **False-Negative `Normal` Misclassifications:** **`7 / 186` (`3.76%`)** diseased test images were predicted as `Normal` (`1` `Cataract`, `5` `Eyelid`, `1` `Uveitis`, `0` `Conjunctivitis` per `reports/model/metrics.json` confusion matrix).

### 3.3 External Exploratory Spot Checks `[REPORTED]`
From `AURORA_Project_Handbook.pdf` (p. 6) using the 2-epoch baseline checkpoint:
- `my_eye.jpeg` (`1600×1460` high-res healthy eye): predicted `Eyelid 41.45%` (`Normal 8.07%`) — consistent with the `Normal` thumbnail-resolution shortcut hypothesis `[INFERRED]`.
- `google_eye.jpg` (`612×408`): predicted `Uveitis 63.24%` (`Normal 0.21%`).
- `55.jpg` (`58×58` low-res image): predicted `Normal 98.04%`.

### 3.4 Missing ML / Computer Vision Safety Modules `[VERIFIED]`
None of the following exist yet in `src/aurora/`:
- Anterior eye ROI / eye presence detector
- Image quality eligibility gate (blur, exposure/darkness, framing)
- Non-eye / out-of-distribution (OOD) rejection
- Confidence calibration (e.g., temperature scaling)
- Saliency / Grad-CAM visual explanation
- Edge export / quantization (`ONNX`, `TFLite`, TorchScript)

---

## 4. Frontend & Backend Status `[VERIFIED]`

- **Backend (`backend/`):** Empty placeholder (`backend/README.md` only). **Zero API endpoints exist.**
- **Frontend (`frontend/`):** Static offline-capable bilingual (EN/HI) PWA (`src/{app,content,photo,question-audio,views}.js`, `sw.js`, `manifest.webmanifest`, `assets/audio/{en,hi}/*.mp3`).
- **Critical Demo Limitations (`frontend/src/`):**
  1. **No ML or backend connection:** Photos never leave tab memory or reach a model.
  2. **Minimal photo checks (`frontend/src/photo.js`):** Enforces only `<= 10 MB`, JPEG/PNG/WebP magic-byte check, `image.decode()`, and a manual user visibility checkbox. No blur, lighting, or eye-presence check exists.
  3. **No personal risk scoring or red-flag escalation:** Personal checks always display `"No screening result"` and `"Local eye clinic"` (`frontend/src/content.js:106, 125`), **do NOT escalate red-flag symptoms** (e.g., sudden vision loss, strong pain, eye injury), and do **not** support `"UNABLE TO ASSESS"`.
  4. **Fictional samples only:** Only the 3 preset `scenarios` (`green`, `yellow`, `red`) show risk bands.
  5. **Placeholder care links:** Referral providers and booking are placeholders, and urgent-care guidance links to UK NHS (`https://www.nhs.uk/conditions/vision-loss/` in `frontend/src/views.js:84`).

---

## 5. Known Code, Security & Tooling Bugs `[VERIFIED]`

| Severity | Location | Issue |
| :--- | :--- | :--- |
| Security | `src/aurora/models/inference.py:25`, `src/aurora/models/trainer.py:345` | `torch.load(...)` omits `weights_only=True` (unsafe pickle deserialization risk on untrusted checkpoints). |
| Bug | `src/aurora/models/trainer.py:341` | `train_baseline()` hardcodes `best_epoch = 1` when resuming from a checkpoint instead of restoring it from checkpoint state. |
| Bug | `src/aurora/models/trainer.py:320-325` | `train_baseline()` does not assert `cfg.model.num_classes == len(class_to_idx)`. |
| Bug | `scripts/prepare_dataset.py:167-171` | `cluster_near_duplicates()` checks `min(dist(dhash[i], dhash[j]), dist(dhash[i], mhash[j]))` without checking `mhash[i]` against `dhash[j]` (asymmetric flip comparison). |
| Test / Env | `tests/test_preprocessing.py:51` | Fails on a fresh clone without locally materialized `data/{train,val,test}`. |
| Packaging / Env | `.venv`, `requirements-dev.txt` | `pytest` and `ruff` are declared in `requirements-dev.txt` but not installed in `.venv`; editable install (`pip install -e .`) is required for `scripts/*.py` to import `aurora` without `PYTHONPATH=src`. |
