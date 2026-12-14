# AURORA Decision Log

This log records key architectural, data, modeling, frontend, and handover decisions—including verified corrections to earlier documentation. For the initial dataset ADR, see [decisions/ADR-001-dataset-selection.md](decisions/ADR-001-dataset-selection.md).

---

## DEC-001: Dual-Dataset Strategy (ODIR-5K Excluded from Anterior Pipeline) `[VERIFIED]`
- **Date:** 2026-11-27 | **Status:** Accepted ([ADR-001](decisions/ADR-001-dataset-selection.md))
- **Decision:** Retain ODIR-5K (`datasets.baseline`, `6,392` retinal fundus images) strictly for retinal reference and adopt `orvile/eye-diseases-classification` (`datasets.primary`, `CC BY 4.0`, `2,298` raw anterior images across 5 classes) as the primary anterior-segment dataset.
- **Rationale:** Retinal fundus camera imagery is anatomically and optically incompatible with smartphone front-of-eye photos.

## DEC-002: Reject Direct Merge of 5 Candidate Expansion Datasets in Phase 1 `[VERIFIED]`
- **Date:** 2026-11-27 | **Status:** Accepted ([dataset_review.md](dataset_review.md))
- **Decision:** Keep `orvile/eye-diseases-classification` isolated for Phase 1–4 rather than merging `Eye Conjunctiva Segmentation`, `EYES-DEFY-ANEMIA`, `Cataract Classification (410)`, `Cataract Eye Dataset (13,669)`, or `Eye Detection Dataset`.
- **Rationale:** Candidate datasets suffered from pulled-down lower-eyelid capture confounds, injected synthetic salt-and-pepper noise, incompatible labels, or missing licenses. *(Note: `origin/main` at `992ab9b` later introduced an audited `v1` public data pipeline combining 3 datasets; integrating that pipeline is planned for Phase 4.1/5A.)*

## DEC-003: Leakage-Free Deduplication & Isolation of `aug_*` Files `[VERIFIED]`
- **Date:** 2026-11-27 | **Status:** Accepted ([data_cleaning_report.md](data_cleaning_report.md))
- **Decision:** Remove `1` exact SHA-256 duplicate, quarantine `4` cross-class conflicts (`Conjunctivitis` vs. `Uveitis`), isolate `339` remaining `aug_*` pre-augmented files and `67` intra-class near-duplicates (`dHash <= 3`), and split the `1,887` canonical images deterministically (`70/15/15`, seed `42`).
- **Rationale:** Prevents augmented clones or flipped copies from leaking across `train`, `val`, and `test`.

## DEC-004: Standardized `224×224` Letterbox RGB & Hue Preservation `[VERIFIED]`
- **Date:** 2026-11-27 | **Status:** Accepted ([preprocessing_report.md](preprocessing_report.md))
- **Decision:** Enforce EXIF orientation normalization, `RGBA -> RGB` white-background compositing, aspect-ratio-preserving letterbox resize to `224×224`, and training-only `ColorJitter` with `hue=0.0`.
- **Rationale:** Preserves clinically relevant scleral/conjunctival redness and avoids clipping eyelid/conjunctival lesions.

## DEC-005: Baseline `MobileNetV3-Large` Architecture & Report Correction `[VERIFIED]`
- **Date:** 2026-11-28 (corrected 2026-12-04) | **Status:** Accepted with documented correction
- **Decision:** Use `MobileNetV3-Large` as the primary baseline architecture (`src/aurora/models/model.py`) and run a 2-epoch CPU verification baseline (`configs/training_config.yaml`).
- **Correction to `docs/model_baseline_report.md`:** The report describes the run as having a "frozen backbone" with `1,236,485` trainable parameters (`29.38%` of `4,208,437`). Code inspection (`src/aurora/models/model.py:44-50`) shows that `model.features` is frozen (`freeze_backbone: true`), while **`classifier[0]` (`Linear(960, 1280)`, `1,230,080` params)** and **`classifier[1]` (`Hardswish()`)** remained **trainable** alongside the replaced `classifier[2]` (`Dropout(0.2)`) and `classifier[3]` (`Linear(1280, 5)`, `6,405` params).

## DEC-006: Standalone Bilingual Static PWA Without Backend Inference `[VERIFIED]`
- **Date:** 2026-12-04 | **Status:** Accepted for UI/UX demo (`frontend/`)
- **Decision:** Ship `frontend/` as a zero-dependency offline bilingual (EN/HI) PWA with tab-only memory, pre-recorded questionnaire audio (`assets/audio/{en,hi}/*.mp3`), manual photo confirmation, and 3 fictional `scenarios`—with zero ML/backend calls.
- **Constraint:** Personal sessions must explicitly show `"No screening result"` and never simulate AI diagnosis or clinical triage until safety gates and backend validation exist.

## DEC-007: Phase 4.1 Stabilization Branch Before `origin/main` Merge `[VERIFIED]`
- **Date:** 2026-12-04 | **Status:** Completed (`stabilize/phase-4.1-repo-handover` at `33d05e1`)
- **Decision:** Branch `stabilize/phase-4.1-repo-handover` from local `main` (`b976e3d`) to preserve local PWA commits (`75fcd2c..b976e3d`) and uncommitted Phase 4 ML baseline files separately from `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`), rather than force-pushing or discarding either stream.

## DEC-008: Risk Assessment Must Never Depend Solely on Classifier Probabilities `[REPORTED]`
- **Date:** 2026-12-04 | **Status:** Architectural Principle for Phase 5–6
- **Decision:** Future triage (`GREEN`, `YELLOW`, `RED`, `UNABLE TO ASSESS`) must combine deterministic red-flag symptom escalation (e.g., sudden vision loss, severe pain, eye injury), image quality/ROI eligibility gates, uncertainty/OOD abstention, and calibrated model predictions—never raw softmax class probabilities alone.

## DEC-009: Phase 4.2 Repository Integration (`integrate/phase-4.1-and-public-data`) `[VERIFIED]`
- **Date:** 2026-12-09 | **Status:** Merged into `main` (PR #2, `f7921e1`)
- **Decision:** Merge `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`) with `stabilize/phase-4.1-repo-handover` (`33d05e1`) on `integrate/phase-4.1-and-public-data`, keeping both the Phase 4 ML baseline + PWA and the `v1` public-data acquisition/overlap-audit pipeline intact, without materializing `data/public_*` binaries into Git or overwriting local Phase 4 splits (`data/{train,val,test}`).

## DEC-010: Phase 4.3 Engineering Reliability & Safe Deserialization (`fix/phase-4.3-engineering-reliability`) `[VERIFIED]`
- **Date:** 2026-12-09 | **Status:** Merged into `main` (PR #4, `a8879af`)
- **Decision:** Enforce `torch.load(..., weights_only=True)` without unsafe fallback in `inference.py` and `trainer.py`; preserve `best_epoch` across `resume_from` checkpoints; validate `num_classes` and `class_names` against `class_to_idx`; fail explicitly on missing `--checkpoint` in `scripts/predict.py`; make `cluster_near_duplicates` symmetric for mirrored dHashes; and isolate `test_preprocessing.py` from missing local `data/` on fresh clones. Keep frontend red-flag UI implementation in a separate clinician-reviewed branch/PR per [FRONTEND_SAFETY_SPEC.md](FRONTEND_SAFETY_SPEC.md).

## DEC-011: Phase 4.4 Training Readiness, Candidate Manifests & Confounding Mitigation (`feature/phase-4.4-training-readiness`) `[VERIFIED]`
- **Date:** 2026-12-10 | **Status:** Merged into `main` (PR #5, `a39f414`)
- **Decision:** Install `pytest`/`ruff` in `.venv` with `unit`/`integration`/`smoke` markers; generate 6 versioned experimental candidate manifests (`reports/candidate_datasets/v1/variants/*.csv`); adopt training-time downscale-blur + brightness/contrast jitter + aspect-preserving padding + cross-source validation over destructive `64×64` downscaling (which loses `77.72%` edge energy) or JPEG `Q=85` normalization (which fails to remove `size_bytes` complexity shortcuts); and provide a two-stage Colab/Kaggle GPU training workflow (`scripts/run_gpu_training_pipeline.py`, `notebooks/aurora_gpu_training.ipynb`) plus cross-agent integration plan for PR #3 (`b3fb201`).

## DEC-012: Round 4 Fail-Closed FastAPI Backend, Safety Router & Frontend Integration (`feature/round-4-backend-integration`) `[VERIFIED]`
- **Date:** 2026-12-14 | **Status:** Active (`feature/round-4-backend-integration`, branched from `a39f414`)
- **Decision:** Implement `backend/app/` (FastAPI + Uvicorn) with in-memory image validation (`<= 10 MB`, `<= 16 MP`), externalized deterministic urgent red-flag rules (`configs/safety_rules.yaml`, `DRAFT_FOR_CLINICAL_REVIEW`), fail-closed quality/eye-detector/uncertainty adapters (`UNABLE_TO_ASSESS` whenever quality is not `ACCEPT` or model is uncalibrated, never emitting `GREEN` clearance), CPU `weights_only=True` checkpoint loading, Docker Compose packaging, `backend/tests/`, and frontend API/offline-safety integration (`frontend/src/{api,config,safety}.js`). Documented in [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md), [handoffs/ROUND_4_ANTIGRAVITY.md](handoffs/ROUND_4_ANTIGRAVITY.md), and [learning/ROUND_4_BACKEND_GUIDE.md](learning/ROUND_4_BACKEND_GUIDE.md).
