# AURORA Development Roadmap

This roadmap sequences work from the **Round 5 consolidated integration branch** (`integrate/round-5-aurora-system`, integrating PRs #8, #7, #6, and draft PR #3; see `docs/handoffs/ROUND_5_ANTIGRAVITY.md`) toward a safe, empirically tested screening prototype.

> **Reminder:** AURORA is a research system and is **not clinically validated**. Progression to each later phase depends on passing measurable safety and generalization gates in the preceding phase.

---

## Phase 4.1–4.3 (Current): Stabilization, Integration & Engineering Reliability

- **Status:** PR #2 merged into `main` (`f7921e1`); engineering fixes, shortcut-bias investigation, and frontend safety spec on `fix/phase-4.3-engineering-reliability`.
- **Completed Deliverables:**
  1. Persistent project context & handover docs (`AGENTS.md`, `docs/{PROJECT_CONTEXT,CURRENT_STATUS,ROADMAP,ENGINEERING_HANDOVER,DECISION_LOG,DATASET_BIAS_REPORT,FRONTEND_SAFETY_SPEC}.md`, `models/artifact_manifest.json`).
  2. Cleanly merged `stabilize/phase-4.1-repo-handover` (`33d05e1`) and `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`).
  3. Fixed verified bugs (`torch.load(..., weights_only=True)`, `best_epoch` resume, `num_classes`/`class_names` validation, explicit `--checkpoint` failure in `predict.py`, symmetric `mirror_dhash` in `prepare_dataset.py`, fresh-clone synthetic fixtures in `test_preprocessing.py`) with regression tests.
  4. Quantified non-medical metadata/shortcut bias (`docs/DATASET_BIAS_REPORT.md`, `reports/bias_audit/shortcut_bias_metrics.json`).
- **Remaining Engineering Hygiene:**
  1. Install dev tools (`requirements-dev.txt`) in `.venv`/CI so `pytest` + `ruff` run cleanly.

---

## Phase 5A: Public Data Materialization & Resolution-Shortcut Remediation

- **Goal:** Eliminate the `Normal`-class thumbnail shortcut (`41–89 px`) and expand evaluation coverage without split leakage.
- **Work Items:**
  1. Materialize the integrated `v1` public-data corpus locally/in Colab via `scripts/run_public_data_pipeline.py` (`2,951` canonical images across 3 public datasets, including `1,020` `Normal` images with `372` having shortest side `>= 224 px`).
  2. Measure remaining resolution confounding in the expanded `v1` pool (since `648/1,020` `Normal` images still have `< 100 px` dimensions).
  3. Add controlled downscale-blur / compression regularization ablations during training only (`docs/data_balance_strategy.md`) and benchmark against a high-resolution external healthy-eye test set.
  4. Curate a dedicated **non-eye / blur / dark / unusable** evaluation set to test rejection gates.

---

## Phase 5B: Model Hardening & CV Safety Modules (GPU / Colab / Kaggle)

- **Goal:** Move beyond the 2-epoch CPU verification run (`85.51%` internal test accuracy) to a calibrated, safety-gated model pipeline.
- **Compute Rule:** Execute substantial training runs on **Google Colab or Kaggle GPU**, never via prolonged local CPU runs.
- **Work Items:**
  1. **Training & Balancing:** Compare smoothed class weights (`1/sqrt(n_c)` or effective-number weighting) and gradual backbone unfreezing with differential learning rates, prioritizing **`Uveitis` recall** and minimizing diseased-as-`Normal` false negatives (currently `7/186` = `3.76%`).
  2. **Eye Presence & ROI Gate:** Detect whether a valid anterior eye is present before running disease classification.
  3. **Image Quality Gate:** Measure blur/sharpness, under/over-exposure, and framing; route failures to `UNABLE TO ASSESS` with clear retake instructions.
  4. **Confidence Calibration & OOD Rejection:** Apply temperature scaling and entropy/OOD thresholding so ambiguous or unseen inputs abstain (`UNABLE TO ASSESS`).
  5. **Explainability & Export:** Add Grad-CAM visualization for error auditing and benchmark ONNX / TFLite quantized inference.

---

## Phase 6: Hybrid Risk Engine, Backend API & UI Integration

- **Goal:** Replace the static demo gap with an explicit, safety-first triage architecture.
- **Round 4 Progress (`feature/round-4-backend-integration`):**
  1. **FastAPI Backend & Safety Router (`backend/app/`, `configs/safety_rules.yaml`):** Implemented `/health`, `/ready`, `/api/v1/capabilities`, `/api/v1/image-quality`, and `/api/v1/screening` with deterministic urgent red-flag bypass (`RED`), fail-closed quality/eye-detector/uncertainty adapters (`UNABLE_TO_ASSESS`), CPU `weights_only=True` inference, `backend/tests/`, and Docker Compose (`docs/SYSTEM_ARCHITECTURE.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/handoffs/ROUND_4_ANTIGRAVITY.md`).
  2. **Frontend Integration (`frontend/src/{api,config,safety}.js`):** Wired `/api/v1/capabilities` and `/api/v1/screening` (`XMLHttpRequest` progress) plus offline deterministic red-flag escalation.
- **Remaining Phase 6 Work Items:**
  1. Align `frontend/src/api.js` form fields (`language`, `symptoms_json`, `image`) with `backend/app/api/v1.py`, and merge `src/aurora/quality/` (PR #3) + calibrated `EyeDetector`.
  2. Complete clinician review of `configs/safety_rules.yaml` (`DRAFT_FOR_CLINICAL_REVIEW`) and `docs/FRONTEND_SAFETY_SPEC.md`, and integrate validated `GREEN` / `YELLOW` calibrated triage + target-region provider directories.

---

## Phase 7: External Smartphone Validation & Bilingual Field Testing

- **Goal:** Evaluate end-to-end usability and model behavior outside web-sourced datasets.
- **Work Items:**
  1. Collect consented smartphone anterior eye captures across varied devices and lighting conditions under an approved protocol.
  2. Validate English and Hindi copy, narration comprehension, and red-flag guidance with target users.
  3. Test PWA installation, camera focus/macro behavior, and offline fallback on real Android and iOS devices.
