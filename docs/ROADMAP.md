# AURORA Development Roadmap

This roadmap sequences work from the current **Phase 4.1 stabilization** branch (`stabilize/phase-4.1-repo-handover`) toward a safe, empirically tested screening prototype.

> **Reminder:** AURORA is a research system and is **not clinically validated**. Progression to each later phase depends on passing measurable safety and generalization gates in the preceding phase.

---

## Phase 4.1 (Current): Repository Stabilization & Reconciliation

- **Goal:** Establish accurate documentation, preserve diverged local work, reconcile with `origin/main` (`992ab9b`), and fix verified code/security bugs.
- **Deliverables:**
  1. Persistent project context & handover docs (`AGENTS.md`, `docs/{PROJECT_CONTEXT,CURRENT_STATUS,ROADMAP,ENGINEERING_HANDOVER,DECISION_LOG}.md`, README updates).
  2. Cleanly commit and merge `stabilize/phase-4.1-repo-handover` with `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`) without losing either branch's work.
  3. Fix verified bugs (`torch.load(..., weights_only=True)`, `best_epoch` resume bug, `num_classes` validation, symmetric `mirror_dhash` check in `prepare_dataset.py`, dataset-independent test skipping/fixtures in `test_preprocessing.py`).
  4. Install dev tools (`requirements-dev.txt`) and ensure `pytest` + `ruff` run cleanly in CI/local checks.

---

## Phase 5A: Public Data Integration & Resolution-Shortcut Remediation

- **Goal:** Eliminate the `Normal`-class thumbnail shortcut (`41–89 px`) and expand evaluation coverage without split leakage.
- **Work Items:**
  1. Integrate `origin/main` (`992ab9b`) `src/aurora/public_data/` and `reports/public_data/v1/` (`2,951` canonical images across 3 public datasets, including `1,020` `Normal` images with `372` having shortest side `>= 224 px`).
  2. Measure remaining resolution confounding even in the expanded `v1` pool (since `648/1,020` `Normal` images still have shortest side `< 224 px`).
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
- **Work Items:**
  1. **Hybrid Risk Engine (`GREEN` / `YELLOW` / `RED` / `UNABLE TO ASSESS`):**
     - Implement deterministic **red-flag symptom escalation** (e.g., sudden vision loss, severe pain, eye injury -> `RED` regardless of photo or classifier output).
     - Ensure risk bands **never** depend solely on disease classification probabilities.
  2. **Backend API (`backend/`):** Define versioned request/response schemas (photo + symptom payload -> quality status, abstention/uncertainty, calibrated risk band, plain-language guidance) while preserving user privacy (no silent photo retention).
  3. **Frontend (`frontend/`) Updates:** Connect to backend (or future validated on-device runtime), implement `UNABLE TO ASSESS` UI states, replace UK NHS urgent-care links (`nhs.uk`) and placeholder referral clinics with target-region care pathways, and keep offline bilingual narration synchronized.

---

## Phase 7: External Smartphone Validation & Bilingual Field Testing

- **Goal:** Evaluate end-to-end usability and model behavior outside web-sourced datasets.
- **Work Items:**
  1. Collect consented smartphone anterior eye captures across varied devices and lighting conditions under an approved protocol.
  2. Validate English and Hindi copy, narration comprehension, and red-flag guidance with target users.
  3. Test PWA installation, camera focus/macro behavior, and offline fallback on real Android and iOS devices.
