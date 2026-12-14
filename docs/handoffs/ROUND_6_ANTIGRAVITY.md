# AURORA Round 6 Engineering Handover (Antigravity)

**Integration Branch:** `integrate/round-5-aurora-system` (PR #9 targeting `main`)  
**Status:** Consolidated research prototype with December 17 capture-only fallback verified — **NOT clinically validated, NOT a diagnostic medical device.**

---

## 1. Critical Integration Fixes & Merged State (Priorities 1 & 2)

- **Merged Codex Round 5 (`origin/feature/image-quality-assessment` @ `39b2841`):** Merged cleanly (`0` conflicts) into `integrate/round-5-aurora-system`, preserving all Round 4 Claude audit fixes (`68fead8`).
- **Fixed Critical Screening Authorization Defect (`P0` Integration Gate):**
  - Replaced duplicated quality routing in [backend/app/adapters/quality_adapter.py](../../backend/app/adapters/quality_adapter.py) with Codex's shared `aurora.quality.integration.assess_decoded_capture(image, self._config, self._eye_detector.raw_detector)` (which guarantees `screening_authorized=False`, `visibility="unknown"`, and never returns `ACCEPT` on capture).
  - Enforced independent server-side `screening_authorized: bool = False` in [backend/app/core/config.py](../../backend/app/core/config.py) and [backend/app/services/screening_service.py](../../backend/app/services/screening_service.py): `ScreeningService.screen(...)` refuses disease inference (`reason="screening_not_authorized"`, `disease=None`, `disease_inference_ran=False`) unless **all** of `quality.status == "ACCEPT"`, `quality.screening_authorized is True`, `settings.screening_authorized is True`, and `settings.research_mode is True` hold.
  - Added disease-adapter spy regression test `test_visibility_claim_with_false_authorization_never_invokes_disease_adapter` in [backend/tests/test_api.py](../../backend/tests/test_api.py) proving `spy.calls == 0` even when an injected detector claims `visibility_established=True` or a simulated quality adapter returns `ACCEPT` with `screening_authorized=False`.

---

## 2. Human Annotation Pilot & Rights Resolution (Priorities 3, 4 & 6)

- **Human Annotation Pilot Queue (`scripts/prepare_human_review_pilot.py`):**
  - Generated a `400`-image stratified pilot queue (`100` each across `bbox_candidates`, `eye_presence_candidates`, `full_face_controls`, `non_eye_negatives`) under `reports/localization_v1/human_review_pilot/`, assigned round-robin across `reviewer_1`..`reviewer_5` with `80` (`20%`) double-annotated items for independent agreement.
  - Includes `--export-reviewed-csv` / `--export-jsonl` to emit a new versioned `annotations_reviewed_v2.jsonl` (`annotation_method: "human_reviewed"`) without altering frozen `v1` (`11,147` records, `sha256: df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8`).
- **Rights Resolution ([docs/HUMAN_ANNOTATION_WORKFLOW.md](../HUMAN_ANNOTATION_WORKFLOW.md)):** `household_objects_v4` (`1,683` MIT) cleared for non-eye negatives; `drowsiness_yolo_v4`, `mrl_eyes_v1`, `aurora_v1_*`, and `uic_periorbital_v1` remain quarantined from automated detector training pending rights/box review.
- **Disease Dataset Readiness Reassessment ([docs/DISEASE_DATASET_READINESS_DECISION.md](../DISEASE_DATASET_READINESS_DECISION.md)):** Clarified that all GO options are provisional research candidates only (`NOT` training authorization) and documented the narrow binary `Abnormal`-vs-`Normal` confounding ablation on `04_resolution_balanced_v1.csv`.

---

## 3. Verification & Startup Commands

```bash
# One-command local startup (FastAPI + static PWA)
.venv/bin/python scripts/run_aurora_local.py

# Combined test suite (non-integration)
.venv/bin/pytest tests/ backend/tests/ -m "not integration" -q
```

- **Baseline Checkpoints:** All 3 baseline checkpoints remain byte-identical (`3e4eceb83c159f9ae38ff4117f89b141f24d00ae30d0a0f5dc113395afdcf368` and `8344b800b94f2c8d1a41f5f3582b04b90a2bec5cfad5f9e21dc4a76d3c15e40b`).
- **Remaining Blockers:** Zero human-reviewed detector rows yet (`awaiting_human_review` in `pilot_master_queue.csv`); `configs/safety_rules.yaml` (`DRAFT_FOR_CLINICAL_REVIEW`) awaits clinician review.
