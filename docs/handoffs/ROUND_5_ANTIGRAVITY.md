# AURORA Round 5 Engineering Handover (Antigravity)

**Integration Branch:** `integrate/round-5-aurora-system` (branched from `main` @ `a39f414`)  
**Status:** Consolidated research prototype — **NOT clinically validated, NOT a diagnostic medical device.**

---

## 1. Consolidated Branches & PR Status

| PR | Branch | Head Commit | Status in Round 5 Integration |
| --- | --- | --- | --- |
| PR #8 | `fix/round-4-training-audit-remediation` | `68fead8` | Merged into `integrate/round-5-aurora-system` (`0` conflicts) |
| PR #7 | `data/round-4-eye-localization` | `65f8117` | Merged into `integrate/round-5-aurora-system` (`0` conflicts) |
| PR #6 | `feature/round-4-backend-integration` | `35b8dd5` | Merged into `integrate/round-5-aurora-system` (`0` conflicts) |
| PR #3 | `feature/image-quality-assessment` (Codex) | `2a871d2` | Merged into `integrate/round-5-aurora-system` (`0` conflicts); PR #3 remains draft |

---

## 2. Key Engineering Fixes & Integrations Completed

1. **Cross-PR Integration Bugs Fixed on `integrate/round-5-aurora-system`:**
   - Fixed `src/aurora/models/inference.py` (`decode_image_bounded`) and `backend/app/adapters/quality_adapter.py` to call `QualityConfig.load(...)` and `analysis_max_side` matching Codex's `aurora.quality.config.QualityConfig`.
   - Fixed `backend/app/schemas/screening.py` (`ImageQualityResponse.measurements: dict[str, dict[str, Any]]`) to accept nested `experimental_signals` from `aurora.quality.quality_metrics.measure`.
   - Wired `expected_sha256` (`AURORA_EXPECTED_CHECKPOINT_SHA256`), `model_version`, `checkpoint_sha256`, `processing_ms`, and `screening_authorized=False` into `DiseaseScreeningAdapter`, `QualityAssessmentAdapter`, `CapabilitiesResponse`, and `ScreeningService`.
2. **Dataset Rights, Frozen Pilot Manifest & Shortcut Audit (Stages 3–4):**
   - Verified `data/localization_prepared/v1/annotations.jsonl` (`11,147` records, `sha256: df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8`).
   - Froze pilot metadata & upstream permissions in [configs/localization_pilot_v1_frozen.json](../../configs/localization_pilot_v1_frozen.json) and [docs/LOCALIZATION_RIGHTS_AND_PILOT_AUDIT.md](../LOCALIZATION_RIGHTS_AND_PILOT_AUDIT.md) (quarantining UIC Periorbital; restricting `mrl_eyes_v1`, `drowsiness_yolo_v4`, and `aurora_v1_*` to non-commercial/research-only presence/box roles).
   - Ran CPU-only shortcut audit (`scripts/run_localization_shortcut_audit.py` -> `reports/localization_v1/shortcut_audit.json`): `source_id` alone achieved `1.0000` validation accuracy for `eye_present`, and non-eye metadata `LogisticRegression` achieved `0.7958` (`ROC-AUC=0.8539`).
3. **One-Command Local Launcher (Stage 10):**
   - Added [scripts/run_aurora_local.py](../../scripts/run_aurora_local.py) (`--check-only`, `--api-port`, `--web-port`, `--bind`) for clean single-command startup and Ctrl+C shutdown on Linux/Fish/Bash.

---

## 3. One-Command Local Startup

```bash
.venv/bin/python scripts/run_aurora_local.py
```

- **Frontend PWA:** `http://127.0.0.1:4173/`
- **Backend API Docs:** `http://127.0.0.1:8000/docs`
- **Optional LAN/mobile check (trusted local network only):** `.venv/bin/python scripts/run_aurora_local.py --bind 0.0.0.0` (update `AURORA_CORS_ORIGINS` accordingly; never expose publicly).

---

## 4. Verification Summary & Remaining Blockers

- **Combined `pytest tests/ backend/tests/ -m "not integration"`:** Verified after final edits (see Round 5 report for exact counts).
- **Live Localhost E2E:** Verified `GET /health`, `GET /index.html`, `GET /api/v1/capabilities` (`quality_gate_available=true`, `quality_gate_simulated=false`, `clinically_validated=false`), `POST /api/v1/image-quality` (clear, dark, bright, low-res, corrupt `400`, oversized `413`), and `POST /api/v1/screening` (urgent EN/HI `RED` bypass + non-urgent `UNABLE_TO_ASSESS` fail-closed).
- **Baseline Checkpoints:** All 3 baseline checkpoints remain byte-identical (`3e4eceb8...`, `8344b800...`, `3e4eceb8...`).
- **Remaining Blockers:**
  1. Codex eye-localization detector weights (`AURORA_EYE_DETECTOR_*`) are not yet trained/delivered on this branch, so `eye_detector` remains safely `unavailable` (`UNCERTAIN`).
  2. `configs/safety_rules.yaml` (`DRAFT_FOR_CLINICAL_REVIEW`) requires clinician sign-off before any non-research use.
  3. Hard non-eye negatives and real smartphone close-up eye-box annotations are needed for `localization_v2`.
