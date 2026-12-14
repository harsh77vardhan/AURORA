# AURORA Round 4 Antigravity Handover

**Branch:** `feature/round-4-backend-integration`  
**Base Commit:** `a39f414` (merged `main`, PR #5 `feature/phase-4.4-training-readiness`)  
**Final Commit Hash:** *Recorded in final commit on `feature/round-4-backend-integration` (see `git log -1`)*  
**Final Test Run Summary:** `pytest tests backend/tests -v` (**106 passed** — 53 core/data/model/bias/GPU tests + 53 backend/API/security tests), `ruff check backend/` (**All checks passed**), `compileall`, `node --check` on all 9 frontend JS files, JSON/YAML validation, live localhost `uvicorn` + `http.server` smoke test, and checkpoint SHA-256 verification all passed.  
**Status:** Non-diagnostic research prototype — **NOT clinically validated, NOT a diagnostic medical device.**

---

## 1. Completed Round 4 Stages (A–J)

- **Stage A — Architecture & Deployment Contracts:** Authored [docs/SYSTEM_ARCHITECTURE.md](../SYSTEM_ARCHITECTURE.md) and [docs/DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md) defining the 11-stage screening pipeline, fail-closed invariants, CPU deployment caps, and environment configuration.
- **Stage B — Externalized Safety Rules:** Created [configs/safety_rules.yaml](../../configs/safety_rules.yaml) (`status: DRAFT_FOR_CLINICAL_REVIEW`, `version: 0.1.0-draft`) with bilingual (`en` / `hi`) notices, deterministic `urgent_red_flags` rules, and localized guidance blocks (`urgent_red`, `unable_to_assess`, `experimental_research`).
- **Stage C — Backend Core, Security & Schemas:** Implemented `backend/app/core/config.py`, `backend/app/core/logging.py`, `backend/app/core/security.py` (in-memory magic-byte validation, `<= 10 MB`, `<= 16 MP`, animated-image rejection, EXIF transpose, RGBA-to-RGB compositing), and `backend/app/schemas/screening.py`.
- **Stage D — Fail-Closed Adapters:** Implemented `backend/app/adapters/{base,eye_detector_adapter,quality_adapter,disease_adapter,uncertainty_adapter,simulated}.py` wrapping `aurora.quality` (when present) and `aurora.models.inference` (`weights_only=True`, CPU `torch.inference_mode()`), failing closed on missing modules, missing checkpoints, or uncalibrated/uncertain probabilities.
- **Stage E — Safety Router & Screening Service:** Implemented `backend/app/services/safety_router.py` and `backend/app/services/screening_service.py` enforcing urgent red-flag bypass first, quality gate second, and optional experimental inference + uncertainty third (never emitting `GREEN` clearance).
- **Stage F — FastAPI App & v1 Endpoints:** Implemented `backend/app/main.py` (lifespan initialization, CORS, concurrency semaphore) and `backend/app/api/v1.py` (`/health`, `/ready`, `/api/v1/capabilities`, `/api/v1/image-quality`, `/api/v1/screening`).
- **Stage G — Frontend Integration & Offline Safety:** Added `frontend/src/config.js`, `frontend/src/api.js` (`checkCapabilities`, `submitScreening` with `XMLHttpRequest` upload progress), and `frontend/src/safety.js` (local deterministic red-flag evaluation matching `docs/FRONTEND_SAFETY_SPEC.md`), and updated `frontend/src/{app,content,question-audio,styles,views}.js` and `frontend/sw.js`.
- **Stage H — Containerization & Runtime Config:** Added `backend/Dockerfile`, `backend/requirements.txt`, `docker-compose.yml`, and updated `.env.example` and `backend/README.md` / `frontend/README.md`.
- **Stage I — Verification & Test Suite:** Backend and integration test coverage in `backend/tests/` (see final test run summary placeholder above).
- **Stage J — Owner Learning & Handover Docs:** Created [docs/learning/ROUND_4_BACKEND_GUIDE.md](../learning/ROUND_4_BACKEND_GUIDE.md) and this handover document, and updated canonical project docs (`AGENTS.md`, `context.md`, `README.md`, `docs/CURRENT_STATUS.md`, `docs/ROADMAP.md`, `docs/DECISION_LOG.md`, `docs/ENGINEERING_HANDOVER.md`, `docs/README.md`).

---

## 2. Files Created & Modified

- **Backend (`backend/`):** `Dockerfile`, `requirements.txt`, `README.md`, `app/main.py`, `app/api/v1.py`, `app/core/{config,logging,security}.py`, `app/schemas/screening.py`, `app/services/{safety_router,screening_service}.py`, `app/adapters/{base,disease_adapter,eye_detector_adapter,quality_adapter,simulated,uncertainty_adapter}.py`, `tests/` *(verified in Stage I)*.
- **Frontend (`frontend/`):** `README.md`, `sw.js`, `src/{api,config,safety}.js`, `src/{app,content,question-audio,styles.css,views}.js`.
- **Config & Infra:** `.env.example`, `docker-compose.yml`, `configs/safety_rules.yaml`.
- **Documentation (`docs/` & root):** `docs/SYSTEM_ARCHITECTURE.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/learning/ROUND_4_BACKEND_GUIDE.md`, `docs/handoffs/ROUND_4_ANTIGRAVITY.md`, `AGENTS.md`, `context.md`, `README.md`, `docs/{CURRENT_STATUS,ROADMAP,DECISION_LOG,ENGINEERING_HANDOVER,README}.md`.

---

## 3. Verified Interface Contracts (`backend/app/api/v1.py` & `schemas/screening.py`)

| Endpoint | Request | Response Model / Key Fields |
| :--- | :--- | :--- |
| `GET /health` | — | `HealthResponse`: `status` (`"ok"`), `service` (`"aurora-backend"`) |
| `GET /ready` | — | `ReadinessResponse`: `status` (`"ready" \| "degraded"`), `safety_rules_loaded`, `research_mode`, `disease_model_loaded`, `quality_gate_available` |
| `GET /api/v1/capabilities` | — | `CapabilitiesResponse`: `clinically_validated: false`, `experimental_research_only: true`, `research_mode`, `safety_rules_version`, `safety_rules_status`, `quality_gate_available`, `quality_gate_simulated`, `eye_detector_available`, `eye_detector_simulated`, `disease_model_loaded`, `supported_languages` (`["en", "hi"]`), `max_upload_bytes`, `max_image_pixels` |
| `POST /api/v1/image-quality` | `multipart/form-data` (`image`: file) | `ImageQualityResponse`: `status` (`ACCEPT \| RETAKE \| REJECT \| UNCERTAIN`), `eye_status`, `eye_bbox`, `visibility` (`unknown \| established`), `problems`, `instructions`, `available`, `is_simulated`, `uncertainty`, `width`, `height`, `format` |
| `POST /api/v1/screening` | `multipart/form-data` (`symptoms_json`: JSON string of `SymptomInput`, `language`: `"en" \| "hi"` default `"en"`, `image`: optional file) | `ScreeningResponse`: `outcome` (`RED \| UNABLE_TO_ASSESS \| EXPERIMENTAL_RESEARCH_ONLY`), `urgent_bypass`, `triggered_rules`, `disease_inference_ran`, `clinically_validated: false`, `experimental_research_only: true`, `safety_rules_version`, `safety_rules_status`, `reason`, `non_diagnostic_notice`, `guidance` (`GuidanceMessage`), `quality`, `disease`, `uncertainty` |

---

## 4. External Dependencies (Codex PR #3 & Muse Phase 5.1/5.2)

1. **Codex PR #3 (`origin/feature/image-quality-assessment`, `977ed36` / `src/aurora/quality/`):**
   - `src/aurora/quality/` is **not** merged onto `feature/round-4-backend-integration` yet.
   - Because `QualityAssessmentAdapter` and `EyeDetectorAdapter` import `aurora.quality` dynamically, they currently report `available: false` and **fail closed** to `status="UNCERTAIN"`, causing `/api/v1/screening` (non-urgent paths) to return `outcome="UNABLE_TO_ASSESS"` until `src/aurora/quality/` and a calibrated eye-visibility detector are integrated.
2. **Muse Phase 5.1 / 5.2 (External Dataset Curation):**
   - Muse's external blepharitis / dataset curation work remains outside this branch's git history and does not block backend/API architecture, but improved multi-source training and high-resolution healthy-eye validation are required before any future calibration or clinical evaluation.

---

## 5. Known Limitations & Open Bugs

1. **Form Field & Response Alignment (`[FIXED]` in Round 4):**
   - Aligned `frontend/src/api.js` (`submitScreening`) to send `language`, `symptoms_json` (mapping `chemical` -> `chemical_exposure`), and `image` matching `backend/app/api/v1.py`, and updated `frontend/src/views.js` to read `ScreeningResponse.quality` (`status`, `problems`, `instructions`), `guidance` (`title`, `summary`, `next_step`, `emergency_guidance`, `retake_guidance`), and `EXPERIMENTAL_RESEARCH_ONLY`.
2. **Quality Gate & Eye Visibility Fail-Closed:**
   - Without `src/aurora/quality/` merged and a calibrated `EyeDetector` (`visibility="established"`), all non-urgent image submissions resolve to `UNABLE_TO_ASSESS`.
3. **Uncalibrated Model & Research Mode Defaults:**
   - `Settings.research_mode` defaults to `False` (`AURORA_RESEARCH_MODE`). Even when enabled with a valid `ACCEPT` quality gate, `ScreeningService` passes `calibrated=False` to `UncertaintyAdapter`, which triggers `abstain=True` (`reason="model_uncalibrated"`) and returns `UNABLE_TO_ASSESS`.
4. **Architecture Doc Drift:**
   - [docs/SYSTEM_ARCHITECTURE.md](../SYSTEM_ARCHITECTURE.md) Section 4 uses earlier draft field names (`triage_band`, `symptoms`, `ready`, `checkpoint_loaded`) whereas the implemented FastAPI schemas use `outcome`, `symptoms_json`, `status`, `disease_model_loaded`.

---

## 6. Commands to Reproduce

```bash
# 1. Environment setup (Fish: source .venv/bin/activate.fish)
source .venv/bin/activate
pip install -e .
pip install -r backend/requirements.txt

# 2. Start backend API (Terminal 1)
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# 3. Start frontend static PWA (Terminal 2)
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend

# 4. Probe endpoints (Terminal 3)
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/ready | python3 -m json.tool
curl -s http://127.0.0.1:8000/api/v1/capabilities | python3 -m json.tool

# 5. Optional Docker Compose
docker compose up --build

# 6. Unit tests
pytest -m unit -v
```

---

## 7. Remaining Clinical Review Requirements

- **`configs/safety_rules.yaml` (`status: DRAFT_FOR_CLINICAL_REVIEW`):** Requires ophthalmologist/clinician sign-off on all `urgent_red_flags` conditions, localized `en`/`hi` emergency guidance (currently references `112` in India / local emergency number), and `require_clinical_review: true` policy.
- **`docs/FRONTEND_SAFETY_SPEC.md`:** Requires clinical review of plain-language triage copy, urgent-care routing, and regional provider directory integration before any non-research pilot.

---

## 8. Exact Next Steps

1. Reconcile `docs/SYSTEM_ARCHITECTURE.md` Section 4 with `backend/app/schemas/screening.py`.
2. Merge Codex PR #3 (`src/aurora/quality/`) onto `main` / integration branch and verify `QualityAssessmentAdapter` with real `aurora.quality` unit/integration tests.
3. Complete Phase 5 GPU training, confidence calibration, and a validated `EyeDetector` before enabling `calibrated=True` in research evaluations.
