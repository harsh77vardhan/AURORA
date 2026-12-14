# AGENTS.md — Contributor & AI Agent Guide for AURORA

**Active Branch:** `feature/round-4-backend-integration` (branched from merged `main` at `a39f414`)  
**Status:** Integrated research prototype — **NOT clinically validated, NOT a diagnostic medical device.**

Read this file before modifying code, running experiments, or making claims about AURORA's capabilities.

---

## 1. Canonical Documentation Map

| Document | Purpose |
| :--- | :--- |
| [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) | Mission, target screening journey, dataset provenance, constraints |
| [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md) | Evidence-tagged status of git branches, ML baseline, frontend, backend, and known bugs |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phased plan from Phase 4.1 stabilization to Phase 5–7 hardening |
| [docs/ENGINEERING_HANDOVER.md](docs/ENGINEERING_HANDOVER.md) | Environment setup, CLI commands, git merge guide, and bug backlog |
| [docs/DECISION_LOG.md](docs/DECISION_LOG.md) | Architecture/research decisions and documented corrections |
| [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) | End-to-end screening pipeline, fail-closed adapters, and API design |
| [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | Local FastAPI/PWA startup, Docker Compose, env vars, and CPU rules |
| [docs/handoffs/ROUND_4_ANTIGRAVITY.md](docs/handoffs/ROUND_4_ANTIGRAVITY.md) | Round 4 backend/frontend integration handover, contracts, and next steps |
| [docs/learning/ROUND_4_BACKEND_GUIDE.md](docs/learning/ROUND_4_BACKEND_GUIDE.md) | Beginner-friendly FastAPI, multipart upload, and fail-closed safety guide |
| [context.md](context.md) | Concise repository handoff summary (frontend + research overview) |

---

## 2. Non-Negotiable Safety & Scientific Guardrails

1. **Non-Diagnostic Positioning:** `[VERIFIED]` AURORA (Automated Unified Retinal & Ocular Recognition Assistant) is an anterior eye screening and referral-support research project. Never present AURORA as clinically validated, diagnostic, or a replacement for an ophthalmologist.
2. **Never Overclaim Baseline Metrics:** `[VERIFIED]` The Phase 4 MobileNetV3-Large internal test accuracy (`85.51%`, `n=283`) is a pipeline verification metric on cleaned web-sourced images—**NOT** diagnostic accuracy or clinical reliability.
3. **Risk Assessment Must Not Rely Solely on Classifier Probabilities:** `[REPORTED]` Target triage (`GREEN` Low Risk, `YELLOW` Moderate Risk, `RED` High Risk, `UNABLE TO ASSESS`) must combine symptom answers, deterministic red-flag escalation, image eligibility/quality gates, uncertainty/abstention, and calibrated model outputs.
4. **Prevent Data & Split Contamination:** `[VERIFIED]`
   - Keep `datasets.baseline` (ODIR-5K retinal fundus images in `data/raw/odir-5k/`) strictly excluded from the anterior-segment pipeline.
   - Never place `aug_*` files or near-duplicates across `train`, `val`, and `test`.
   - Do not ignore the `Normal`-class resolution shortcut (`100%` of `Normal` images on this branch are `41–89 px` square thumbnails).
5. **Privacy & Repository Hygiene:** `[VERIFIED]` Public-data-only policy for committed research artifacts. **Never** commit personal eye photos, raw datasets (`data/`), model checkpoints (`models/`), `.env` files, or Kaggle API credentials (`~/.kaggle/kaggle.json`).

---

## 3. Git Branch Topology (Important!)

`[VERIFIED]` Repository branches were unified on `integrate/phase-4.1-and-public-data`:

- **`stabilize/phase-4.1-repo-handover` (`33d05e1`):** Preserved local frontend PWA work (`75fcd2c..b976e3d`), Phase 4 ML baseline (`src/aurora/models/`, `configs/training_config.yaml`, `scripts/{train_baseline,evaluate_model,predict}.py`, `tests/test_models.py`, `experiments/`, `reports/model/`, `models/artifact_manifest.json`), `.gitignore` hardening, and handover docs.
- **`origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`):** Contributed `src/aurora/public_data/`, `configs/{public_data,data_sources}.json`, `configs/public_preprocessing_config.yaml`, `scripts/{audit_incoming_data,run_public_data_pipeline,verify_overlap_audits}.py`, `tests/{test_intake_audit,test_public_data_pipeline}.py`, `docs/{healthy_eye_data_audit,data_intake,data_phase_status,public_data_card,public_data_pipeline}.md`, and `reports/public_data/v1/` (`2,951` canonical images documented/manifested across 3 public datasets including `1,020` `Normal` images; raw/prepared PNGs are gitignored and require `scripts/run_public_data_pipeline.py` to materialize locally).
- **Rule:** Do not force-push or drop either stream's work; `main` is updated via PR from `integrate/phase-4.1-and-public-data`. See [docs/ENGINEERING_HANDOVER.md](docs/ENGINEERING_HANDOVER.md).

---

## 4. Environment, Hardware & Tooling Rules

- **Owner Machine:** `[VERIFIED]` ASUS VivoBook, AMD Ryzen 5, 16 GB RAM, **no dedicated GPU**, Linux CachyOS, **Fish shell**.
  - Activate venv in Fish: `source .venv/bin/activate.fish` (Bash: `source .venv/bin/activate`).
- **Editable Install Required:** `[VERIFIED]` Run `pip install -e .` inside `.venv` so `scripts/*.py` can import `aurora` without `PYTHONPATH=src`.
- **Compute Policy:** `[USER CONSTRAINT]` Avoid prolonged local CPU training. Use Google Colab or Kaggle GPU for multi-epoch or backbone-unfrozen training.
- **Frontend & Backend Stack:** `[VERIFIED]` `frontend/` is a pure static HTML/CSS/ES-module PWA with zero npm/build dependencies that now integrates with `backend/app/` (FastAPI + Uvicorn) via `frontend/src/{api,config,safety}.js` while retaining offline local red-flag escalation (`frontend/src/safety.js`). `configs/safety_rules.yaml` remains `DRAFT_FOR_CLINICAL_REVIEW`.
- **Test & Lint Reality:** `[VERIFIED]`
  - `pytest` (`9.2.0`) and `ruff` (`0.17.6`) are installed in `.venv` (`pyproject.toml` configures `unit`, `integration`, and `smoke` markers).
  - Run `pytest -m unit -v` for fast dataset-independent unit tests; `backend/tests/` covers FastAPI backend and safety-routing tests; `python -m unittest discover -s tests -v` runs core Python tests cleanly (`test_local_data_dataloaders_integration` auto-skips if local `data/{train,val,test}` is absent).

---

## 5. Known Code & Documentation Landmines

`[VERIFIED]` Keep these verified bugs in mind when touching related files (details in [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md) and [docs/ENGINEERING_HANDOVER.md](docs/ENGINEERING_HANDOVER.md)):

1. **Safe Checkpoint Deserialization (`[FIXED]` in Phase 4.3):** `src/aurora/models/inference.py` and `src/aurora/models/trainer.py` now enforce `torch.load(..., weights_only=True)` without unsafe fallback.
2. **Trainer Resume & Config Validation (`[FIXED]` in Phase 4.3):** `train_baseline()` now persists/restores `best_epoch` across `resume_from`, validates `cfg.model.num_classes` and `cfg.model.class_names` against `class_to_idx`, and `scripts/predict.py` fails cleanly on missing explicit `--checkpoint`.
3. **Symmetric Hash Check (`[FIXED]` in Phase 4.3):** `cluster_near_duplicates` in `scripts/prepare_dataset.py` now compares both `dhashes[i]` and `mhashes[i]` symmetrically.
4. **Report Parameter Clarification:** `docs/model_baseline_report.md` clarifies that `features` is frozen (`2,971,952` params) while `classifier[0]` (`Linear(960, 1280)`, `1,230,080` params) and `classifier[1]` (`Hardswish()`) remained **trainable** alongside `classifier[2]` and `classifier[3]` (`Linear(1280, 5)`, `6,405` params).
5. **Frontend & Safety Rule Clinical Review:** `configs/safety_rules.yaml` (`DRAFT_FOR_CLINICAL_REVIEW`) and `docs/FRONTEND_SAFETY_SPEC.md` require clinician review before any non-research deployment. On `feature/round-4-backend-integration`, `frontend/src/api.js` currently sends `locale`/`symptoms`/`photo` while `backend/app/api/v1.py` expects `language`/`symptoms_json`/`image` (tracked in [docs/handoffs/ROUND_4_ANTIGRAVITY.md](docs/handoffs/ROUND_4_ANTIGRAVITY.md)).
