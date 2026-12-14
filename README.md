# AURORA

**Automated Unified Retinal & Ocular Recognition Assistant**

AURORA is a smartphone-based anterior eye screening system. A user captures a close-up photo of the anterior segment (front surface) of the eye using a standard mobile camera, and the AI system performs non-diagnostic risk screening and provides guidance on whether clinical ophthalmic evaluation is recommended.

## Dataset Strategy: Baseline vs. Primary

### Why ODIR-5K Exists (`datasets.baseline`)

- **Purpose:** Retinal AI baseline experimentation.
- **Role in AURORA:** Reference/baseline benchmark only — **not the final smartphone anterior eye dataset** and **not intended for final production screening**.
- **Modality:** Clinical retinal fundus photography (`andrewmvd/ocular-disease-recognition-odir5k`), which captures internal structures (optic disc, macula, retinal vessels) through specialized fundus cameras rather than external smartphone photography.

### Why a New Anterior Segment Dataset Is Needed (`datasets.primary`)

ODIR-5K fundus images do not match AURORA's real-world mobile camera input. When a user points a smartphone camera at their eye, the image captures the **anterior segment and external ocular structures** (cornea, conjunctiva, pupil/lens visibility, sclera, and eyelids) under everyday lighting.

To bridge this domain gap, AURORA adopts **Eye Diseases Classification** (`orvile/eye-diseases-classification`, originally published on Mendeley Data, DOI `10.17632/n9zp473wfw.1`, CC BY 4.0) as the **primary anterior-segment dataset**:

- **Modality:** External / anterior-segment eye photography aligned with mobile camera capture.
- **Classes (5 categories, 2,298 raw images):**
  - `Cataract` (544 images) — visible lens clouding/opacity
  - `Conjunctivitis` (357 images) — conjunctival redness, irritation, discharge
  - `Eyelid` (525 images) — eyelid drooping, swelling, or lumps
  - `Uveitis` (223 images) — ocular redness and anterior inflammation
  - `Normal` (649 images) — healthy external eye appearance

## AURORA Final Input/Output Workflow

```text
[1. Mobile Camera Capture]
   User captures a close-up photo of the anterior eye using a standard smartphone camera.
          │
          ▼
[2. Image Quality & Domain Screening] (planned)
   Validate framing, focus, lighting, and anterior-eye visibility before inference.
          │
          ▼
[3. Anterior Eye AI Risk Screening] (planned)
   Classify visible anterior-segment risk patterns (e.g., Normal, Cataract,
   Conjunctivitis, Uveitis, Eyelid abnormalities) with confidence scores.
          │
          ▼
[4. Screening Guidance & Triage Output] (planned)
   Return an interpretable risk summary, non-diagnostic disclaimer, and clear
   guidance on seeking professional ophthalmic care.
```

> **Important Research & Safety Disclaimer:** AURORA is a non-diagnostic screening and referral-support research project—**NOT clinically validated** and **NOT a replacement for an ophthalmologist**. On `feature/round-4-backend-integration`, `backend/app/` provides a fail-closed FastAPI research API (`GET /health`, `GET /ready`, `GET /api/v1/capabilities`, `POST /api/v1/image-quality`, `POST /api/v1/screening`) connected to `frontend/src/{api,config,safety}.js` with deterministic red-flag escalation (`configs/safety_rules.yaml`, `DRAFT_FOR_CLINICAL_REVIEW`). Because no calibrated eye-visibility detector or calibrated classifier is active yet, non-urgent screenings fail closed to `UNABLE_TO_ASSESS` and never issue `GREEN` clearance. Internal Phase 4 test accuracy (`85.51%`, `n=283`) reflects a 2-epoch CPU verification run on cleaned web images and is **not** diagnostic accuracy or clinical reliability.

## Persistent Project Documentation

Start with these Phase 4.1 handover documents before running experiments or extending the system:

- [AGENTS.md](AGENTS.md) — Contributor & AI agent rules, hardware constraints, branch divergence, and known bugs
- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — Mission, target user journey, dataset provenance, and domain limitations
- [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md) — Evidence-tagged status of git branches, ML baseline, frontend, backend, and bugs
- [docs/ROADMAP.md](docs/ROADMAP.md) — Phased plan from Phase 4.1 stabilization through Phase 5–7 hardening
- [docs/ENGINEERING_HANDOVER.md](docs/ENGINEERING_HANDOVER.md) — Environment setup, verified CLI commands, git merge guide, and bug backlog
- [docs/DECISION_LOG.md](docs/DECISION_LOG.md) — Key decisions and documented corrections
- [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) — End-to-end 11-stage pipeline, fail-closed adapters, and API design
- [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) — Local FastAPI/PWA startup, Docker Compose, env vars, and CPU rules
- [docs/handoffs/ROUND_4_ANTIGRAVITY.md](docs/handoffs/ROUND_4_ANTIGRAVITY.md) — Round 4 backend/frontend integration handover and verified contracts
- [docs/learning/ROUND_4_BACKEND_GUIDE.md](docs/learning/ROUND_4_BACKEND_GUIDE.md) — Beginner-friendly FastAPI, upload, and fail-closed safety guide
- [context.md](context.md) — Concise repository handoff summary

## Project Structure

```text
AURORA/
├── backend/            # Backend service (API layer)
├── frontend/           # Frontend web application
├── configs/            # YAML configuration files (datasets, parameters)
├── data/               # Dataset storage (raw, processed, train, val, test)
├── models/             # Model checkpoints and trained artifacts
├── notebooks/          # Exploratory data analysis and prototyping notebooks
├── scripts/            # Utility scripts for dataset acquisition
├── src/aurora/         # Core Python package
├── reports/            # Evaluation reports and generated figures
├── tests/              # Automated test suite
├── docs/               # Project documentation and architecture decisions
├── experiments/        # Experiment tracking notes and summaries
└── logs/               # Runtime and training logs
```

## Try the Research Prototype (Frontend + FastAPI Backend)

The [Aurora PWA](frontend/README.md) includes an English and Hindi symptom flow, offline question audio, local deterministic red-flag evaluation (`frontend/src/safety.js`), local photo capture, an on-screen report, and three fictional screening examples. It connects to the FastAPI backend (`backend/app/`, see [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) and [backend/tests/](backend/tests/)) for `/api/v1/capabilities` and `/api/v1/screening`, failing closed to `UNABLE_TO_ASSESS` whenever quality gating or calibration is unavailable. Run both locally from the repository root:

```bash
# Terminal 1: FastAPI backend
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Static frontend PWA
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173) and select **Start eye check** or **Explore sample results**. Read [context.md](context.md), [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md), and [docs/handoffs/ROUND_4_ANTIGRAVITY.md](docs/handoffs/ROUND_4_ANTIGRAVITY.md) for the project handoff, dependencies, and next steps.

## Public Data Pipeline (research preparation)

Public-data acquisition, representation, EDA, deduplication, splitting, and CPU batch verification are implemented in `src/aurora/public_data/` (manifests/reports are committed under `reports/public_data/v1/`; raw archives and prepared PNGs are excluded from Git and materialized on demand).

```bash
python -m pip install -r requirements-data.txt
python scripts/run_public_data_pipeline.py --report reports/public_data/reproduced
```

- [Pipeline guide](docs/public_data_pipeline.md): sources, reproducibility, schemas, and limitations.
- [Generated EDA](reports/public_data/v1/README.md): actual source/class distributions (`2,951` canonical images) and plots.
- [Data card](docs/public_data_card.md): what the research dataset represents and where it falls short.
- [Public preprocessing config](configs/public_preprocessing_config.yaml): integration with the existing PyTorch DataLoaders.

The pipeline uses pinned public archives and upstream research labels. No private data collection is required for this phase. Clinical validation and patient independence are not established by public-data preparation.

## Getting Started

### 1. Environment Setup

Create and activate a Python virtual environment, then install dependencies and the editable `aurora` package (`pip install -e .` is required so `scripts/*.py` can import `aurora` without `PYTHONPATH=src`):

```bash
python -m venv .venv
source .venv/bin/activate        # Fish shell: source .venv/bin/activate.fish
pip install -r requirements.txt
pip install -e .
```

For development tools (testing, linting, formatting — note `pytest` and `ruff` are not installed in `.venv` by default):

```bash
pip install -r requirements-dev.txt
```

### 2. Configuration

Copy the example environment file and configure your credentials (including Kaggle API credentials):

```bash
cp .env.example .env
```

Ensure your Kaggle API token is configured (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables).

Dataset sources, modalities, roles, and paths are configured in `configs/dataset_config.yaml` under `datasets.baseline` and `datasets.primary`.

### 3. Download Datasets

Download the **primary anterior-segment dataset** into `data/raw/eye-diseases-classification/`:

```bash
python scripts/download_anterior_dataset.py
```

Download the **baseline retinal dataset (ODIR-5K)** into `data/raw/odir-5k/`:

```bash
python scripts/download_datasets.py
```

### 4. Baseline Model Training, Evaluation & Inference (Phase 4 Research Only)

> **Confounding & Compute Warning:** On this branch, `100%` (`649/649`) of `Normal` images in `orvile/eye-diseases-classification` are `41–89 px` square thumbnails (`mean 56.2×56.2 px`) vs. `201.6–351.6 px` average width for pathological classes, creating a severe upscaling-blur shortcut. Internal test accuracy (`85.51%`, `n=283`) is **not** diagnostic accuracy or clinical reliability. Run substantial multi-epoch or unfrozen training on **Google Colab or Kaggle GPU**, not prolonged local CPU runs.

```bash
# Train the Phase 4 MobileNetV3-Large baseline (use --max-batches 2 for a quick CPU smoke test)
python scripts/train_baseline.py --config configs/training_config.yaml

# Evaluate a saved checkpoint on the test or val split
python scripts/evaluate_model.py --checkpoint models/checkpoints/best_model.pt --split test

# Run experimental single-image inference (uncalibrated probabilities; research use only)
python scripts/predict.py path/to/eye_image.jpg --checkpoint models/checkpoints/best_model.pt
```

## License

See repository license terms when added. Dataset licenses remain governed by their upstream providers (`CC BY 4.0` for `orvile/eye-diseases-classification`).
