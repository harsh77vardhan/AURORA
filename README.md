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

> **Disclaimer:** AURORA is a screening and decision-support research project, not a medical diagnostic device.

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

## Public Data Pipeline (research preparation)

Public-data acquisition, representation, EDA, deduplication, splitting and CPU batch verification are implemented.

```bash
python -m pip install -r requirements-data.txt
python scripts/run_public_data_pipeline.py --report reports/public_data/reproduced
```

- [Pipeline guide](docs/public_data_pipeline.md): sources, reproducibility, schemas and limitations.
- [Generated EDA](reports/public_data/v1/README.md): actual source/class distributions and plots.
- [Data card](docs/public_data_card.md): what the research dataset represents and where it falls short.
- [Public preprocessing config](configs/public_preprocessing_config.yaml): integration with the existing PyTorch DataLoaders.

The pipeline uses pinned public archives and upstream research labels. No private data collection is required for this phase. Clinical validation and patient independence are not established by public-data preparation.

## Getting Started

### 1. Environment Setup

Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For development tools (testing, linting, formatting):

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

## License

See repository license terms when added. Dataset licenses remain governed by their upstream providers (`CC BY 4.0` for `orvile/eye-diseases-classification`).
