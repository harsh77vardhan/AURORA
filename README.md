# AURORA

**Automated Unified Retinal & Ocular Recognition Assistant**

AURORA is a modular project for ocular disease recognition built around the **ODIR-5K** (Ocular Disease Intelligent Recognition) fundus image dataset.

## Project Structure

```text
AURORA/
├── backend/            # Backend service (API layer)
├── frontend/           # Frontend web application
├── configs/            # YAML configuration files (datasets, parameters)
├── data/               # Dataset storage (raw, processed, train, val, test)
├── models/             # Model checkpoints and trained artifacts
├── notebooks/          # Exploratory data analysis and prototyping notebooks
├── scripts/            # Utility scripts (e.g., dataset downloading)
├── src/aurora/         # Core Python package
├── reports/            # Evaluation reports and generated figures
├── tests/              # Automated test suite
├── docs/               # Project documentation and architecture decisions
├── experiments/        # Experiment tracking notes and summaries
└── logs/               # Runtime and training logs
```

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

### 3. Download Dataset

Download the ODIR-5K dataset into `data/raw/`:

```bash
python scripts/download_datasets.py
```

Dataset parameters and paths are configured in `configs/dataset_config.yaml`.

## License

See repository license terms when added.
