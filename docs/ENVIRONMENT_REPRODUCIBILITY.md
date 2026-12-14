# AURORA Environment & Test Reproducibility (Phase 4.4)

**Active Branch:** `feature/phase-4.4-training-readiness`  
**Status:** Verified local CPU development environment in `.venv` (not a clinical deployment environment).

---

## 1. Verified Python & `.venv` Package Versions

All checks below were verified on Linux (`CachyOS`, no dedicated GPU) using the project virtual environment at `.venv/bin/python` (installed editable via `pip install -e .`):

- **Python:** `3.14.10`

| Package | Version | Role / Manifest |
| :--- | :--- | :--- |
| `aurora` | `0.1.0` (editable at `/home/harsh/Documents/AURORA`) | Project package (`pyproject.toml`) |
| `torch` | `2.15.0+cpu` | Core ML framework (`requirements.txt`) |
| `torchvision` | `0.29.2+cpu` | Vision backbones & transforms (`requirements.txt`) |
| `scikit-learn` | `1.9.1` | Metrics & bias-audit models (`requirements.txt`) |
| `scipy` | `1.18.1` | Transitive scientific dependency |
| `pandas` | `3.1.1` | Manifests & tabular metadata (`requirements.txt`) |
| `numpy` | `2.5.5` | Array & image operations (`requirements.txt`, `requirements-data.txt`) |
| `pillow` | `13.0.0` | Image decoding & letterbox resizing (`requirements.txt`, `requirements-data.txt`) |
| `matplotlib` | `3.11.2` | Plots & visual reports (`requirements.txt`, `requirements-data.txt`) |
| `PyYAML` | `6.0.4` | Config parsing (`requirements.txt`) |
| `python-dotenv` | `1.2.4` | Env config loading (`requirements.txt`) |
| `kaggle` | `2.2.5` | Dataset acquisition CLI/API (`requirements.txt`) |
| `pytest` | `9.2.0` | Test runner & marker filtering (`requirements-dev.txt`, `[project.optional-dependencies].dev`) |
| `ruff` | `0.17.6` | Linter (`requirements-dev.txt`, `[project.optional-dependencies].dev`) |

### Reproducing the Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Fish: source .venv/bin/activate.fish
pip install -e ".[dev]"
```

For dataset-only / non-PyTorch CPU workflows, `requirements-data.txt` provides the lightweight subset (`pillow`, `numpy`, `matplotlib`).

---

## 2. Test Separation & Execution Guide

`pyproject.toml` configures `[tool.pytest.ini_options]` with `testpaths = ["tests"]`, `pythonpath = ["src"]`, and three registered markers:

- `unit`: Fast, dataset-independent unit tests (`tests/test_preprocessing.py`, `tests/test_models.py`).
- `integration`: Tests requiring locally materialized datasets (`data/train|val|test` or `data/public_prepared/v1`).
- `smoke`: CPU micro-training and checkpoint-resume end-to-end smoke tests (`tests/test_models.py`).

Both `tests/test_preprocessing.py` and `tests/test_models.py` use a lightweight `try: import pytest` marker helper so the suite remains 100% compatible with standard-library `unittest` even when `pytest` is not installed.

### Common Test Commands

```bash
# Run all tests (pytest)
.venv/bin/pytest -v

# Run fast dataset-independent unit tests marked `unit`
.venv/bin/pytest -m unit -v

# Run integration tests (auto-skips if data/train|val|test is absent or AURORA_SKIP_INTEGRATION=1)
.venv/bin/pytest -m integration -v

# Run CPU micro-training smoke tests (skip with -m "not smoke" or AURORA_SKIP_SMOKE=1)
.venv/bin/pytest -m smoke -v

# Run all tests skipping integration and smoke checks via environment variables
AURORA_SKIP_INTEGRATION=1 AURORA_SKIP_SMOKE=1 .venv/bin/pytest -v

# Standard-library unittest discovery (works with or without pytest installed)
.venv/bin/python -m unittest discover -s tests -v
```

### Linting

`pyproject.toml` sets `[tool.ruff]` with `line-length = 100` and `target-version = "py310"`.

```bash
.venv/bin/ruff check tests/test_preprocessing.py tests/test_models.py
.venv/bin/ruff check src tests
```

---

## 3. Test Count Progression & Discovery Parity

| Phase | Total Tests | Breakdown / Key Additions |
| :--- | :--- | :--- |
| **Phase 4.1** | `9` | Initial ML & preprocessing baseline tests (`test_preprocessing.py`: `5`, `test_models.py`: `4`). |
| **Phase 4.2** | `37` | Merged PR #1 (`docs/healthy-eye-data-audit`), adding `28` synthetic-fixture tests (`test_intake_audit.py`: `15`, `test_public_data_pipeline.py`: `13`). |
| **Phase 4.3** | `47` | Added `10` engineering-reliability & shortcut-bias tests: symmetric mirror-dHash regression test in `test_preprocessing.py` (`+1`), checkpoint security / resume / config-validation tests in `test_models.py` (`+5`), and `test_shortcut_bias.py` (`+4`). |
| **Phase 4.4** | `53+` | Added Phase 4.4 candidate-manifest tests (`tests/test_candidate_manifests.py`) and separated `unit` (`12` marked across `test_models.py` and `test_preprocessing.py`), `integration` (`1`), and `smoke` (`2`) markers in `pyproject.toml`. |

### `unittest` vs `pytest` Discovery Parity

- `python -m unittest discover -s tests -v` automatically adds the current working directory (`.`) to `sys.path`, whereas `pytest` with `pythonpath = ["src"]` only adds `src/` by default.
- `tests/test_preprocessing.py` and `tests/test_models.py` explicitly prepend the repository root to `sys.path` when needed so `from scripts...` imports resolve identically under both `pytest` and `unittest`.
- Both runners discover and execute the exact same set of `unittest.TestCase` methods (`53` collected/discovered on `feature/phase-4.4-training-readiness`).
