# AURORA Engineering Handover & Runbook

This guide gives a new contributor or AI agent exact, verified steps to set up the repository, run existing scripts and tests, reconcile the diverged branches, and fix known bugs.

---

## 1. Environment Setup (Linux / Fish Shell) `[VERIFIED]`

Owner hardware: **ASUS VivoBook, AMD Ryzen 5, 16 GB RAM, no dedicated GPU, Linux CachyOS, Fish shell.**

```fish
# 1. Create virtual environment (if not already present)
python3 -m venv .venv

# 2. Activate (Fish shell; use `source .venv/bin/activate` in Bash/Zsh)
source .venv/bin/activate.fish

# 3. Install core dependencies + dev tools + editable package
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

> **Why `pip install -e .` is required:** `scripts/*.py` import `aurora.*` directly (e.g., `from aurora.data import ...`). Without an editable install (or `PYTHONPATH=src`), running `python scripts/predict.py ...` fails with `ModuleNotFoundError: No module named 'aurora'`.  
> **Current `.venv` note:** As of Phase 4.1 inspection, `aurora` is editable-installed in `.venv`, whereas `pytest` and `ruff` from `requirements-dev.txt` are **not** yet installed in `.venv`.

### Hardware & Compute Policy `[USER CONSTRAINT]`
- **Do NOT run prolonged multi-epoch or unfrozen-backbone training locally on CPU.**
- Run substantial training/ablation jobs on **Google Colab or Kaggle GPU**, reserving local CPU runs for `--max-batches 2` smoke tests, evaluation, and unit tests.

---

## 2. Common Verified Commands

### 2.1 Frontend Static PWA Preview & Syntax Check
```bash
# Serve the bilingual EN/HI PWA locally (no backend or build step needed)
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend

# Verify JS syntax and manifest JSON
for script in frontend/src/*.js frontend/sw.js; do node --check "$script" || exit; done
python3 -m json.tool frontend/manifest.webmanifest
```
Open `http://127.0.0.1:4173`. Note: PWA service worker and `getUserMedia` camera APIs require `localhost`/`127.0.0.1` or HTTPS.

### 2.2 Dataset & Preprocessing Pipeline (Requires Local Kaggle Data)
```bash
# Requires .env / ~/.kaggle/kaggle.json
python scripts/download_anterior_dataset.py
python scripts/run_eda.py
python scripts/prepare_dataset.py
python scripts/verify_preprocessing.py
```

### 2.3 Phase 4 Baseline Training, Evaluation & Prediction
```bash
# Quick CPU smoke test (2 batches per epoch)
python scripts/train_baseline.py --config configs/training_config.yaml --max-batches 2

# Full baseline config run (use GPU/Colab/Kaggle for larger configs)
python scripts/train_baseline.py --config configs/training_config.yaml

# Evaluate saved checkpoint on test or val split
python scripts/evaluate_model.py --checkpoint models/checkpoints/best_model.pt --split test

# Run single-image prediction (raw uncalibrated softmax probabilities; research use only)
python scripts/predict.py path/to/eye_image.jpg --checkpoint models/checkpoints/best_model.pt
```

### 2.4 Public-Data Pipeline & Verification (Materialized On Demand)
```bash
# Materialize the v1 public-data corpus (downloads ~700 MB across 3 pinned Kaggle archives)
python scripts/run_public_data_pipeline.py --report reports/public_data/reproduced

# Verify overlap audits against published v1 manifests
python scripts/verify_overlap_audits.py
```

### 2.5 Tests & Shortcut-Bias Audit
```bash
# Runs all 47 tests across models, preprocessing, intake audit, public-data pipeline, and shortcut bias
python -m unittest discover -s tests -v

# Dataset-independent tests (run without local data/train|val|test; local integration test auto-skips)
python -m unittest tests/test_models.py tests/test_preprocessing.py tests/test_intake_audit.py tests/test_public_data_pipeline.py tests/test_shortcut_bias.py -v

# Run CPU-only metadata/shortcut-bias audit (evaluates on val only)
python scripts/run_shortcut_bias_audit.py
```

---

## 3. Git Branch Integration Status `[VERIFIED]`

- `main` (`f7921e1`, PR #2) unified `stabilize/phase-4.1-repo-handover` (`33d05e1`) with `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`).
- `fix/phase-4.3-engineering-reliability` (branched from `f7921e1`) adds Phase 4.3 reliability fixes, regression tests, shortcut-bias investigation, and [FRONTEND_SAFETY_SPEC.md](FRONTEND_SAFETY_SPEC.md).
- **Note on public-data binaries:** `reports/public_data/v1/` manifests and charts are tracked in Git; `data/public_archives/`, `data/public_raw/`, and `data/public_prepared/v1/` (`2,951` PNGs) are gitignored and have been materialized and verified locally.

---

## 4. Prioritized Engineering Backlog (Verified Issues)

Fix these verified issues before Phase 5 training or backend integration:

1. **Security — Safe checkpoint loading:** Add `weights_only=True` (or migrate metadata out of pickle tensors) in `src/aurora/models/inference.py:25` and `src/aurora/models/trainer.py:345`.
2. **Trainer resume & config validation bugs:**
   - Restore `best_epoch` from checkpoint metadata instead of hardcoding `best_epoch = 1` in `src/aurora/models/trainer.py:341`.
   - Assert `cfg.model.num_classes == len(class_to_idx)` in `train_baseline()` (`src/aurora/models/trainer.py:320-325`).
3. **Symmetric flip hashing in deduplication:** Update `cluster_near_duplicates()` in `scripts/prepare_dataset.py:167-171` to compare `mhashes[i]` symmetrically as well as `dhashes[i]`.
4. **Resilient unit tests & dev tooling:**
   - Guard or mock `test_dataloaders_split_counts_and_batch_shape` (`tests/test_preprocessing.py:51`) when `data/{train,val,test}` is absent on fresh clones, and add a synthetic-directory test.
   - Install `requirements-dev.txt` in `.venv` and run `pytest` + `ruff check`.
5. **Report precision:** Preserve the clarification documented in [CURRENT_STATUS.md](CURRENT_STATUS.md) and [DECISION_LOG.md](DECISION_LOG.md) regarding `MobileNetV3-Large` trainable layers (`classifier[0..3]`).

---

## 5. Privacy & Commit Checklist

Before every `git commit` or `git push`:
- [ ] No personal eye photographs anywhere in tracked paths (only `frontend/assets/sample-eye.webp` synthetic fixture).
- [ ] No raw datasets (`data/`), `.pt` model weights (`models/`), or `.env` / Kaggle tokens staged.
- [ ] No claims of clinical validation or diagnostic accuracy in UI text, reports, or READMEs.
