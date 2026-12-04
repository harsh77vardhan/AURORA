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

### 2.4 Tests
```bash
# Runs model unit tests without needing local datasets
python -m unittest tests/test_models.py -v

# Preprocessing unit tests (NOTE: test_preprocessing.py:51 fails without local data/train|val|test)
python -m unittest discover -s tests -v
```

---

## 3. Git Branch Reconciliation Guide `[VERIFIED]`

Current state on branch `stabilize/phase-4.1-repo-handover`:
- Local `main` (`b976e3d`) is **4 commits ahead and 5 commits behind** `origin/main` (`992ab9b`, PR #1 `docs/healthy-eye-data-audit`).
- `stabilize/phase-4.1-repo-handover` was branched from `b976e3d` and holds the local frontend PWA commits (`75fcd2c..b976e3d`), the uncommitted Phase 4 ML baseline files, and Phase 4.1 handover docs.
- `origin/main` (`992ab9b`) holds the `v1` public data audit pipeline (`src/aurora/public_data/`, `configs/{public_data,data_sources}.json`, `configs/public_preprocessing_config.yaml`, `scripts/{audit_incoming_data,run_public_data_pipeline,verify_overlap_audits}.py`, `docs/{healthy_eye_data_audit,data_intake,data_phase_status,public_data_card,public_data_pipeline}.md`, `reports/public_data/v1/`).

### Safe Reconciliation Workflow (Next Integration Step)
1. **Verify clean commit on `stabilize/phase-4.1-repo-handover`:** Review `git status` and commit tracked code/docs carefully—**never** commit `data/`, `models/checkpoints/*.pt`, `models/trained/*.pt`, `.env`, or personal images.
2. **Inspect overlap with `origin/main` before merging:**
   ```bash
   git fetch origin
   git diff --stat stabilize/phase-4.1-repo-handover..origin/main
   ```
3. **Merge `origin/main` into an integration branch (no `--force`, no rebase rewriting shared history):**
   ```bash
   git checkout -b integrate/phase-4.1-and-public-data stabilize/phase-4.1-repo-handover
   git merge origin/main
   ```
4. **Resolve overlapping documentation/configs carefully:** Check `README.md`, `docs/README.md`, `configs/README.md`, `scripts/README.md`, `tests/README.md`, `requirements*.txt`, and `.gitignore` so neither the Phase 4 baseline nor the `v1` public data pipeline is dropped.
5. **Run all tests after merge:** `test_models.py`, `test_intake_audit.py`, `test_public_data_pipeline.py`, and JS checks.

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
