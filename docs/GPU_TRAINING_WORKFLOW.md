# AURORA GPU Training Workflow (Google Colab & Kaggle)

> **Non-Diagnostic Research Notice:**  
> AURORA is an anterior eye screening and referral-support research prototype. It is **NOT** clinically validated, **NOT** a diagnostic medical device, and **no unreviewed data is clinically approved**. Do not present training metrics as clinical accuracy.

---

## 1. Purpose & Compute Policy

AURORA's development workstation has no dedicated GPU. To avoid prolonged local CPU training:

- Run **fast synthetic verification** (`--smoke-test`) locally on CPU.
- Run **multi-epoch or backbone-unfrozen (`stage2`) training** on **Google Colab** or **Kaggle GPU** using:
  - Config template: [`configs/training_gpu_template.yaml`](../configs/training_gpu_template.yaml)
  - Training runner: [`scripts/run_gpu_training_pipeline.py`](../scripts/run_gpu_training_pipeline.py)
  - Interactive notebook: [`notebooks/aurora_gpu_training.ipynb`](../notebooks/aurora_gpu_training.ipynb)

---

## 2. Privacy & Credential Hygiene (Non-Negotiable)

1. **Never commit credentials:** Do not paste `KAGGLE_USERNAME`, `KAGGLE_KEY`, `kaggle.json`, `.env`, or tokens into notebooks, scripts, or git commits.
   - **Google Colab:** Store `KAGGLE_USERNAME` and `KAGGLE_KEY` in **Colab Secrets** (left sidebar key icon) and load them via `google.colab.userdata.get(...)`.
   - **Kaggle Notebooks:** Store credentials in **Kaggle Secrets** (`Add-ons -> Secrets`) and load them via `kaggle_secrets.UserSecretsClient()`.
2. **Public-data-only policy:** Never upload personal eye photos or private clinical images to Colab/Kaggle or commit them to the repository.
3. **Do not commit large binaries:** `data/` and `models/` are gitignored. Download exported `.pt` artifacts and `artifact_checksums.json` directly from the notebook session if needed for local inspection.

---

## 3. Pipeline Architecture

`scripts/run_gpu_training_pipeline.py` implements a two-stage transfer-learning workflow on `mobilenet_v3_large`:

| Stage | Backbone State | Default Epochs | Default LR | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | Frozen (`features` frozen) | `5` | `1e-3` | Warm up the classification head without disturbing ImageNet features |
| **Stage 2** | Unfrozen (`unfreeze_backbone`) | `10` | `1e-4` | Progressive full-backbone fine-tuning with a 10× lower learning rate |

Additional built-in safeguards:
- **Class imbalance weighting:** Supports `sqrt_inverse` ($1 / \sqrt{n_c}$ normalized to unit mean), `balanced` ($N / (K \cdot n_c)$), or `none`.
- **Safe checkpointing & resume:** Saves `best_model.pt` and `last_model.pt` with stage metadata and loads them strictly via `torch.load(..., weights_only=True)`.
- **Early stopping:** Monitors `val_macro_f1` (or `val_loss`) across stages.
- **Clinical-proxy screening metrics:** Computes **binary Abnormal-vs-Normal sensitivity and specificity** (with `Abnormal` = all non-`Normal` classes) alongside multi-class confusion matrix, per-class precision/recall/F1, and ROC-AUC.
- **Artifact integrity:** Exports `artifact_checksums.json` containing SHA-256 digests and byte sizes for the exported model, checkpoints, `metrics.json`, and `run_metadata.json`.

---

## 4. Quickstart Commands

### Local CPU Smoke Test (No Real Data Required)
```bash
.venv/bin/python scripts/run_gpu_training_pipeline.py \
  --smoke-test \
  --output-dir /tmp/aurora_gpu_smoke
```

### Colab / Kaggle GPU Run with Candidate Manifest
```bash
python scripts/run_gpu_training_pipeline.py \
  --config configs/training_gpu_template.yaml \
  --manifest reports/public_data/v1/manifest.csv \
  --prepared-root data/public_prepared/v1
```

### Resume Safely from a Checkpoint
```bash
python scripts/run_gpu_training_pipeline.py \
  --config configs/training_gpu_template.yaml \
  --manifest reports/public_data/v1/manifest.csv \
  --prepared-root data/public_prepared/v1 \
  --resume models/checkpoints/last_model.pt
```

---

## 5. Verifying Exported Artifacts

After training finishes, verify SHA-256 checksums in `models/trained/artifact_checksums.json`:
```bash
python -c "
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('models/trained/artifact_checksums.json').read_text())
for name, item in manifest['artifacts'].items():
    actual = hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
    assert actual == item['sha256'], f'Mismatch: {name}'
    print(f'OK {name}: {actual[:16]}...')
"
```
