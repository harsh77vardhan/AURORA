# AURORA Preprocessing Pipeline Report

**Configuration:** `configs/preprocessing_config.yaml`  
**Package Module:** `src/aurora/data/`  
**Verification Script:** `scripts/verify_preprocessing.py`  
**Verification Output:** `reports/preprocessing_verification.json`  
**Unit Tests:** `tests/test_preprocessing.py`

---

## 1. Pipeline Design

The preprocessing layer is strictly configuration-driven, CPU-verified, and separated from model training:

### 1.1 Configuration (`configs/preprocessing_config.yaml` + `src/aurora/data/config.py`)

- **Paths:** Relative paths to `data/train`, `data/val`, `data/test`, and `data/processed/metadata`.
- **Target Geometry:** `224 × 224` (`3` channels, `RGB`), using `resize_mode: "letterbox"` (aspect-ratio-preserving resize with `(0, 0, 0)` padding; `"direct"` resize also supported via config).
- **Normalization:** ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Training-Only Augmentation:**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.95, 1.05))`
  - `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0)` — `hue` is intentionally locked to `0.0` so clinically meaningful scleral/conjunctival redness and lens opacity hues are preserved.
- **DataLoader:** `batch_size = 32`, `num_workers = 0`, `pin_memory = false`, `seed = 42`.

### 1.2 Transform Pipelines (`src/aurora/data/transforms.py`)

- **Training Pipeline (`build_train_transforms`):**
  1. `EnsureRGB` (EXIF orientation transpose + `RGBA` -> `RGB` white-background compositing)
  2. `LetterboxResize(224, 224)` (or direct `Resize`)
  3. Stochastic training augmentations (flip, affine, color jitter)
  4. `ToTensor()` + `Normalize(mean, std)`
- **Validation / Test Pipeline (`build_eval_transforms`):**
  1. `EnsureRGB`
  2. `LetterboxResize(224, 224)`
  3. `ToTensor()` + `Normalize(mean, std)` *(deterministic; zero augmentation)*

### 1.3 Dataset & DataLoader Utilities (`src/aurora/data/dataset.py`, `src/aurora/data/dataloader.py`)

- `AnteriorEyeDataset` enforces alphabetical `class_to_idx` mapping (`Cataract: 0`, `Conjunctivitis: 1`, `Eyelid: 2`, `Normal: 3`, `Uveitis: 4`) and rejects any `aug_` filename (`forbid_aug_prefix=True`) to guard against split contamination.
- `create_dataloaders` builds seeded `train` (shuffled with `torch.Generator`), `val` (unshuffled), and `test` (unshuffled) DataLoaders.

---

## 2. Verification Results (CPU)

Executed via `.venv/bin/python scripts/verify_preprocessing.py` and `.venv/bin/python -m unittest discover -s tests -v`:

| Split | Images | Batches (`B=32`) | First Batch Shape | Tensor Range | Cross-Split SHA-256 Overlap |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `train` | 1,321 | 42 | `[32, 3, 224, 224]` | `[-2.1179, 2.6400]` | 0 (`train/val`, `train/test`) |
| `val` | 283 | 9 | `[32, 3, 224, 224]` | `[-2.1179, 2.6400]` | 0 (`val/test`) |
| `test` | 283 | 9 | `[32, 3, 224, 224]` | `[-2.1179, 2.6400]` | 0 (`train/val`, `val/test`) |

- **Image Readability & Corruption Check:** All `1,887` split images decoded cleanly with finite `float32` tensors (`0` errors, `0` NaNs/Infs).
- **Eval Determinism:** Repeated indexing of validation samples produced bitwise-identical tensors (`eval_determinism_passed = true`).
- **Unit Tests:** `4 / 4` tests in `tests/test_preprocessing.py` passed (`0.128s`).

---

## 3. Current Limitations

1. **`Normal` Class Resolution Confounding Still Present:** Because `Normal` source images are `41–89 px` square thumbnails, upscaling to `224 × 224` preserves upsampling blur relative to higher-resolution pathological images.
2. **Training-Time Imbalance Not Yet Applied:** Class weights / tempered weighted sampling analyzed in `docs/data_balance_strategy.md` have intentionally not been wired into a training loop yet.
3. **No Eye ROI Cropper / Quality Gate Yet:** Letterbox resizing operates on full raw framing (which varies from tight macro eye crops to periocular/half-face shots).

---

## 4. Next Steps

1. **Baseline Model Experimentation (Next Phase):** Implement a lightweight CPU/transfer-learning baseline training & evaluation script using `src/aurora/data/create_dataloaders()`, tracking macro-F1, balanced accuracy, and per-class confusion matrices (starting unweighted, then comparing tempered class weights from `docs/data_balance_strategy.md`).
2. **Resolution-Shortcut Stress Testing:** Test trained baseline predictions on high-resolution external healthy eyes to verify the model does not equate sharp focus with pathology.
3. **Domain Expansion (Longer-Term):** Collect consented smartphone-captured `Normal` and `Uveitis`/`Conjunctivitis` images before any pilot deployment.
