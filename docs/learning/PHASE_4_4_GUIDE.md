# AURORA Phase 4.4 Beginner Learning Guide

Welcome! This guide explains how AURORA's machine learning (ML) and data-auditing experiments work in plain English—no heavy math required.

---

## 1. What Each Experiment Does

AURORA has three main lines of ML/data experiments so far:

1. **Baseline CNN (`scripts/train_baseline.py`):**
   - Trains an image classifier (`MobileNetV3-Large`) to sort anterior-eye photos into 5 categories: `Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, and `Uveitis`.
   - Think of it as a "smoke test" to prove the training pipeline works end-to-end (`85.51%` internal test accuracy on `n=283` cleaned web images).
   - **Important:** That `85.51%` number is **not** clinical accuracy! It only checks that the code trains and evaluates cleanly.

2. **Shortcut-Bias Audit (`scripts/run_shortcut_bias_audit.py`, `docs/DATASET_BIAS_REPORT.md`):**
   - Asks a sneaky question: *"Can a super-simple model guess whether an eye is `Normal` or `Abnormal` WITHOUT even looking at the eye—just by looking at image width, height, file size, and average brightness?"*
   - Spoiler: On the original baseline dataset (`data/train` vs `data/val`), simple tabular models (`LogisticRegression` and `DecisionTreeClassifier`) got **100.00% accuracy** just from metadata!

3. **Candidate Dataset Variants & Confounding Mitigation (`v1` in `reports/public_data/v1/`):**
   - To fix the shortcut problem, we merged 3 public datasets into `v1` (`2,951` images) and tested two candidate subsets in `run_shortcut_bias_audit.py`:
     - **High-resolution subset (`min_side >= 224`):** Keeps only larger images so tiny thumbnails can't give away the `Normal` class. Shortcut accuracy drops from `100%` to `74.09%` (barely above the `71.82%` majority guess), **but** it accidentally drops almost all `Eyelid` images (`1` in train, `0` in val).
     - **Resolution-balanced subset:** Matches the exact count of `Normal` and `Abnormal` images inside each size bucket (`under_100px`, `224px_or_more`). Even then, residual shortcuts like `aspect_ratio` and `size_bytes` still give `79.31%` accuracy—proving we need better data curation and standardized preprocessing, not just `v1` alone.

---

## 2. Why Dataset Confounding Matters (The `Normal` Thumbnail Example)

Imagine you're studying for a biology exam using flashcards:
- All **healthy** animal flashcards happen to be tiny **postage-stamp** photos (`41–89 px`).
- All **sick** animal flashcards happen to be **large** photos (`224+ px`).

If you memorize *"tiny photo = healthy"*, you'll get 100% on the flashcards—**without learning a single thing about biology!** The moment someone hands you a normal-sized smartphone photo of a healthy eye (like `my_eye.jpeg` at `1600×1460`), you'll get confused and guess it's sick (`Eyelid 41.45%`, `Normal 8.07%`).

In ML, this is called **dataset confounding** (or **shortcut learning**): the model latches onto an accidental clue (image size, compression, background) instead of the actual medical feature.

---

## 3. How a Training Pipeline Works

Every PyTorch training run in AURORA follows this 7-step assembly line:

1. **Data (`src/aurora/data/dataset.py`, `dataloader.py`):** Loads image paths and class labels from `data/train`, `data/val`, `data/test` in batches (e.g., 32 images at a time).
2. **Transforms (`src/aurora/data/transforms.py`):** Converts every image to RGB, resizes/letterboxes it to `224×224`, applies random flips/rotations during training (augmentation) so the model doesn't memorize exact pixel positions, and normalizes pixel values.
3. **Model (`src/aurora/models/model.py`):** Passes the `224×224` image tensor through `MobileNetV3-Large` to output 5 raw scores (one per class).
4. **Loss (`src/aurora/models/losses.py`):** Measures how wrong the model's predictions were (`CrossEntropyLoss`). High loss = big mistake; low loss = close to the right answer.
5. **Optimizer (`src/aurora/models/trainer.py`):** Uses `AdamW` to nudge the model's trainable weights slightly in the direction that lowers the loss, while `CosineAnnealingLR` gradually shrinks the step size (learning rate).
6. **Validation (`evaluate_model` / `trainer.py`):** After each epoch (one full pass over the training set), runs the model on `val` **without** updating weights to check if it generalizes to unseen images.
7. **Checkpoint (`models/checkpoints/best_model.pt`):** Saves the model weights whenever validation improves, using `torch.load(..., weights_only=True)` when loading them back safely.

---

## 4. How Transfer Learning Works

Training a vision model from scratch requires hundreds of thousands of images. **Transfer learning** lets us stand on the shoulders of a model already trained on ImageNet (1.2M everyday photos):

- **Frozen `features` (`freeze_backbone: true`):** The early convolutional layers (`model.features` in `MobileNetV3-Large`, `2,971,952` parameters) already know how to spot edges, textures, and shapes. We freeze them (`requires_grad = False`) so training is fast on CPU and doesn't destroy those general visual skills.
- **Trainable `classifier`:** We replace the final prediction layer (`classifier[3]`, `Linear(1280, 5)`) and keep the classifier head trainable (`1,236,485` trainable parameters total = `29.38%` of the model, including `classifier[0]` `Linear(960, 1280)` and `classifier[3]`). Only these top layers adapt to eye photos.
- **Progressive Fine-Tuning (Future GPU Phase):** Once we have cleaner, less-confounded data and a GPU, we can call `unfreeze_backbone(model)` (`src/aurora/models/model.py`) with a much smaller learning rate so the deeper `features` layers gently specialize for anterior-eye anatomy.

---

## 5. What Each Key Python File Does

### Inside `src/aurora/`
| File | What It Does |
| :--- | :--- |
| `src/aurora/data/config.py` | Reads `configs/preprocessing_config.yaml` (image size, augmentation, normalization). |
| `src/aurora/data/dataset.py` | `AnteriorEyeDataset`: maps folder names (`Cataract`, `Normal`, etc.) to integer class IDs. |
| `src/aurora/data/transforms.py` | Builds train/eval image transforms (`EnsureRGB`, `LetterboxResize`, normalization). |
| `src/aurora/data/dataloader.py` | `create_dataloaders()`: packages `train`, `val`, and `test` datasets into PyTorch `DataLoader`s. |
| `src/aurora/models/config.py` | Reads `configs/training_config.yaml` into typed dataclasses. |
| `src/aurora/models/model.py` | `build_model()`, `unfreeze_backbone()`, `count_parameters()` for `mobilenet_v3_large`, `efficientnet_b0`, `resnet18`. |
| `src/aurora/models/losses.py` | `build_loss()`: creates `CrossEntropyLoss` (with optional label smoothing). |
| `src/aurora/models/metrics.py` | Computes accuracy, macro-F1, recall, ROC-AUC, and confusion matrices. |
| `src/aurora/models/trainer.py` | `train_baseline()`: runs the epoch loop, `EarlyStopping`, checkpoint saving/resuming, and history logging. |
| `src/aurora/models/evaluator.py` | `evaluate_model()` and `save_evaluation_artifacts()` (metrics JSON + confusion matrix PNG). |
| `src/aurora/models/inference.py` | `load_checkpoint_for_inference()`, `predict_batch()`, `predict_image()` for safe inference. |
| `src/aurora/public_data/` | `acquisition.py`, `eda.py`, `pipeline.py`: downloads, deduplicates, audits overlaps, and builds `v1` public data splits. |

### Inside `scripts/`
| Script | What It Does |
| :--- | :--- |
| `scripts/prepare_dataset.py` | Cleans raw images, clusters near-duplicates (`dhash`/`mhash`), and creates `data/{train,val,test}`. |
| `scripts/run_public_data_pipeline.py` | Reproduces the `v1` public-data corpus and `reports/public_data/v1/manifest.csv`. |
| `scripts/run_shortcut_bias_audit.py` | Runs the metadata-only shortcut audit across baseline and `v1` candidate subsets. |
| `scripts/train_baseline.py` | Trains the baseline CNN from `configs/training_config.yaml` and evaluates on `test`. |
| `scripts/evaluate_model.py` | Evaluates any saved `.pt` checkpoint on `val` or `test`. |
| `scripts/predict.py` | Runs single-image inference from the command line and prints class probabilities. |

---

## 6. Reproducing Experiments Step-by-Step

### Environment Setup (Fish Shell on Local CPU)
```fish
cd /home/harsh/Documents/AURORA
source .venv/bin/activate.fish
pip install -e .
```

### Run Unit Tests (Fast, CPU-only)
```fish
python -m unittest discover -s tests -p 'test_*.py' -v
```

### Reproduce the Shortcut-Bias Audit (Fast, CPU-only)
```fish
python scripts/run_shortcut_bias_audit.py
```
Outputs are saved to `reports/bias_audit/shortcut_bias_metrics.json`.

### Quick Smoke Test of Training (CPU-safe, 2 batches only)
```fish
python scripts/train_baseline.py --max-batches 2
```
> **Compute Rule:** Never run full multi-epoch or unfrozen-backbone training on your local laptop CPU. Use **Google Colab** or **Kaggle GPU** for full training runs (`device: "auto"` in `configs/training_config.yaml` will automatically pick `cuda` when a GPU is available).

### Single-Image Prediction Check
```fish
python scripts/predict.py path/to/eye_image.jpg --checkpoint models/checkpoints/best_model.pt
```

---

## 7. Three Practical Exercises You Can Try Yourself

### Exercise 1: Count Trainable Parameters by Layer
- **Goal:** Write a 10-line Python snippet (or inspect in interactive Python) that calls `build_model("mobilenet_v3_large", freeze_backbone=True)` and prints which submodules (`features` vs `classifier[0]` vs `classifier[3]`) have `requires_grad=True`.
- **Hint:** Loop over `model.named_parameters()` and check `param.requires_grad` and `param.numel()`.
- **Verify:** Total parameters should equal `4,208,437` and trainable parameters should equal `1,236,485` (`count_parameters(model)`).

### Exercise 2: Inspect the Shortcut-Bias Metrics JSON
- **Goal:** Read `reports/bias_audit/shortcut_bias_metrics.json` with Python's `json` module and print the top 3 most important Decision Tree features for Regime 1 (original baseline) vs Regime 4a (`v1` resolution-balanced).
- **Hint:** Look at how `scripts/run_shortcut_bias_audit.py` structures the dictionary keys for each regime.
- **Verify:** Compare your printed numbers against `docs/DATASET_BIAS_REPORT.md` Section 5 (`max_side` `0.9612` in Regime 1; `aspect_ratio` `0.5344` in Regime 4a).

### Exercise 3: Add a CLI `--json` Flag Practice (Local Scratch Only)
- **Goal:** Read `scripts/predict.py` (`format_prediction_output`) and see how it formats `result` into human-readable text. In a scratch copy or practice branch, add a `--json` flag to print `json.dumps(result, indent=2)` instead.
- **Hint:** `predict_image(...)` already returns a clean Python `dict` with `"predicted_class"`, `"confidence"`, and `"probabilities"`.
- **Verify:** Run `python -m unittest tests/test_models.py -v` after any edit to ensure existing inference tests still pass.
