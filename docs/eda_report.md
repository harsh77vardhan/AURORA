# AURORA Exploratory Data Analysis (EDA) Report

**Generated from:** `scripts/run_eda.py` using `configs/dataset_config.yaml`  
**Primary Dataset:** `data/raw/eye-diseases-classification/` (`orvile/eye-diseases-classification`)  
**Baseline Reference:** `data/raw/odir-5k/` (`andrewmvd/ocular-disease-recognition-odir5k`)  
**Artifacts Directory:** `reports/eda/`

---

## 1. Dataset Overview

### 1.1 Primary Anterior Eye Dataset (`datasets.primary`)

- **Resolved Root Directory:** `data/raw/eye-diseases-classification/Image Dataset on Eye Diseases Classification (Uveitis, Conjunctivitis, Cataract, Eyelid) with Symptoms and SMOTE Validation/`
- **Structure:** Class-per-folder image classification layout with 5 subdirectories (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`).
- **Total Valid Images:** **2,298** (`0` corrupted, `0` unreadable, `0` non-image/unexpected files).
- **Total Raw Footprint:** **40.85 MB** (on-disk uncompressed image files).

### 1.2 Baseline Reference Dataset (`datasets.baseline`)

- **Directory:** `data/raw/odir-5k/` (untouched; retained exclusively as a retinal AI baseline reference, **not** for smartphone anterior eye production screening).
- **Verified Metadata:** `full_df.csv` contains **6,392** rows across **19** columns (`ID`, `Patient Age`, `Patient Sex`, `Left-Fundus`, `Right-Fundus`, diagnostic keywords, 8 label flags `N/D/G/C/A/H/M/O`, `filepath`, `labels`, `target`, `filename`), alongside **6,392** image files in `preprocessed_images/`.

---

## 2. Methodology

EDA was executed reproducibly via `scripts/run_eda.py` (`seed=42` from `configs/dataset_config.yaml`), without altering any raw files:

1. **Structural & File Validation:** Recursively scanned all subdirectories under the primary dataset root; validated extensions and non-zero byte sizes.
2. **Decode & Image Property Extraction:** Opened every image with Pillow (`Image.verify()` followed by full `.load()`), extracting decoded PIL format, color mode/channels, pixel dimensions (`width × height`), aspect ratio (`width / height`), and file size (KB).
3. **Duplicate & Leakage Screening:**
   - Computed **SHA-256** hashes to detect byte-identical duplicates.
   - Computed **64-bit perceptual difference hashes (dHash)** (EXIF-transposed grayscale `9×8` resize) to detect exact perceptual matches (Hamming distance `0`) and near-duplicates (Hamming distance `<= 3`), both intra-class and cross-class.
   - Inspected filenames for pre-existing augmentation prefixes (`aug_*`) and parenthetical copy suffixes (`*(1).jpg`).
4. **Class Distribution & Visualization:** Generated CSV/JSON summaries and diagnostic charts in `reports/eda/`.

---

## 3. Findings

### 3.1 Class Distribution & Imbalance

| Class | Images | Share (%) | Ratio to Majority (`Normal`) | Ratio to Minority (`Uveitis`) | Deficit from Majority | Pre-Augmented (`aug_*`) Files |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 649 | 28.24% | 1.000 | 2.91 | 0 | 0 |
| `Cataract` | 544 | 23.67% | 0.838 | 2.44 | 105 | 187 |
| `Eyelid` | 525 | 22.85% | 0.809 | 2.35 | 124 | 84 |
| `Conjunctivitis` | 357 | 15.54% | 0.550 | 1.60 | 292 | 39 |
| `Uveitis` | 223 | 9.70% | 0.344 | 1.00 | 426 | 30 |
| **Total** | **2,298** | **100.00%** | — | **2.91x max/min** | — | **340 (14.79%)** |

- **Class Imbalance:** Moderate imbalance with a **2.91×** ratio between `Normal` (649) and `Uveitis` (223). Mean class size is **459.6** images.
- **Note on Upstream Metadata:** Although the upstream Kaggle/Mendeley description references SMOTE-balanced counts of 649 per class, the downloaded Kaggle archive reflects the pre-SMOTE class counts (`544`, `357`, `525`, `649`, `223`) while already containing **340** `aug_*`-prefixed images in the 4 pathological classes.

![Class Distribution](../reports/eda/class_distribution.png)

### 3.2 Image Formats, Color Channels, Dimensions & Aspect Ratio

- **Extensions:** `.jpg` (1,767), `.jpeg` (492), `.png` (39).
- **Decoded Formats & Color Modes:**
  - `JPEG` / `RGB` (3 channels): **2,259** images (98.30%)
  - `PNG` / `RGBA` (4 channels, with alpha): **39** images (1.70% — 35 in `Conjunctivitis`, 4 in `Cataract`)
- **Overall Dimensions:**
  - **Width (px):** min `41`, p25 `64.0`, median `205.0`, mean `217.67`, p75 `303.5`, max `2,657`
  - **Height (px):** min `41`, p25 `64.0`, median `163.0`, mean `168.26`, p75 `224.0`, max `2,513`
  - **Unique Resolutions:** `1,241` distinct `(width, height)` pairs across `2,298` images.
  - **Sub-224px Images:** **1,725** of 2,298 images (**75.07%**) have `width < 224` or `height < 224`.
- **Aspect Ratio (`width / height`):**
  - Range: `0.5094` to `2.9160` (median `1.1881`, mean `1.2453`).
  - Orientation breakdown: **1,398** landscape (`> 1.05`), **776** near-square (`0.95–1.05`), **124** portrait (`< 0.95`).
- **File Size (KB):** min `1.81`, median `7.61`, mean `18.20`, max `2,034.52`.

#### Per-Class Resolution & Metadata Breakdown

| Class | Count | Mean W×H (px) | Min W×H (px) | Max W×H (px) | Images `<100×100` px | Median Aspect Ratio | Mean Size (KB) | PNG (`RGBA`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cataract` | 544 | 288.0 × 230.2 | 64 × 57 | 2657 × 2513 | 16 | 1.252 | 28.48 | 4 |
| `Conjunctivitis` | 357 | 351.6 × 251.6 | 117 × 120 | 741 × 557 | 0 | 1.387 | 39.92 | 35 |
| `Eyelid` | 525 | 201.6 × 150.5 | 61 × 53 | 351 × 238 | 36 | 1.341 | 7.22 | 0 |
| `Normal` | 649 | **56.2 × 56.2** | **41 × 41** | **89 × 89** | **649 (100%)** | **1.000** | **3.60** | 0 |
| `Uveitis` | 223 | 339.4 × 251.8 | 69 × 44 | 612 × 612 | 7 | 1.412 | 26.70 | 0 |

![Image Properties Analysis](../reports/eda/image_resolution_analysis.png)

### 3.3 Visual Inspection & Data Quality

- **Corruption / Unreadable Files:** `0` corrupted images and `0` zero-byte or non-image files.
- **Exact Byte Duplicates (SHA-256):** `1` duplicate group (1 redundant file), intra-class:
  - `Cataract/184.JPG` and `Cataract/534.JPG`
- **Perceptual Exact Duplicates (dHash distance = 0):** `44` groups (`45` redundant files), all intra-class (`0` cross-class), mostly linking original photos to `aug_*` copies or re-saved variants.
- **Near-Duplicates (dHash distance `1..3`):** `89` hash pairs total, including **2 cross-class near-duplicate pairs** requiring manual review before splitting.
- **Parenthetical Copy Filenames:** `4` filenames match `*(n).*` (e.g., `106(1).jpg`).

![Sample Images Grid](../reports/eda/sample_images_grid.png)

---

## 4. Problems Discovered

1. **Severe Resolution & Compression Confounding on the `Normal` Class (Critical Shortcut Risk):**
   - **100% of `Normal` images (649 / 649)** are tiny square thumbnails between `41×41` and `89×89` pixels (mean `56.2×56.2`, mean `3.60 KB`, median aspect ratio `1.000`), visibly pixelated when upscaled (see `sample_images_grid.png`).
   - By contrast, pathological classes (`Conjunctivitis`, `Uveitis`, `Cataract`) average `288–352 px` wide and `26.7–39.9 KB`, with zero `<100×100` images in `Conjunctivitis`.
   - **Risk:** A naive classifier trained on resized raw images can achieve artificially high accuracy by detecting **upscaling blur, square aspect ratio, or JPEG blockiness** rather than actual eye health—causing catastrophic failure on sharp high-resolution smartphone photos of healthy eyes.

2. **Pre-Existing Augmented Images (`aug_*`) Mixed into Raw Classes (Data Leakage Risk):**
   - `340` files (`14.79%`) across `Cataract` (187), `Eyelid` (84), `Conjunctivitis` (39), and `Uveitis` (30) have `aug_` prefixes and show strong perceptual overlap with original images.
   - **Risk:** A standard random stratified split will place augmented variants of the same eye across both `train` and `val`/`test`, inflating validation metrics.

3. **Channel & Format Heterogeneity (`RGB` vs. `RGBA`):**
   - `39` PNG images use 4-channel `RGBA` mode (`35` in `Conjunctivitis`, `4` in `Cataract`), whereas `2,259` JPEGs use 3-channel `RGB`.

4. **Intra-Class Duplicates & Cross-Class Near-Duplicates:**
   - `1` exact SHA-256 duplicate, `44` dHash-0 duplicate groups, and `2` cross-class near-duplicate pairs (`dHash <= 3`).

5. **Class Imbalance (`Uveitis` Under-Represented):**
   - `Uveitis` has `223` images (`9.70%`, and `193` non-`aug_` images) vs. `649` for `Normal` (`2.91×` imbalance).

---

## 5. Recommendations for Preprocessing (Next Stage)

> *Note: Preprocessing has intentionally **not** been implemented yet.*

1. **Mitigate `Normal` Resolution Confounding Before Training:**
   - Supplement `Normal` with higher-resolution healthy external eye images (or evaluate resolution-matched normalization / controlled downscale-blur augmentation across all classes during training) so the model cannot rely on sharpness/resolution as a proxy for disease.
   - Inspect `sample_images_grid.png` and verify `Normal` behavior on real smartphone photos early during baseline validation.
2. **Deduplicate & Group Before Train/Val/Test Splitting:**
   - Remove exact SHA-256 duplicates (`Cataract/534.JPG`) and inspect/resolve the `2` cross-class near-duplicate pairs.
   - Cluster perceptual duplicates (`dHash <= 3`) and exclude/isolate `aug_*` files from `val` and `test` splits (keep `val`/`test` strictly limited to unique, non-augmented original images via `GroupKFold` / grouped stratified splitting).
3. **Standardize Image Mode & Aspect-Ratio Handling:**
   - Apply EXIF orientation normalization (`ImageOps.exif_transpose`), composite/convert `RGBA -> RGB` over a consistent neutral background, and use aspect-ratio-preserving letterbox padding (or careful center-cropping verified not to clip eyelid/conjunctival lesions) before resizing to model input size (e.g., `224×224`).
4. **Address Class Imbalance Inside Training Split Only:**
   - Never apply SMOTE or offline oversampling before splitting. Apply class-weighted cross-entropy / focal loss and/or on-the-fly training-only augmentations (lighting, mild color jitter, horizontal flip) tailored to smartphone capture variability.

---

## 6. Generated EDA Artifacts (`reports/eda/`)

- `reports/eda/eda_summary.json` — Complete structured metrics for primary and baseline datasets
- `reports/eda/class_distribution.csv` — Class counts, percentages, and imbalance ratios
- `reports/eda/image_metadata.csv` — Per-image dimensions, formats, modes, aspect ratios, sizes, and SHA-256 hashes
- `reports/eda/duplicates_summary.csv` — Exact SHA-256 and perceptual dHash-0 duplicate groups
- `reports/eda/class_distribution.png` — Class distribution bar chart
- `reports/eda/sample_images_grid.png` — Reproducible 5×4 sample image grid (`seed=42`)
- `reports/eda/image_resolution_analysis.png` — Multi-panel resolution, aspect ratio, file size, and format visualization
