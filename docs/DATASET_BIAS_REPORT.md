# AURORA Dataset Shortcut-Bias Audit Report

**Status:** Phase 4.3 Engineering & Scientific Audit (`fix/phase-4.3-engineering-reliability`)  
**Script:** [`scripts/run_shortcut_bias_audit.py`](file:///home/harsh/Documents/AURORA/scripts/run_shortcut_bias_audit.py)  
**Metrics Artifact:** [`reports/bias_audit/shortcut_bias_metrics.json`](file:///home/harsh/Documents/AURORA/reports/bias_audit/shortcut_bias_metrics.json)  
**Reproducibility:** CPU-only, `random_state=42`, evaluated strictly on `val` splits (and `GroupKFold(n_splits=5)` on `v1` `train` only). **No `test` split was touched, and no CNN was retrained.**

---

## 1. Purpose & Explicit Scientific Caveat

This audit tests whether **non-medical image metadata and low-level proxy features** (image dimensions, aspect ratio, file size, compression density `bytes_per_pixel`, grayscale brightness, grayscale contrast, edge energy, and optional `source_id`) are sufficient to predict `Normal` vs `Abnormal` or 5-class ocular labels (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`).

> **Explicit Scientific Caveat:**  
> These experiments establish whether non-medical shortcuts **exist in the data** and are **exploitable by simple tabular classifiers** (`LogisticRegression` and `DecisionTreeClassifier(max_depth=4)`). They are **NOT** proof of what the existing Phase 4 MobileNetV3-Large CNN learned internally (e.g., via Grad-CAM, saliency, or representation probing).

---

## 2. Non-Medical Features Audited

- **Geometry:** `width`, `height`, `aspect_ratio` (`width / height`), `min_side`, `max_side`
- **File / Compression Proxies:** `size_bytes`, `bytes_per_pixel` (`size_bytes / (width * height)`)
- **Luminance & Sharpness Proxies:** `brightness` (mean 128×128 grayscale luminance), `contrast` (std grayscale luminance), `edge_energy` (mean squared finite-difference gradients on 128×128 grayscale, matching `aurora.public_data.pipeline`)
- **Optional Source Metadata (`v1` only):** `source_id` (`primary` vs `mobile`)

---

## 3. Regimes Evaluated (Strictly `train` → `val`, Never `test`)

1. **Original baseline dataset (`data/train` vs `data/val`):** `1,321` train / `283` val, features computed directly from images on disk.
2. **Expanded public dataset (`v1`, `research_retained`):** `2,067` train / `442` val from `reports/public_data/v1/manifest.csv`, evaluated both without `source_id` (`2a`) and with `source_id` (`2b`).
3. **Higher-resolution-only candidate subset (`v1`, `min_side >= 224`):** `989` train / `220` val (`3a` without `source_id`, `3b` with `source_id`).
   - *Structural note:* In `v1`, `224px_or_more` contains only `1` `Eyelid` image in `train` and `0` `Eyelid` images in `val`.
4. **Resolution-balanced candidate subset (`v1`):** Within each `resolution_band` (`under_100px`, `100_to_223px`, `224px_or_more`), `Normal` and `Abnormal` are downsampled to equal counts per band (`seed=42`), yielding `674` train (`337` Normal / `337` Abnormal) and `174` val (`87` Normal / `87` Abnormal) (`4a` without `source_id`, `4b` with `source_id`).
   - *Structural note:* In `v1`, the `100_to_223px` band has `0` `Normal` images (`531` Abnormal in `train`, `106` Abnormal in `val`), so `0` images from `100_to_223px` are retained when balancing `Normal` vs `Abnormal` per band.

---

## 4. Exact Verified Results

### 4.1 Binary Classification (`Normal` vs `Abnormal`) on `val`

| Regime | `n_train` / `n_val` | Majority Acc | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | DT (depth=4) Acc | DT Macro-F1 | DT ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Original baseline (disk)** | 1,321 / 283 | 0.6572 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **2a. `v1` expanded (no `source_id`)** | 2,067 / 442 | 0.6538 | 0.8235 | 0.7903 | 0.8973 | 0.8733 | 0.8525 | 0.9512 |
| **2b. `v1` expanded (with `source_id`)** | 2,067 / 442 | 0.6538 | 0.8235 | 0.7903 | 0.8974 | 0.8801 | 0.8572 | 0.9533 |
| **3a. `v1` high-res `>=224px` (no `source_id`)** | 989 / 220 | 0.7182 | 0.7136 | 0.4586 | 0.7793 | **0.7409** | 0.6114 | **0.7827** |
| **3b. `v1` high-res `>=224px` (with `source_id`)** | 989 / 220 | 0.7182 | 0.7045 | 0.4542 | 0.7723 | **0.7409** | 0.6114 | **0.7827** |
| **4a. `v1` res-balanced (no `source_id`)** | 674 / 174 | 0.5000 | 0.7816 | 0.7797 | 0.8062 | 0.7931 | 0.7897 | 0.8702 |
| **4b. `v1` res-balanced (with `source_id`)** | 674 / 174 | 0.5000 | 0.7701 | 0.7682 | 0.8058 | 0.7931 | 0.7897 | 0.8702 |

### 4.2 5-Class Classification (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`) on `val`

| Regime | `n_train` / `n_val` | Majority Acc | LogReg Acc | LogReg Macro-F1 | DT (depth=4) Acc | DT Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Original baseline (disk)** | 1,321 / 283 | 0.3428 | **0.7986** | **0.6968** | 0.7668 | 0.6696 |
| **2a. `v1` expanded (no `source_id`)** | 2,067 / 442 | 0.3462 | 0.6109 | 0.5846 | 0.6629 | 0.5929 |
| **2b. `v1` expanded (with `source_id`)** | 2,067 / 442 | 0.3462 | 0.6109 | 0.5850 | 0.6629 | 0.5929 |
| **3a. `v1` high-res `>=224px` (no `source_id`)** | 989 / 220 | 0.2818 | 0.5545 | 0.5629 | 0.5545 | 0.5769 |
| **3b. `v1` high-res `>=224px` (with `source_id`)** | 989 / 220 | 0.2818 | 0.5545 | 0.5597 | 0.5545 | 0.5772 |
| **4a. `v1` res-balanced (no `source_id`)** | 674 / 174 | 0.5000 | 0.6724 | 0.5093 | 0.7241 | 0.6047 |
| **4b. `v1` res-balanced (with `source_id`)** | 674 / 174 | 0.5000 | 0.6724 | 0.5122 | 0.7241 | 0.6047 |

### 4.3 Grouped Cross-Validation Check (`GroupKFold(n_splits=5)` on `v1` `train` only, `n=2,067`)

| Setting | Task | LogReg Acc (mean ± std) | LogReg Macro-F1 (mean ± std) | DT Acc (mean ± std) | DT Macro-F1 (mean ± std) | DT ROC-AUC (mean ± std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **No `source_id`** | 5-class | 0.6488 ± 0.0093 | 0.6198 ± 0.0180 | 0.6536 ± 0.0207 | 0.5916 ± 0.0218 | — |
| **With `source_id`** | 5-class | 0.6493 ± 0.0114 | 0.6190 ± 0.0158 | 0.6541 ± 0.0211 | 0.5923 ± 0.0225 | — |
| **No `source_id`** | Binary | 0.8495 ± 0.0198 | 0.8256 ± 0.0220 | 0.8945 ± 0.0140 | 0.8793 ± 0.0175 | 0.9550 ± 0.0079 |
| **With `source_id`** | Binary | 0.8490 ± 0.0208 | 0.8252 ± 0.0231 | 0.8945 ± 0.0132 | 0.8793 ± 0.0166 | 0.9542 ± 0.0051 |

---

## 5. Key Findings & Implications

1. **Original baseline (`data/train` vs `data/val`) is 100% linearly separable on metadata alone for `Normal` vs `Abnormal`:**  
   Both `LogisticRegression` and `DecisionTreeClassifier(max_depth=4)` achieve **1.0000 accuracy / 1.0000 ROC-AUC** on `Normal` vs `Abnormal` (`max_side` alone accounts for `0.9612` Decision Tree importance), and `0.7986` (`LogReg`) / `0.7668` (`DT`) on 5-class classification (vs `0.3428` majority).
2. **Expanding to `v1` reduces—but does not eliminate—shortcut predictability:**  
   Binary Decision Tree accuracy drops from `1.0000` to `0.8733` (no `source_id`) / `0.8801` (with `source_id`), with ROC-AUC `0.9512` / `0.9533`. `GroupKFold(n_splits=5)` on `v1` `train` confirms this is not a split artifact (`0.8945 ± 0.0140` DT accuracy, `0.9550 ± 0.0079` ROC-AUC).
3. **Restricting to `>=224px` (`3a`/`3b`) sharply reduces binary shortcut accuracy, but drops `Eyelid`:**  
   Binary DT accuracy drops to `0.7409` (only `+2.27` percentage points above the `0.7182` majority baseline, ROC-AUC `0.7827`), and `LogReg` drops to `0.7136` / `0.7045` (below majority accuracy). However, `Eyelid` has `0` validation samples and `1` training sample in `224px_or_more`.
4. **Resolution-band balancing (`4a`/`4b`) removes band-level `Normal`/`Abnormal` imbalance, yet residual shortcuts persist:**  
   Even with exact 1:1 `Normal`:`Abnormal` matching per resolution band (majority `0.5000`), binary DT achieves `0.7931` accuracy (`0.8702` ROC-AUC), driven by `aspect_ratio` (`0.5344`), `height`/`min_side` (`0.2057`/`0.2153`), and `size_bytes` (`0.1788`/`0.1691`).
5. **Recommendation for Phase 5+ modeling:**  
   Do not treat `v1` alone as shortcut-free. Subsequent dataset curation and training should combine resolution/aspect-ratio standardization, compression-robust augmentation, and genuine clinical/external validation rather than relying on web-scraped class splits.
