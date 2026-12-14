# AURORA Dataset Confounding Mitigation Report

**Status:** Phase 4.4 Training Readiness (`feature/phase-4.4-training-readiness`)  
**Script:** [`scripts/evaluate_confounding_mitigation.py`](file:///home/harsh/Documents/AURORA/scripts/evaluate_confounding_mitigation.py)  
**Metrics Artifact:** [`reports/bias_audit/confounding_mitigation_metrics.json`](file:///home/harsh/Documents/AURORA/reports/bias_audit/confounding_mitigation_metrics.json)  
**Predecessor Audit:** [`docs/DATASET_BIAS_REPORT.md`](file:///home/harsh/Documents/AURORA/docs/DATASET_BIAS_REPORT.md)  
**Reproducibility:** CPU-only (`52.89s` total runtime), `seed=42`, evaluated strictly on `train` → `val` for both `v1` (`2,067` train / `442` val from `data/public_prepared/v1/` + `reports/public_data/v1/manifest.csv`) and `original` (`1,321` train / `283` val from `data/{train,val}/`). **No `test` split was touched, and no CNN was retrained.**

---

## 1. Executive Summary

Building on the Phase 4.3 shortcut-bias audit ([`docs/DATASET_BIAS_REPORT.md`](file:///home/harsh/Documents/AURORA/docs/DATASET_BIAS_REPORT.md)), this study quantifies how lightweight, deterministic preprocessing mitigations reduce non-medical shortcut predictability (`LogisticRegression` and `DecisionTreeClassifier(max_depth=4)`) for both **Binary (`Normal` vs `Abnormal`)** and **5-Class (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`)** tasks.

Key takeaways:
1. **Standardizing geometry (`224×224` center-square crop) eliminates all dimension/aspect-ratio shortcuts** and cuts `v1` Binary Decision Tree ROC-AUC from **`0.9512` → `0.7129`** (`0.8733` → `0.7308` accuracy) and 5-class accuracy from **`0.6629` → `0.4140`** (`0.3462` majority).
2. **Residual `edge_energy` and `contrast` shortcuts persist** (`0.6959` DT importance on `v1`) because upscaled `Normal` thumbnails (`41–89 px`) are smoother than native higher-resolution `Abnormal` images.
3. **Training-time downscale-blur (`48–160 px` → `224 px`) + brightness/contrast jitter (`0.75–1.25×`)** is the best-performing mitigation without clinical detail loss at inference time: it pushes `v1` Binary LogReg accuracy down to **`0.6652`** (only `+1.14 pp` above the `0.6538` majority baseline, Macro-F1 `0.4705`) while keeping `val` images at full `224×224` resolution.
4. **Uniform downscaling (`64×64 → 224×224`) removes binary shortcuts (`0.5945` DT ROC-AUC) at an unacceptable clinical cost**, retaining only **`22.28%`** of `224×224` edge energy (`33.03 dB` PSNR).
5. **JPEG `Q=85` re-encoding does NOT remove file-size shortcuts:** at fixed `224×224` and `Q=85`, `size_bytes`/`bytes_per_pixel` directly encodes spatial frequency complexity (`0.7919` Binary DT accuracy on `v1`, `0.8905` on `original`).
6. **Cross-source (`primary` ↔ `mobile`) validation** collapses `primary → mobile` 5-class shortcut accuracy below majority (`0.3183` LR / `0.2476` DT vs `0.3408` majority on `224×224` cropped images), confirming that source-separated evaluation is essential for Phase 5.

---

## 2. Mitigation Benchmark Results (`train` → `val`)

### 2.1 `v1` Expanded Public Dataset (`n_train=2,067`, `n_val=442`; Majority: Binary `0.6538`, 5-Class `0.3462`)

| Regime | Features Used | Bin Maj | Bin LR Acc (AUC) | Bin DT Acc (AUC) | 5-Cls Maj | 5-Cls LR Acc (F1) | 5-Cls DT Acc (F1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a` Baseline (Raw)** | 10 raw metadata/intensity | 0.6538 | 0.8235 (0.8973) | 0.8733 (0.9512) | 0.3462 | 0.6109 (0.5846) | 0.6629 (0.5929) |
| **`b` Center-Square `224×224`** | `brightness`, `contrast`, `edge_energy` | 0.6538 | 0.6946 (0.7047) | 0.7308 (0.7129) | 0.3462 | 0.4118 (0.3074) | 0.4140 (0.3556) |
| **`c` Circular Border Mask (`r=0.45`)** | `brightness`, `contrast`, `edge_energy` | 0.6538 | **0.6448** (0.6205) | 0.7149 (0.7233) | 0.3462 | 0.3620 (0.2246) | 0.4118 (0.2600) |
| **`d1` Matched `64×64 → 224×224`** | `brightness`, `contrast`, `edge_energy` | 0.6538 | **0.6335** (0.6311) | **0.6357** (0.5945) | 0.3462 | 0.3801 (0.2626) | 0.3846 (0.2937) |
| **`d2` Matched `112×112 → 224×224`** | `brightness`, `contrast`, `edge_energy` | 0.6538 | 0.6538 (0.6659) | 0.6968 (0.7052) | 0.3462 | 0.3733 (0.2625) | 0.4095 (0.3130) |
| **`d3` High-Res `>=224px` (`989/220`)** | `brightness`, `contrast`, `edge_energy` | 0.7182 | **0.7091** (0.6310) | **0.7045** (0.6160) | 0.2818 | 0.4091 (0.4162) | 0.3773 (0.3454) |
| **`e1` JPEG `Q=85` File Size Only** | `size_bytes`, `bytes_per_pixel` | 0.6538 | 0.7941 (0.7601) | 0.7919 (0.7773) | 0.3462 | 0.3824 (0.2335) | 0.4118 (0.2786) |
| **`e2` JPEG `Q=85` Full** | `size_bytes`, `bpp`, + intensity | 0.6538 | 0.7851 (0.8003) | 0.7964 (0.8091) | 0.3462 | 0.4570 (0.3675) | 0.4480 (0.3704) |
| **`f` Train Blur+Jitter → Clean Val** | `brightness`, `contrast`, `edge_energy` | 0.6538 | 0.6652 (0.7088) | 0.7014 (0.7273) | 0.3462 | 0.4050 (0.3142) | 0.4118 (0.3444) |

### 2.2 Original Disk Dataset (`n_train=1,321`, `n_val=283`; Majority: Binary `0.6572`, 5-Class `0.3428`)

| Regime | Bin Maj | Bin LR Acc (AUC) | Bin DT Acc (AUC) | 5-Cls Maj | 5-Cls LR Acc (F1) | 5-Cls DT Acc (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a` Baseline (Raw)** | 0.6572 | **1.0000** (1.0000) | **1.0000** (1.0000) | 0.3428 | 0.8021 (0.7007) | 0.7668 (0.6696) |
| **`b` Center-Square `224×224`** | 0.6572 | 0.8233 (0.8690) | 0.7951 (0.8607) | 0.3428 | 0.5159 (0.3871) | 0.4982 (0.3770) |
| **`c` Circular Border Mask (`r=0.45`)** | 0.6572 | 0.7385 (0.7914) | 0.7385 (0.7640) | 0.3428 | 0.4664 (0.3383) | 0.4240 (0.2882) |
| **`d1` Matched `64×64 → 224×224`** | 0.6572 | **0.6254** (0.6646) | 0.6855 (0.6932) | 0.3428 | 0.4205 (0.2959) | 0.4276 (0.2913) |
| **`d2` Matched `112×112 → 224×224`** | 0.6572 | 0.7208 (0.7612) | 0.6961 (0.7226) | 0.3428 | 0.4806 (0.3564) | 0.4770 (0.3419) |
| **`d3` High-Res `>=224px` (`312/66`)** | — | *Skipped (0 Normal)* | *Skipped (0 Normal)* | 0.6212 | 0.6970 (0.5319) | 0.6970 (0.5267) |
| **`e1` JPEG `Q=85` File Size Only** | 0.6572 | 0.8975 (0.9601) | 0.8905 (0.9413) | 0.3428 | 0.5512 (0.3866) | 0.4982 (0.3315) |
| **`e2` JPEG `Q=85` Full** | 0.6572 | 0.9329 (0.9723) | 0.9046 (0.9290) | 0.3428 | 0.6254 (0.5294) | 0.6007 (0.5055) |
| **`f` Train Blur+Jitter → Clean Val** | 0.6572 | 0.7102 (0.8679) | 0.7208 (0.8463) | 0.3428 | 0.4947 (0.3743) | 0.5194 (0.3885) |

---

## 3. Clinical Information Preservation Trade-Offs

### 3.1 Resolution Matching (`64×64` / `112×112`) vs High-Res `>=224px` Restriction
On `v1` `val` (`n=442`, baseline `224×224` mean `edge_energy_224 = 91.406`):
- **`64×64 → 224×224` (`d1`):** Mean `edge_energy_224` drops to **`20.361`** (**`22.28%` edge retention**, **`77.72%` high-frequency detail loss**; mean PSNR **`33.03 dB`**). While this reduces binary shortcut accuracy to chance (`0.6357` DT vs `0.6538` majority), it destroys fine clinical cues (conjunctival injection, corneal haze, anterior chamber flare, lens opacity texture).
- **`112×112 → 224×224` (`d2`):** Mean `edge_energy_224` drops to **`31.435`** (**`34.39%` edge retention**, **`65.61%` detail loss**; mean PSNR **`37.18 dB`**).
- **High-Res `>=224px` (`d3`):** Eliminates binary shortcuts (`0.7045` DT / `0.7091` LR vs `0.7182` majority on `v1`), **but** `Eyelid` has only **`1` train and `0` val** images in `v1 >=224px` (and `original` has **`0` `Normal`** images `>=224px`). Thus `>=224px` filtering cannot be used for 5-class training until higher-resolution `Eyelid` data is collected.

### 3.2 Circular Border Masking (`c`)
Masking outside `r = 0.45 × 224` (inside-circle mean-fill) removes corner/background framing artifacts and lowers `v1` Binary LR to `0.6448` (below `0.6538` majority) and `original` Binary DT from `0.7951` → `0.7385`. However, `Eyelid` lesions often sit peripherally or in wide-aspect crops, making fixed circular masking risky for `Eyelid` recall.

### 3.3 JPEG `Q=85` Normalization (`e1`, `e2`)
Fixed-quality (`Q=85`) JPEG re-encoding of `224×224` images standardizes codec headers, **but** `size_bytes` at fixed `Q=85` is a direct proxy for image entropy/sharpness (`0.7919` Binary DT on `v1`; `0.8905` on `original`). Model pipelines must consume **decoded RGB tensors**, never raw or re-encoded file sizes, and should include random JPEG quality augmentation (`Q=50–95`) during training rather than relying on `Q=85` normalization alone.

---

## 4. Additional Structural Analyses (`v1`)

### 4.1 Class-Aware Sampling (`class_weight="balanced"`)
| Regime (`v1`, `class_weight="balanced"`) | Bin LR Acc (F1 / AUC) | Bin DT Acc (F1 / AUC) | 5-Cls LR Acc (F1) | 5-Cls DT Acc (F1) |
| :--- | :---: | :---: | :---: | :---: |
| **`a` Baseline Raw (Balanced)** | 0.8100 (0.7984 / 0.9047) | 0.8710 (0.8519 / 0.9523) | 0.6041 (0.5946) | 0.6222 (0.6231) |
| **`b` Center-Square `224` (Balanced)** | 0.6787 (0.6635 / 0.6992) | 0.7262 (0.6867 / 0.7131) | 0.3914 (0.3627) | 0.3778 (0.3583) |
| **`e2` JPEG `Q=85` Full (Balanced)** | 0.7670 (0.7519 / 0.8015) | 0.7828 (0.7510 / 0.8097) | 0.4502 (0.3973) | 0.4140 (0.3870) |

Class-aware weighting improves 5-class Macro-F1 on `b_center_square_224` (`0.3074 → 0.3627` LR) without increasing binary shortcut exploitation (`0.6946 → 0.6787` LR).

### 4.2 Source-Aware Validation (`primary` vs `mobile` on `v1`)
| Train → Val (`n_train/n_val`) | Regime | Bin Maj | Bin LR Acc (AUC) | Bin DT Acc (AUC) | 5-Cls Maj | 5-Cls LR Acc (F1) | 5-Cls DT Acc (F1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `primary → primary` (`612/131`) | `a` Raw | 0.6412 | 1.0000 (1.0000) | 1.0000 (1.0000) | 0.3588 | 0.8321 (0.7256) | 0.8244 (0.7742) |
| `primary → primary` (`612/131`) | `b` `224` | 0.6412 | 0.8473 (0.9301) | 0.8092 (0.7795) | 0.3588 | 0.5496 (0.4077) | 0.4809 (0.3439) |
| `primary → mobile` (`612/311`) | `a` Raw | 0.6592 | 0.7942 (0.5445) | 0.7974 (0.7051) | 0.3408 | 0.5241 (0.5409) | 0.4791 (0.4959) |
| `primary → mobile` (`612/311`) | `b` `224` | 0.6592 | 0.7042 (0.6179) | 0.6945 (0.6208) | 0.3408 | **0.3183** (0.2922) | **0.2476** (0.2212) |
| `mobile → mobile` (`1455/311`) | `a` Raw | 0.6592 | 0.7653 (0.8414) | 0.8199 (0.8982) | 0.3408 | 0.5595 (0.5494) | 0.5884 (0.6054) |
| `mobile → mobile` (`1455/311`) | `b` `224` | 0.6592 | 0.6334 (0.6155) | 0.6849 (0.6626) | 0.3408 | 0.3537 (0.2646) | 0.3537 (0.2468) |
| `mobile → primary` (`1455/131`) | `a` Raw | 0.6412 | 0.9542 (0.9853) | 1.0000 (1.0000) | 0.3588 | 0.7176 (0.5661) | 0.7634 (0.6913) |
| `mobile → primary` (`1455/131`) | `b` `224` | 0.6412 | 0.7099 (0.8678) | 0.8168 (0.8237) | 0.3588 | 0.4733 (0.2893) | 0.4733 (0.3057) |

Cross-source evaluation (`primary → mobile`) breaks intra-source shortcuts (`224×224` 5-class accuracy drops below majority), proving that cross-source validation is an effective real-world generalization check.

### 4.3 Standardized Eye-Region Extraction (Feasibility & Dependencies)
- **Environment Check:** Neither `cv2` (`opencv-python`) nor `mediapipe` is installed in `.venv` (`cv2_installed=False`, `mediapipe_installed=False`).
- **Aspect-Ratio Risk Under Naive Center-Square Crop (`v1` `train+val`, `n=2,509`):**
  - `Eyelid` (`n=366`): **`40.71%`** (`149/366`) have extreme aspect ratio (`>1.5` or `<0.67`, mean `1.338`).
  - `Conjunctivitis` (`n=287`): **`25.44%`** (`73/287`, mean `1.403`).
  - `Cataract` (`n=587`): **`16.52%`** (`97/587`, mean `1.241`).
  - `Uveitis` (`n=402`): **`10.45%`** (`42/402`, mean `1.141`).
  - `Normal` (`n=867`): **`1.73%`** (`15/867`, mean `1.021`).
- **Feasibility Assessment:** Generic face/eye detectors frequently fail on close-up single-eye crops, swollen eyelids, or severe conjunctivitis. Until an anterior-eye-specific ROI detector is validated, **aspect-preserving resize + neutral padding (or `RandomResizedCrop` during training)** is safer than aggressive center-cropping for `Eyelid`, with eye-ROI cropping deferred as an optional Phase 5+ experiment with deterministic fallback.

---

## 5. Recommended Phase 5 Preprocessing Defaults

1. **Canonical Input Geometry:** Standardize all inputs to `224×224` RGB tensors (never expose raw file size, dimensions, or `source_id` to the model). Use **aspect-preserving pad-to-square + `224×224` resize** (or `RandomResizedCrop` in training) rather than hard center-square cropping alone so `Eyelid` (`40.71%` wide-aspect) is not clipped.
2. **Training-Time Resolution & Photometric Regularization:** Enable **random downscale-upscale blur** (`48–160 px` → `224×224`, `p ≈ 0.5–0.7`), **brightness/contrast jitter** (`0.75–1.25×`), and **random JPEG compression** (`Q=50–95`) during training while keeping validation/inference images at full `224×224` detail.
3. **Avoid Destructive Global Downscaling:** Do **not** downscale all images to `64×64` or `112×112` (`65.61%–77.72%` edge-energy loss).
4. **Class-Balanced Sampling / Loss Weighting:** Use inverse-frequency class weights or balanced sampling on `v1` `train` to protect minority classes (`Conjunctivitis`, `Eyelid`).
5. **Source-Aware Evaluation Protocol:** Report Phase 5 validation metrics **both** pooled on `v1` `val` and cross-source (`primary → mobile` and `mobile → primary`), and reserve `>=224px` evaluation as a high-resolution sensitivity check (excluding `Eyelid` where `n_val=0`) until `>=224px` `Eyelid` data is acquired.
