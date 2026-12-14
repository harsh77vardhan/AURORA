# Disease Dataset Readiness Decision (Target Milestone: Dec 21, 2026)

**Status:** Research Decision Brief — **NO disease dataset is approved for clinical training.**  
**Prepared for:** AURORA V1.0 Research Prototype (Deadline: January 3, 2027)

---

## 1. Verified Empirical Findings

| Candidate Variant | Records | Cross-Split Leaks | Val Binary Shortcut (LR / DT) | Key Limitation |
| --- | ---: | ---: | --- | --- |
| `01_original_baseline_reference.csv` | 1,887 | **6 `group_id` leaks** | **100.00% / 100.00%** (`n=283`) | **PROHIBITED** (`leaky_reference_only`) |
| `02_expanded_v1_corpus.csv` | 2,951 | 0 | 87.33% / — (`n=442`) | 648/1,020 `Normal` images `<100 px`; `patient_independence_established: false` |
| `03_high_resolution_v1.csv` | 1,413 | 0 | 74.09% (`n=220`) | Only **1** `Eyelid` image `>= 224 px` in `train` |
| `04_resolution_balanced_v1.csv` | 1,012 | 0 | Balanced per band | Binary `Abnormal` vs `Normal` only |
| `05_binary_normal_vs_abnormal_v1.csv` | 2,951 | 0 | 87.33% (`n=442`) | Must use `label_column: "binary_label"` |
| `06_class_restricted_highres_v1.csv` | 1,412 | 0 | Excludes `Eyelid` | 4-class high-res research only |

- **Confounding Mitigation (`docs/CONFOUNDING_MITIGATION_REPORT.md`):** Training-time random downscale-blur + brightness/contrast jitter (`f_train_blur_jitter_to_clean_val`) reduces `v1` Binary LR validation accuracy to **`66.52%`** (`+1.14 pp` over `65.38%` majority) without destroying `val` image detail.
- **External `Eyelid` / `Normal` Blocker (`docs/NORMAL_EYELID_GAP_ANALYSIS.md`):** `mendeley_blepharitis_v1` (`10.17632/bp37vw4z8d.1`) remains `HTTP 403 Forbidden` for automated download.

---

## 2. December 21 Provisional Research Assessment (Updated Round 6)

> **Important Guardrail:** All options below are **provisional research candidates only — NOT training authorization**. Resolution balancing and zero detected duplicate leaks do **not** establish medical label reliability, patient independence, or clinical validation.

1. **Narrow Scientifically Defensible Research Task (If 5-Class Remains Blocked):**
   - **Task:** Binary `Abnormal` vs `Normal` representation-and-confounding ablation using `04_resolution_balanced_v1.csv` (`label_column="binary_label"`, `n=1,012`) with training-time downscale-blur + brightness/contrast jitter (`f_train_blur_jitter_to_clean_val`) and isolated `gpu_v1` checkpoints.
   - **Purpose:** Measure whether representation regularization reduces reliance on resolution/exposure proxies; **not** for clinical deployment or patient screening.
2. **NO-GO (Clinical Screening / 5-Class `Eyelid` Claims):**
   - `01_original_baseline_reference.csv` is permanently prohibited (`6` group leaks).
   - 5-class high-resolution training including `Eyelid` remains **NO-GO** until `>= 224 px` `Eyelid` examples are acquired and medically reviewed.
   - Disease model outputs in V1.0 remain **explicitly experimental/research-only** (`clinically_validated: false`, `screening_authorized: false`).
