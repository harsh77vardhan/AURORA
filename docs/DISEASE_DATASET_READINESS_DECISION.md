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

## 2. December 21 Go/No-Go Decision Framework

1. **GO (Research-Only GPU Ablation on Colab/Kaggle):**
   - Permitted **only** with `04_resolution_balanced_v1.csv` / `05_binary_normal_vs_abnormal_v1.csv` (`label_column="binary_label"`) or `06_class_restricted_highres_v1.csv` (`label_column="label"`), combined with training-time downscale-blur/jitter mitigation and isolated checkpoints (`models/checkpoints/gpu_v1/`).
2. **NO-GO (Clinical Screening / 5-Class `Eyelid` Claims):**
   - `01_original_baseline_reference.csv` is permanently prohibited.
   - 5-class high-resolution training including `Eyelid` is **NO-GO** until `>= 224 px` `Eyelid` examples are acquired (e.g., via manual owner download of Mendeley blepharitis or a future dataset PR).
   - Disease model outputs in V1.0 remain **explicitly experimental/research-only** (`clinically_validated: false`, gated behind `AURORA_RESEARCH_MODE=true` and quality `ACCEPT`).
