# High-Resolution `Normal` & `Eyelid` Data Gap Analysis (Round 4)

**Scope:** Local `v1` public research corpus (`2,951` `research_retained` images in `data/public_prepared/v1/`, `reports/public_data/v1/summary.json`, `reports/candidate_datasets/v1/candidate_variants_summary.json`).  
**Status:** `[VERIFIED]` from materialized `v1` manifests and source registry (`configs/data_sources.json`).

---

## 1. Verified Class & Resolution Distribution (`2,951` Retained Images)

| Class | Total | `< 100 px` | `100–223 px` | `>= 224 px` | Source Split (`primary` / `mobile`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Normal` | `1,020` | `648` | `0` | **`372`** | `311` / `709` (`100%` of `>=224 px` from `mobile`) |
| `Cataract` | `690` | `22` | `277` | `391` | `155` / `535` |
| `Uveitis` | `473` | `25` | `83` | `365` | `92` / `381` |
| `Eyelid` | `431` | `87` | `343` | **`1`** | `167` / `264` (`1` train, `0` val, `0` test `>=224 px`) |
| `Conjunctivitis` | `337` | `0` | `53` | `284` | `149` / `188` |
| **Total** | **`2,951`** | **`782`** | **`756`** | **`1,413`** | **`874` / `2,077`** |

---

## 2. Specific Data Gaps Identified

1. **`Eyelid` High-Resolution Collapse (`1 / 431` `>= 224 px`):**
   - Across both `primary` (`167`) and `mobile` (`264`), only **1** `Eyelid` image (`train` split) has `min(width, height) >= 224 px`; `val` and `test` have **0**.
   - As a result, `03_high_resolution_v1` cannot evaluate `Eyelid` at `>= 224 px`, forcing `06_class_restricted_highres_v1` (`1,412` images) to exclude `Eyelid` entirely.
2. **`Normal` Bimodal Resolution Split (`648 < 100 px` vs `372 >= 224 px`, `0` in `100–223 px`):**
   - `100%` of `primary` `Normal` images (`311/311`) are `< 100 px` (`41–89 px`), and `337/709` of `mobile` `Normal` images are `< 100 px`.
   - Zero `Normal` images exist in `100–223 px`, creating a sharp bimodal gap that still enables `87.33%`–`88.01%` binary shortcut accuracy on `v1` (`docs/DATASET_BIAS_REPORT.md`).
3. **Blocked External `Normal` / `Blepharitis` Leads (`configs/data_sources.json`):**
   - `mendeley_blepharitis_v1` (`10.17632/bp37vw4z8d.1`, `CC BY 4.0`, `Normal` + `Blepharitis`): Still returns **`HTTP 403 Forbidden`** on automated terminal download (re-verified `2026-12-14`).
   - `soleimani_healthy_2026` (`1,240` healthy smartphone images): Unverified public archive; author inquiry required.
   - `zhejiang_eyelid_2026` (`Synapse:syn74332552`): Requires certified account + DUA; Canon/Sony clinical camera capture rather than smartphone capture.

---

## 3. Mitigation & Review Package Strategy (No Label Fabrication)

1. **Preserve Existing Splits:** Do **not** upscale `< 100 px` `Normal` or `100–223 px` `Eyelid` images and claim they are high-resolution samples.
2. **Use `06_class_restricted_highres_v1` for High-Res Disease Ablations:** Keep `Eyelid` excluded when testing `>= 224 px`-only disease classification until `mendeley_blepharitis_v1` or consented high-res `Eyelid` captures are legally acquired.
3. **Training-Time Confounding Mitigation:** Use `f_train_blur_jitter_to_clean_val` (downscale-upscale blur + brightness/contrast jitter on `train` only, `docs/CONFOUNDING_MITIGATION_REPORT.md`) when training on `02_expanded_v1_corpus`.
4. **Technical Quality & Eye-Visibility Review Packages:** Export grouped, stratified review queues (`reports/localization_v1/review_packages/`) sampling across `Normal` (`<100 px` vs `>=224 px`), `Eyelid` (`100–223 px`), and newly acquired localization/non-eye sources so human/clinician reviewers can audit eye visibility (`adequate` vs `inadequate`), framing, and modality without guessing medical diagnoses.
