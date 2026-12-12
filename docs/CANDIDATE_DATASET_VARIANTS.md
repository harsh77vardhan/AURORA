# AURORA Phase 4.4 — Candidate Dataset Variants (`v1`)

> **Status:** **Experimental candidate datasets — NOT approved medical training datasets.**
>
> All six variants documented here are derived from unverified public Kaggle datasets (`upstream_public_label` only, no clinical adjudication). They are **NOT** clinically validated, **NOT** approved for diagnostic or medical deployment, and exist solely for controlled ablation, confounding analysis, and training-readiness research.

---

## 1. Overview & Reproduction

Generated deterministically (`seed=42`) by [scripts/build_candidate_manifests.py](../scripts/build_candidate_manifests.py) from:
- Baseline cleaned manifest: `data/processed/metadata/clean_manifest.csv` (`1,887` rows)
- Public Data `v1` manifest: `reports/public_data/v1/manifest.csv` (`2,951` `research_retained` rows)

Artifacts:
- Summary JSON: [reports/candidate_datasets/v1/candidate_variants_summary.json](../reports/candidate_datasets/v1/candidate_variants_summary.json)
- Variant CSVs: `reports/candidate_datasets/v1/variants/*.csv`

Reproduce with:
```bash
.venv/bin/python scripts/build_candidate_manifests.py
```

---

## 2. Summary Comparison Table

| Variant | Total | Train / Val / Test | Target Classes | Unique `group_id` | Cross-Split Leaks | `min_side` (min / med / max px) |
| :--- | ---: | :---: | :--- | ---: | ---: | :---: |
| `01_original_baseline_reference` | 1,887 | 1,321 / 283 / 283 | 5-class | 1,875 | **6** | 41 / 140.0 / 2,513 |
| `02_expanded_v1_corpus` | 2,951 | 2,067 / 442 / 442 | 5-class | 2,951 | 0 | 41 / 206.0 / 3,826 |
| `03_high_resolution_v1` | 1,413 | 989 / 220 / 204 | 5-class (`Eyelid`: 1) | 1,413 | 0 | 224 / 640.0 / 3,826 |
| `04_resolution_balanced_v1` | 1,012 | 674 / 174 / 164 | Binary (`Normal` / `Abnormal`) | 1,012 | 0 | 41 / 640.0 / 3,826 |
| `05_binary_normal_vs_abnormal_v1` | 2,951 | 2,067 / 442 / 442 | Binary (`Normal` / `Abnormal`) | 2,951 | 0 | 41 / 206.0 / 3,826 |
| `06_class_restricted_highres_v1` | 1,412 | 988 / 220 / 204 | 4-class (excl. `Eyelid`) | 1,412 | 0 | 224 / 640.0 / 3,826 |

---

## 3. Variant Details & Confounding Risks

### `01_original_baseline_reference`
- **File:** `reports/candidate_datasets/v1/variants/01_original_baseline_reference.csv`
- **Total:** `1,887` (`1,321` train / `283` val / `283` test)
- **Sources:** `primary`: `1,887`
- **Label Provenance:** `upstream_public_label`: `1,887`
- **Per-Class Counts (Train / Val / Test):**
  - `Cataract`: `351` (`245` / `53` / `53`)
  - `Conjunctivitis`: `314` (`220` / `47` / `47`)
  - `Eyelid`: `386` (`270` / `58` / `58`)
  - `Normal`: `649` (`455` / `97` / `97`)
  - `Uveitis`: `187` (`131` / `28` / `28`)
- **Resolution Bands:** `below_100px`: `776`, `100_to_223px`: `664`, `224px_or_more`: `447`
- **Leakage & Confounding:**
  - **6 cross-split `group_id` leaks** when mapped to `v1` similarity groups (`1,875` unique `group_id`s across `1,887` images).
  - **100% of `Normal` images (`649/649`) are `<100 px` thumbnails**, creating a severe resolution shortcut.

### `02_expanded_v1_corpus`
- **File:** `reports/candidate_datasets/v1/variants/02_expanded_v1_corpus.csv`
- **Total:** `2,951` (`2,067` train / `442` val / `442` test)
- **Sources:** `mobile`: `2,077`, `primary`: `874`
- **Label Provenance:** `upstream_public_label`: `2,951`
- **Per-Class Counts (Train / Val / Test):**
  - `Cataract`: `690` (`484` / `103` / `103`)
  - `Conjunctivitis`: `337` (`237` / `50` / `50`)
  - `Eyelid`: `431` (`301` / `65` / `65`)
  - `Normal`: `1,020` (`714` / `153` / `153`)
  - `Uveitis`: `473` (`331` / `71` / `71`)
- **Resolution Bands:** `below_100px`: `782`, `100_to_223px`: `756`, `224px_or_more`: `1,413`
- **Leakage & Confounding:**
  - `0` cross-split `group_id` leaks (`2,951` unique `group_id`s).
  - `648/1,020` `Normal` images are `<100 px` and `0/1,020` are `100–223 px` (`372/1,020` are `>=224 px` from `mobile`).
  - `Eyelid` has only `1` image `>=224 px` (`87` `<100 px`, `343` `100–223 px`).

### `03_high_resolution_v1`
- **File:** `reports/candidate_datasets/v1/variants/03_high_resolution_v1.csv`
- **Filter:** `min(width, height) >= 224` from `02_expanded_v1_corpus`
- **Total:** `1,413` (`989` train / `220` val / `204` test)
- **Sources:** `mobile`: `1,204`, `primary`: `209`
- **Per-Class Counts (Train / Val / Test):**
  - `Cataract`: `391` (`275` / `62` / `54`)
  - `Conjunctivitis`: `284` (`199` / `44` / `41`)
  - `Eyelid`: `1` (`1` / `0` / `0`)
  - `Normal`: `372` (`252` / `62` / `58`)
  - `Uveitis`: `365` (`262` / `52` / `51`)
- **Leakage & Confounding:**
  - `0` cross-split `group_id` leaks.
  - `Eyelid` collapses to `1` train / `0` val / `0` test image, making 5-class evaluation invalid on this variant.
  - High-resolution `Normal` images come exclusively from `mobile`, leaving source/domain confounding.

### `04_resolution_balanced_v1`
- **File:** `reports/candidate_datasets/v1/variants/04_resolution_balanced_v1.csv`
- **Construction:** Subset of `02_expanded_v1_corpus` deterministically downsampled (`seed=42`) per `(split, resolution_band)` to equalize `Normal` and `Abnormal` counts without duplicating any samples.
- **Total:** `1,012` (`674` train / `174` val / `164` test)
- **Sources:** `mobile`: `821`, `primary`: `191`
- **Per-Class Counts (Train / Val / Test):**
  - `Normal`: `506` (`337` / `87` / `82`)
  - `Abnormal`: `506` (`337` / `87` / `82`)
- **Resolution Bands:** `below_100px`: `268` (`134` Normal / `134` Abnormal), `100_to_223px`: `0` (dropped because `Normal` has `0` images in this band), `224px_or_more`: `744` (`372` Normal / `372` Abnormal)
- **Leakage & Confounding:**
  - `0` cross-split `group_id` leaks.
  - `Abnormal` merges 4 heterogeneous ocular conditions (`Cataract`, `Conjunctivitis`, `Eyelid`, `Uveitis`).

### `05_binary_normal_vs_abnormal_v1`
- **File:** `reports/candidate_datasets/v1/variants/05_binary_normal_vs_abnormal_v1.csv`
- **Total:** `2,951` (`2,067` train / `442` val / `442` test)
- **Sources:** `mobile`: `2,077`, `primary`: `874`
- **Per-Class Counts (Train / Val / Test):**
  - `Normal`: `1,020` (`714` / `153` / `153`)
  - `Abnormal`: `1,931` (`1,353` / `289` / `289`)
- **Resolution Bands:** `below_100px`: `782` (`648` Normal / `134` Abnormal), `100_to_223px`: `756` (`0` Normal / `756` Abnormal), `224px_or_more`: `1,413` (`372` Normal / `1,041` Abnormal)
- **Leakage & Confounding:**
  - `0` cross-split `group_id` leaks.
  - Retains severe resolution confounding (`648` `<100 px` Normal vs `0` `100–223 px` Normal).

### `06_class_restricted_highres_v1`
- **File:** `reports/candidate_datasets/v1/variants/06_class_restricted_highres_v1.csv`
- **Filter:** Subset of `03_high_resolution_v1` excluding `Eyelid` (`1` train / `0` val / `0` test `>=224 px`).
- **Total:** `1,412` (`988` train / `220` val / `204` test)
- **Sources:** `mobile`: `1,203`, `primary`: `209`
- **Per-Class Counts (Train / Val / Test):**
  - `Cataract`: `391` (`275` / `62` / `54`)
  - `Conjunctivitis`: `284` (`199` / `44` / `41`)
  - `Normal`: `372` (`252` / `62` / `58`)
  - `Uveitis`: `365` (`262` / `52` / `51`)
- **Leakage & Confounding:**
  - `0` cross-split `group_id` leaks.
  - Excludes `Eyelid` completely; cannot be used to evaluate eyelid-condition screening.
  - Does not eliminate source-level domain differences across the 4 retained classes.
