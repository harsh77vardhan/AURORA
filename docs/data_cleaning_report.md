# AURORA Data Cleaning & Leakage-Free Splitting Report

**Pipeline Script:** `scripts/prepare_dataset.py`  
**Configuration:** `configs/dataset_config.yaml` (`seed = 42`, target split `70% / 15% / 15%`)  
**Raw Source (Untouched):** `data/raw/eye-diseases-classification/`  
**Metadata Outputs:** `data/processed/metadata/`

---

## 1. Summary Overview

| Stage | Image Count | Notes |
| :--- | ---: | :--- |
| Raw primary dataset scanned | 2,298 | 5 classes (`Normal`, `Cataract`, `Eyelid`, `Conjunctivitis`, `Uveitis`); `0` corrupted |
| Exact byte duplicates removed (`SHA-256`) | -1 | Redundant copy removed (`Cataract/534.JPG`) |
| Cross-class near-duplicates isolated (`dHash <= 3`) | -4 | Conflicting `Conjunctivitis` / `Uveitis` label cluster |
| Pre-augmented files isolated (`aug_*`) | -339 | Remaining `aug_*` files isolated from splits (1 already in cross-class conflicts = 340 total) |
| Intra-class near-duplicates isolated (`dHash <= 3`) | -67 | Redundant perceptual copies removed; highest-resolution canonical copy retained |
| **Clean canonical dataset retained** | **1,887** | **100% RGB, EXIF-normalized, deduplicated, `aug_`-free** |

---

## 2. Removed & Isolated Files

### 2.1 Exact Byte Duplicates Removed

Exact duplicates were identified via `SHA-256` digests. Non-`aug_` filenames were prioritized deterministically as canonical:

- **Removed:** `Cataract/534.JPG` (`172×146`, `10,628` bytes, `sha256: 9f4d39c802c30f39...`)
- **Retained Canonical Copy:** `Cataract/184.JPG`

Full record: `data/processed/metadata/removed_exact_duplicates.csv`.

### 2.2 Near-Duplicate Detection & Isolation (`dHash <= 3`, Flip-Invariant)

All remaining images were normalized for EXIF orientation and hashed with a 64-bit perceptual difference hash (`dHash`) alongside its horizontal mirror (`mirror_dhash`) to catch both direct re-saves and flipped copies. Connected components with `Hamming distance <= 3` were handled as follows:

1. **Cross-Class Conflicting Cluster (`4` files isolated to `data/processed/isolated/cross_class_conflicts/`):**
   - Visual inspection confirmed that the same red-eye photograph (and its horizontal mirror) appeared under two mutually conflicting diagnostic folders:
     - `Conjunctivitis/617.png` (`319×228`, `RGBA`)
     - `Conjunctivitis/aug_832.jpg` (`319×228`, mirrored)
     - `Uveitis/13.jpeg` (`259×194`, mirrored)
     - `Uveitis/203.jpeg` (`259×194`)
   - All 4 files were quarantined from `clean/`, `train/`, `val/`, and `test/` to eliminate label noise and cross-class leakage.

2. **Pre-Existing Augmented Images (`339` remaining `aug_*` files isolated to `data/processed/isolated/augmented_aug_prefix/`):**
   - `Cataract` (`187`), `Eyelid` (`84`), `Conjunctivitis` (`38` + `1` cross-class conflict), and `Uveitis` (`30`) contained upstream `aug_*` files.
   - Isolating all `aug_*` files separately ensures zero leakage into `val/` and `test/`, prevents `val`/`test` source subjects from appearing in `train/` via augmented clones, and preserves uninflated class proportions across splits.

3. **Intra-Class Near-Duplicates (`67` redundant files isolated to `data/processed/isolated/intra_class_near_duplicates/`):**
   - Within non-`aug_` intra-class clusters (`dHash <= 3` flip-invariant), the highest-pixel-count image (tie-broken lexicographically) was retained as the canonical sample, and `67` redundant near-duplicates were isolated.

Full isolation manifest: `data/processed/metadata/isolated_files_manifest.csv`.

---

## 3. Format & Orientation Normalization

- **RGBA to RGB Conversion:** **38** retained `PNG` images in `RGBA` mode (`4` in `Cataract`, `34` in `Conjunctivitis`; the 39th `RGBA` image was `Conjunctivitis/617.png`, isolated in cross-class conflicts) were composited over a solid white `(255, 255, 255)` background and converted to 3-channel `RGB` (`PNG`).
- **EXIF Orientation Normalization:** Checked across all 2,298 raw images (`exif_transposed_count = 0` — all source files already had orientation tag `1`, and `ImageOps.exif_transpose` is enforced for future inputs).
- **Zero Synthetic Generation / Zero Resizing:** No images were resized, cropped, or synthetically generated; original spatial dimensions were preserved.

---

## 4. Reproducible Split Statistics (`70% / 15% / 15%`)

Splits were generated deterministically (`random_seed = 42`) with per-class stratification over the **1,887** canonical deduplicated images:

| Class | Train (70%) | Val (15%) | Test (15%) | Total Clean | Share (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 455 | 97 | 97 | 649 | 34.39% |
| `Eyelid` | 270 | 58 | 58 | 386 | 20.46% |
| `Cataract` | 245 | 53 | 53 | 351 | 18.60% |
| `Conjunctivitis` | 220 | 47 | 47 | 314 | 16.64% |
| `Uveitis` | 131 | 28 | 28 | 187 | 9.91% |
| **Total** | **1,321 (70.01%)** | **283 (15.00%)** | **283 (15.00%)** | **1,887** | **100.00%** |

### Automated Leakage & Integrity Verification Results

Executed directly against `data/train/`, `data/val/`, and `data/test/` after materialization (`data/processed/metadata/split_summary.json`):

- Verified total split images on disk: **1,887** (`1,321 + 283 + 283`)
- `aug_` files present in `train/`, `val/`, or `test/`: **0**
- Non-`RGB` or non-normalized EXIF orientation files in splits: **0**
- Cross-split exact `SHA-256` overlaps (`train/val`, `train/test`, `val/test`): **0 / 0 / 0**
- Cross-split flip-invariant near-duplicate (`dHash <= 3`) overlaps (`train/val`, `train/test`, `val/test`): **0 / 0 / 0**

---

## 5. Remaining Limitations

1. **`Normal` Class Resolution Confounding (Documented, Not Artificially Altered):**
   - As identified during EDA, **100% of `Normal` images (`649 / 649`)** are low-resolution square thumbnails (`41×41` to `89×89 px`, mean `56.2×56.2 px`, mean `3.60 KB`), whereas pathological classes have substantially higher average resolution (`201.6–351.6 px` wide).
   - In accordance with project policy, no synthetic/fake `Normal` images were generated and no artificial resolution warping was applied at the cleaning stage. This remains a critical confounding risk for future model training and must be addressed cleanly during preprocessing/data sourcing (e.g., supplementing `Normal` with real high-resolution healthy anterior eye photos and/or controlled resolution-matching validation).
2. **Class Imbalance After Deduplication:**
   - Removing `aug_*` files and intra-class duplicates increases the `Normal` (`649`) vs. `Uveitis` (`187`) ratio from `2.91×` to **`3.47×`**. Training will require class-weighted loss or training-split-only augmentation.
3. **Web-Sourced Upstream Domain vs. Real Smartphone Capture:**
   - Upstream images were sourced from online collections and medically reviewed rather than uniformly captured via a single smartphone protocol. Real mobile camera validation remains required before any clinical or pilot deployment.
