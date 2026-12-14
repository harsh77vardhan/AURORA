# Eye Localization v1: Rights, Provenance & Shortcut Audit (Round 5)

**Frozen Pilot Registry:** `configs/localization_pilot_v1_frozen.json`  
**Shortcut Audit Report:** `reports/localization_v1/shortcut_audit.json` (`scripts/run_localization_shortcut_audit.py`)  
**Prepared Manifest (gitignored):** `/home/harsh/Documents/AURORA/data/localization_prepared/v1/annotations.jsonl` (`sha256: df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8`, `11,147` records)  
**Images Directory (gitignored):** `/home/harsh/Documents/AURORA/data/localization_prepared/v1/images`

---

## 1. Original-Source Image Permissions & Quarantine Audit (Stage 3)

| `source_id` | Records | Stated License | Upstream Provenance & Rights Assessment | Status |
| --- | ---: | --- | --- | --- |
| `household_objects_v4` | 1,683 | `MIT` | Original object photographs released under MIT on Kaggle; `glasses` class (`50` images) excluded. | Cleared for research & weights |
| `drowsiness_yolo_v4` | 2,526 | `MIT` / Roboflow `CC-BY-4.0` | User-contributed driver webcam frames; upstream subject consent unverified. | Local research only; do not redistribute raw frames |
| `mrl_eyes_v1` | 4,000 | `CC0-1.0` (Kaggle repackage) | Original MRL Eyes 2018 (VSB-TUO) is academic research; Kaggle CC0 tag cannot override upstream academic origin. | Treat as non-commercial research-only; presence-only (`eye_bbox_xyxy: null`) |
| `aurora_v1_primary` + `aurora_v1_mobile` | 2,938 | `CC-BY-4.0` / `MIT` | Web-curated medical photographs without documented patient consent. | Local research only; presence-only (`eye_bbox_xyxy: null`) |
| `uic_periorbital_v1` | 0 | `CC-BY-4.0` (upstream NC/NR) | Upstream Chicago Face Database & CelebAMask-HQ carry non-commercial & non-redistribution clauses. | **Quarantined / Excluded** |

**Supervision Boundary:** Only `1,485` `drowsiness_yolo_v4` records carry verified single-eye `[x0, y0, x1, y1]` bounding boxes; `1,041` `drowsiness_yolo_v4` 2-eye frames are `full_face` controls (`eye_bbox_xyxy: null`), and all `6,938` `mrl_eyes_v1` + `aurora_v1_*` rows are strictly presence-only (`eye_bbox_xyxy: null`). Do **not** alter the frozen `v1` manifest once Codex starts an experiment; publish `v2` for any future additions.

---

## 2. Dataset Shortcut Investigation (Stage 4, CPU-Only)

Running `scripts/run_localization_shortcut_audit.py` on `train` (`1,200` sampled) and `validation` (`989` sampled) without any eye-recognition features yielded:

| Shortcut Baseline | Val Accuracy | Val ROC-AUC |
| --- | ---: | ---: |
| `source_id` majority alone | **`1.0000`** | — |
| Non-eye metadata `LogisticRegression` (`w, h, aspect, size_bytes, brightness, contrast, edge_energy, chroma_spread`) | **`0.7958`** | **`0.8539`** |
| Non-eye metadata `DecisionTree(max_depth=3)` | **`0.7856`** | **`0.7335`** |

- **Resolution & Modality Skew:** `eye_present="yes"` spans `41..2513 px` (`median=147 px`, heavily weighted by `~80x80` grayscale `mrl_eyes_v1` crops), whereas `eye_present="no"` (`household_objects_v4`) spans `320..1080 px` (`median=640 px`).
- **Identified Deficiencies:**
  1. **Hard negative deficiency:** Sharp non-eye face fragments, eyebrows alone, glossy circular reflections, and blurred/dark non-eye smartphone photos are absent.
  2. **Smartphone close-up box deficiency:** All `1,485` box-supervised positives come from `640x640` driver webcam frames rather than uncropped smartphone close-ups.
  3. **Subject-grouping limits:** `mrl_eyes_v1` has explicit subject IDs (`s0001..s0016`), whereas `drowsiness_yolo_v4` only has frame-stem grouping and `aurora_v1` has perceptual-cluster grouping without clinical patient IDs.
