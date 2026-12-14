# Eye Localization v1 Dataset Readiness Report

**Branch:** `data/round-4-eye-localization`  
**Status:** Technically validated locally (`0` schema errors, `0` cross-split leaks); **not** clinically reviewed.  
**Manifest Path (gitignored):** `data/localization_prepared/v1/annotations.jsonl` (`sha256: df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8`)  
**Images Directory (gitignored):** `data/localization_prepared/v1/images/`

---

## 1. Corpus Summary (Verified)

| Metric | Count |
| --- | ---: |
| Total collected candidates | 11,148 |
| Exact `sha256` / `pixel_sha256` duplicates dropped | 1 |
| **Final retained records** | **11,147** |
| Schema & disk validation errors | **0** |
| Cross-split `patient_group` leaks | **0** |
| Cross-split `duplicate_group` leaks | **0** |
| Cross-split `sha256` leaks | **0** |
| Cross-split perceptual `dHash <= 3` leaks | **0** |

### Split Distribution

| Split | Records |
| --- | ---: |
| `train` | 9,177 |
| `validation` | 989 |
| `internal_test` | 981 |

### Source, Licensing & Role Breakdown

| `source_id` | License | Retained | Role |
| --- | --- | ---: | --- |
| `mrl_eyes_v1` | `CC0-1.0` | 4,000 | Open (`2,000`) & closed (`2,000`) eye presence, subject-grouped (`s0001..s0016`) |
| `drowsiness_yolo_v4` | `MIT` (Roboflow `CC-BY-4.0`) | 2,526 | Single-eye `eye_bbox_xyxy` (`1,485` retained after exact dedup) + `full_face` 2-eye controls (`1,041`) |
| `aurora_v1_mobile` | `MIT` | 2,064 | External eye presence-only (`eye_bbox_xyxy: null`), preserving `v1` splits |
| `household_objects_v4` | `MIT` | 1,683 | Sharp `non_eye_photo` negatives (`50` `glasses` images excluded) |
| `aurora_v1_primary` | `CC-BY-4.0` | 874 | External eye presence-only (`eye_bbox_xyxy: null`), preserving `v1` splits |

### Modality, Bounding Box & Closure Coverage

- **`eye_present`:** `yes`: `9,464` | `no`: `1,683`
- **`eye_bbox_xyxy`:** present (`[x0, y0, x1, y1]`): `1,485` | `null`: `9,662`
- **`capture_modality`:** `other_external_eye`: `8,423` | `full_face`: `1,041` | `non_eye_photo`: `1,683`
- **`eye_closed`:** `yes`: `3,852` | `no`: `2,638` | `unknown`: `4,657`

---

## 2. Exclusions, Rights & Known Limitations

1. **UIC Periorbital Dataset (`zenodo.13916845`):** Quarantined/excluded due to upstream CFD and CelebAMask-HQ non-commercial and non-redistribution restrictions (see [docs/UIC_PERIORBITAL_RIGHTS_ASSESSMENT.md](UIC_PERIORBITAL_RIGHTS_ASSESSMENT.md)).
2. **Mendeley Blepharitis (`10.17632/bp37vw4z8d.1`):** Blocked by HTTP 403 Forbidden from automated download (see [docs/NORMAL_EYELID_GAP_ANALYSIS.md](NORMAL_EYELID_GAP_ANALYSIS.md)).
3. **13 `aurora_public_v1` images excluded:** Exceeded Codex loader's `10,000,000`-byte file size ceiling (`13.6 MB`–`38.4 MB` uncompressed PNGs).
4. **Domain & resolution caveats:**
   - `mrl_eyes_v1` images are `~80x80 px` grayscale/IR eye crops (`quality_grade: "low"`, `eligibility: "uncertain"`).
   - `drowsiness_yolo_v4` boxes come from driver-monitoring webcam frames (`640x640`) rather than smartphone close-ups.
   - Real uncropped smartphone close-up eye-box annotations and hard ocular-mimic negatives (brows alone, glossy circles) remain a Phase 6/7 collection priority.

---

## 3. Technical Review Packages

Metadata review samples (50 rows per stratum, zero raw images committed) are generated under `reports/localization_v1/review_packages/`:

- `bbox_spotcheck_sample.csv`
- `full_face_controls_sample.csv`
- `closed_eyes_sample.csv`
- `non_eye_negatives_sample.csv`
