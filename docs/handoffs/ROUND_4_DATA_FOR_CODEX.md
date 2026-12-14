# Round 4 Data Engineering Handoff for Codex

**Prepared by:** Antigravity (temporarily covering Muse's Round 4 dataset engineering scope)  
**Branch:** `data/round-4-eye-localization`  
**Target Consumer:** Codex (`origin/feature/image-quality-assessment` — `src/aurora/quality/detector/data.py`)  
**Status:** Ready for experimental MobileNetV3-Small eye localization & presence training; **not** clinically validated.

---

## 1. Exact Local Artifact Paths & Checksums

Raw archives and prepared images are gitignored (`data/localization_*`). On this workstation they are materialized at:

| Artifact | Path | Checksum / Notes |
| --- | --- | --- |
| **JSONL Manifest** | `data/localization_prepared/v1/annotations.jsonl` | `sha256: df6e4e51bc3ad19a4dba946e9bd66f933659223c7520e1bec1743ffea161b6a8` (`11,147` lines) |
| **Flat Images Dir** | `data/localization_prepared/v1/images/` | `11,147` flat `.jpg`/`.png` files (`image_id` = filename) |
| **Source Registry** | `configs/localization_data.json` | Pinned archive URLs, licenses, and archive SHA-256s |
| **Validation Summary** | `reports/localization_v1/summary.json` | `valid: true`, `error_count: 0`, `0` cross-split leaks |
| **Review Packages** | `reports/localization_v1/review_packages/*.csv` | 50-row CSV samples per stratum |

### Pinned Source Archives (`data/localization_archives/`)

| File | Kaggle Dataset | License | Archive SHA-256 |
| --- | --- | --- | --- |
| `drowsiness_yolo.zip` | `amineipad/drowsiness-driver-detection-yolo26` | `MIT` (Roboflow `CC-BY-4.0`) | `720674cc9e7e2fc491f0f382f00547eb9352db5370d89a3bae07ebb8745769db` |
| `mrl_eyes.zip` | `prasadvpatil/mrl-dataset` | `CC0-1.0` | `c9254773fc649efd7af6cbd7c2899acb7d37515719b370efab448115bbffd70e` |
| `household_objects.zip` | `aungmyopaing/everyday-household-objects-dataset` | `MIT` | `a2c1c6a017e7259150426334736dcc7da0ac540ce7bfe6aa20c7e90918c734f1` |

---

## 2. Schema Compatibility & Loader Usage

Every line in `data/localization_prepared/v1/annotations.jsonl` strictly conforms to Codex's v1 schema (`docs/IMAGE_QUALITY_ANNOTATION.schema.json` and `src/aurora/quality/detector/data.py`):

- `schema_version: 1`, flat unique `image_id`, `sha256` verified over encoded bytes on disk, EXIF-oriented `width`/`height` verified (`<= 16,000,000` pixels, `<= 10,000,000` bytes).
- **Single-eye bounding boxes (`1,485` rows):** `eye_present: "yes"`, `eye_bbox_xyxy: [x0, y0, x1, y1]` (`0 <= x0 < x1 <= width`, `0 <= y0 < y1 <= height`), `capture_modality: "other_external_eye"`.
- **Full-face controls (`1,041` rows):** `eye_present: "yes"`, `eye_bbox_xyxy: null`, `capture_modality: "full_face"` (two-eye driver frames, matching Codex's full-face control negative-localization contract).
- **Presence-only eye positives (`6,938` rows):** `mrl_eyes_v1` (`4,000`, `Closed_Eyes`/`Open_Eyes`, subject-grouped) + `aurora_public_v1` (`2,938`, preserving `v1` `train`/`validation`/`internal_test` splits).
- **Non-eye negatives (`1,683` rows):** `household_objects_v4` with class `8` (`glasses`) excluded; `eye_present: "no"`, `eye_bbox_xyxy: null`, `capture_modality: "non_eye_photo"`.

---

## 3. Reproduction & Validation Commands

```bash
# 1. Build flat images + annotations.jsonl from pinned archives & v1 corpus
.venv/bin/python scripts/build_eye_localization_dataset.py

# 2. Validate every record, disk SHA-256, EXIF dimensions, and cross-split isolation
.venv/bin/python scripts/validate_eye_localization_dataset.py

# 3. Run unit tests (fresh-clone safe, synthetic fixtures)
.venv/bin/pytest -m unit tests/test_eye_localization_dataset.py -v
```

---

## 4. Notes for Codex Training

1. Expect `1,485` box-supervised rows, `1,041` full-face controls, `6,938` presence-only eye rows, and `1,683` non-eye negatives across `train` (`9,177`), `validation` (`989`), and `internal_test` (`981`).
2. `mrl_eyes_v1` (`~80x80 px` grayscale crops) and `aurora_public_v1` (`<100 px` `Normal` thumbnails) carry resolution/modality differences relative to `640x640` `drowsiness_yolo_v4` frames; report validation metrics stratified by `source_id`, `capture_modality`, and `eye_closed` rather than a single aggregate score.
3. UIC Periorbital (`zenodo.13916845`) remains **excluded** pending upstream CFD / CelebAMask-HQ rights clearance (`docs/UIC_PERIORBITAL_RIGHTS_ASSESSMENT.md`).
