# AURORA Cross-Agent Integration Plan (Phase 4.4)

**Prepared on:** `feature/phase-4.4-training-readiness` (branched from `main` at `a8879af`)  
**Scope:** Integration readiness across:
- **Mainline Phase 4.3 (`main` at `a8879af`, PR #4):** Engineering reliability fixes, shortcut-bias audit, and frontend safety spec.
- **Codex PR #3 (`origin/feature/image-quality-assessment` at `b3fb201`):** Phase 6.1 experimental image quality assessment and eye-eligibility gate.
- **Muse Phase 5.1 (external/local status reported at `89065fd`):** Initial blepharitis dataset curation (`128` Yoo blepharitis images).

> **Non-Diagnostic Guardrail:** AURORA is an anterior eye screening and referral-support research prototype—**not** a clinically validated or diagnostic medical device. All quality gates, eye detectors, and disease classifiers must fail closed and never fabricate clinical eligibility.

---

## 1. Current Cross-Agent Workstream Summary

### 1.1 Codex — PR #3 (`origin/feature/image-quality-assessment`, `b3fb201`)
PR #3 implements an offline, CPU-only experimental image eligibility gate in `src/aurora/quality/` (branched from `f7921e1`):
- **Core package (`src/aurora/quality/`):**
  - `config.py`: `QualityConfig` dataclass + `_QualityConfigLoader` (strict YAML validation rejecting duplicates, unknown keys, non-finite values, and out-of-range thresholds) loaded from `configs/quality_config.yaml`.
  - `image_validation.py`: `decode_image(path, config)` enforces bounded byte reads (`max_bytes: 10_000_000`), pixel limits (`max_pixels: 16_000_000`), still JPEG/PNG/WebP format checks, `image.verify()`, EXIF orientation normalization (`ImageOps.exif_transpose`), and alpha/transparency rejection (allowing fully opaque alpha channels).
  - `quality_metrics.py`: `measure(image, max_side, *, regional=False)` computes whole-image and candidate-region grayscale metrics (`brightness`, `contrast`, `sharpness` via discrete Laplacian variance, `dark_fraction <= 15`, `bright_fraction >= 240`) plus experimental 3×3 tile and gradient signals (`_regional_signals`).
  - `eye_detection.py`: Defines `EyeStatus`, `EyeBox`, `EyeDetection`, `EyeDetector` protocol, `unavailable_detector`, `valid_eye_box`, and an opt-in `OpenCVEyeDetector` (SHA-256-verified Haar cascade XML, single-threaded, returns `"unavailable"` or `"uncertain"` or `"eye_detected"` with `visibility_established=False`).
  - `eligibility.py`: `quality_problems(m, c)` and `FEEDBACK` mapping for `"low_resolution"`, `"too_dark"`, `"too_bright"`, `"low_contrast"`, `"possible_blur"`, `"eye_not_established"`, `"invalid_input"`, `"not_eye"`, `"visibility_uncertain"`.
  - `pipeline.py`: `assess_image(path, config=None, detector=None)` orchestrating decode → whole-image measurement → detector validation → region measurement → fail-closed `QualityResult` (`ACCEPT`, `RETAKE`, `REJECT`, or `UNCERTAIN`).
  - `schemas.py`: Frozen `QualityResult` dataclass.
- **CLI, Benchmarks, Tests & Docs:**
  - `scripts/check_image_quality.py`, `scripts/benchmark_image_quality.py`
  - `tests/test_image_quality.py`, `tests/test_image_quality_regressions.py`
  - `docs/IMAGE_QUALITY_DESIGN.md`, `docs/IMAGE_QUALITY_RESEARCH.md`, `docs/IMAGE_QUALITY_LEARNED_MODEL_PLAN.md`, `docs/IMAGE_QUALITY_PHASE_6_1_EVIDENCE.md`, `docs/IMAGE_QUALITY_ANNOTATION.schema.json`.
- **Key Reported Limitation (`docs/IMAGE_QUALITY_PHASE_6_1_EVIDENCE.md`):** Without a trusted detector establishing `visibility_established=True`, the default pipeline returns `UNCERTAIN` (`15/17` fixtures) or `REJECT` (`2/17` invalid/non-eye fixtures), and the opt-in OpenCV Haar detector has `0/17` `ACCEPT` outcomes (since `visibility_established` remains `False`).

### 1.2 Muse — Phase 5.1 Dataset Acquisition (`89065fd`, External)
- **Reported Status:** Muse curated `128` Yoo blepharitis images at commit `89065fd`.
- **Repository Visibility Note:** Commit `89065fd` is **not** present in this repository's git object store yet (`origin/main` is `a8879af`). Integration of Muse's dataset manifests and annotations must therefore treat `89065fd` as an external/upcoming PR and validate its outputs against the Phase 6.1 annotation schema (`docs/IMAGE_QUALITY_ANNOTATION.schema.json`) and overlap-auditing rules before merging into training splits.

---

## 2. Exact Diff & Merge-Conflict Analysis (PR #3 vs `main` `a8879af`)

### 2.1 Why Two-Dot Diff Looks Destructive
PR #3 (`b3fb201`) was branched from `f7921e1` (before PR #4 merged into `main` at `a8879af`). Running a two-dot comparison (`git diff --name-status main..origin/feature/image-quality-assessment`) compares the tip of `main` (`a8879af`) directly against the tip of PR #3 (`b3fb201`), which makes PR #4's additions look deleted (`D`) and PR #4's edits look reverted/modified (`M`):

- **Phase 4.3 files shown as `D` (deleted) in `main..origin/feature/image-quality-assessment`:**
  - `docs/DATASET_BIAS_REPORT.md`
  - `docs/FRONTEND_SAFETY_SPEC.md`
  - `reports/bias_audit/shortcut_bias_metrics.json`
  - `scripts/run_shortcut_bias_audit.py`
  - `tests/test_shortcut_bias.py`
- **Phase 4.3 modified files shown as `M` in `main..origin/feature/image-quality-assessment`:**
  - `AGENTS.md`
  - `docs/CURRENT_STATUS.md`, `docs/DECISION_LOG.md`, `docs/ENGINEERING_HANDOVER.md`, `docs/README.md`, `docs/ROADMAP.md`
  - `reports/README.md`, `scripts/README.md`, `tests/README.md`
  - `src/aurora/models/inference.py`, `src/aurora/models/trainer.py`
  - `scripts/predict.py`, `scripts/prepare_dataset.py`
  - `tests/test_models.py`, `tests/test_preprocessing.py`

### 2.2 Three-Way Merge Reality (From Merge-Base `f7921e1`)
Checking from the true merge-base `f7921e1`:
- `git diff --name-status f7921e1..origin/feature/image-quality-assessment` contains **only 18 newly added (`A`) files** (`configs/quality_config.yaml`, `src/aurora/quality/*`, `scripts/{check,benchmark}_image_quality.py`, `tests/test_image_quality*.py`, `docs/IMAGE_QUALITY_*`).
- `git diff --name-status f7921e1..main` touches 20 files (15 `M`, 5 `A`), **none** of which are in `PR #3`'s 18 added files.
- **Implication:** A proper 3-way merge or `git rebase main` on `feature/image-quality-assessment` has **zero file-level conflicts**, whereas a naive patch/overwrite or resetting `main` to `b3fb201` would accidentally wipe out all of Phase 4.3!

### 2.3 Safe Rebase & Merge Resolution Order
1. **Rebase PR #3 onto `main` (`a8879af`)** (do **not** squash-overwrite `main` from `b3fb201`):
   ```bash
   git fetch origin
   git checkout feature/image-quality-assessment
   git rebase origin/main
   ```
2. **Verify Phase 4.3 files remain intact** (`docs/DATASET_BIAS_REPORT.md`, `scripts/run_shortcut_bias_audit.py`, `src/aurora/models/{inference,trainer}.py`, `scripts/predict.py`, etc.).
3. **Run both test suites after rebase:**
   ```bash
   python -m unittest discover -s tests -p 'test_*.py' -v
   ```
4. **Merge PR #3 into `main` via standard merge/PR** (preserving both Phase 4.3 reliability/bias-audit work and Phase 6.1 quality gate).
5. **Rebase `feature/phase-4.4-training-readiness` (and later Muse's Phase 5.1 branch)** onto the updated `main` before wiring cross-module integration.

---

## 3. Integration Interfaces & Fail-Closed Contracts

### 3.1 Quality Checker (`src/aurora/quality/`)
- **Entrypoint:** `assess_image(path: str | Path, config: QualityConfig | None = None, detector: EyeDetector | None = None) -> QualityResult`
- **Output (`QualityResult`):**
  - `status`: `"ACCEPT" | "RETAKE" | "REJECT" | "UNCERTAIN"`
  - `eye_status`: `"not_evaluated" | "unavailable" | "uncertain" | "not_eye" | "eye_detected"`
  - `eye_bbox`: `tuple[int, int, int, int] | None` (half-open `[left, top, right, bottom]` in EXIF-oriented original pixels)
  - `visibility`: `"unknown" | "established"`
  - `measurements`: `{"whole_image": {...}, "eye_region": {...}}` (note `eye_region` is only present when `eye_status == "eye_detected"` and `valid_eye_box` passes)
  - `problems`: `tuple[str, ...]`
  - `instructions`: `tuple[str, ...]`
  - `uncertainty`: `str`
  - `provisional`: `bool = True`

### 3.2 Future Eye Detector (`EyeDetector` Protocol)
Any future learned or landmark-based eye detector plugged into `assess_image(..., detector=...)` **must** satisfy `src/aurora/quality/eye_detection.py`:
- **Signature:** `detector(image: PIL.Image.Image) -> EyeDetection` (receives an EXIF-oriented `RGB` copy).
- **Contract invariants (enforced by `assess_image`):**
  1. `status` must be one of `{"unavailable", "uncertain", "not_eye", "eye_detected"}`.
  2. If `status != "eye_detected"`, then `bbox` **must** be `None` and `visibility_established` **must** be `False` (contradictory responses raise `ValueError` and fail closed to `EyeDetection("uncertain")`).
  3. If `status == "eye_detected"`, `bbox` must satisfy `valid_eye_box(bbox, image.size)` (`0 <= left < right <= width` and `0 <= top < bottom <= height` with `int` coordinates).
  4. Only set `visibility_established=True` when the detector has calibrated, validated evidence that the required anterior-eye structures are visible; heuristic localizers (like `OpenCVEyeDetector`) must leave `visibility_established=False`.

### 3.3 Disease Inference Pipeline (`src/aurora/models/inference.py`)
Current `src/aurora/models/inference.py` exposes:
- `load_checkpoint_for_inference(checkpoint_path, device="cpu", expected_sha256=None) -> (model, class_to_idx, metadata)` (strictly `weights_only=True`, hashing and deserializing the exact same verified bytes, returning `sha256` and provenance metadata).
- `decode_image_bounded(source, max_bytes=10_000_000, max_pixels=16_000_000) -> Image.Image` (delegates to `aurora.quality.image_validation.decode_image` when available, otherwise enforces identical byte/pixel/format/EXIF/transparency bounds locally).
- `predict_pil_image(model, image, transform, idx_to_class, device="cpu") -> dict`
- `predict_batch(model, images, idx_to_class, device="cpu") -> list[dict]`
- `predict_image(model, image_path, transform, idx_to_class, device="cpu") -> dict` (enforces `decode_image_bounded` before transform).

**Integration Contract & Pinned Provenance (Round 4 Audit Remediation):**
1. **Pinned Model Versions & Hashes:**
   - **CPU Baseline (`aurora_mobilenet_v3_large_baseline`):** `models/checkpoints/best_model.pt` and `models/trained/aurora_mobilenet_v3_large_baseline.pt` (`sha256: 3e4eceb83c159f9ae38ff4117f89b141f24d00ae30d0a0f5dc113395afdcf368`), `models/checkpoints/last_model.pt` (`sha256: 8344b800b94f2c8d1a41f5f3582b04b90a2bec5cfad5f9e21dc4a76d3c15e40b`).
   - **GPU Experiments (`aurora_mobilenet_v3_large_gpu_v1`):** Isolated under `models/checkpoints/gpu_v1/` and `models/trained/gpu_v1/` (never overwriting CPU baseline weights).
   - **Backend Requirement:** Backend adapters must pass `expected_sha256` to `load_checkpoint_for_inference`, return `model_version` and `sha256` in every screening response, and fail closed (`model_unavailable`) if artifacts are missing or checksum verification fails.
2. **Preprocessing & Dataset Manifest Fingerprints:**
   - `configs/preprocessing_config.yaml` (`sha256: 112a25ae92374c7ea590d582047c4e0e048121f0e45728c520590beb34142c31`)
   - `configs/public_preprocessing_config.yaml` (`sha256: 18ae58e7c42d799db3d8ef9ef3cccecfd93257a81d45859046e4c868f53ae5e2`)
   - `reports/candidate_datasets/v1/variants/02_expanded_v1_corpus.csv` (`sha256: 9a7c82591eeaae5ff7f60409fc199b575e9a1599484a22a02903e1d00e7930e1`)
   - `reports/candidate_datasets/v1/variants/05_binary_normal_vs_abnormal_v1.csv` (`sha256: 40f43faa4e64f0cf79a34630fb5f181949d6ae77e86550c4dc81c17f17a4dc7f`)
3. **Explicit Research Status & Binary/Multiclass Label Contracts:**
   - All disease screening outputs remain **research-only** (`clinical_validation_status: "not_clinically_validated"`), even when `QualityResult.status == "ACCEPT"`.
   - Candidate manifests must declare explicit `curation_status` (`research_retained` allow-list), `label_provenance`, `medical_review_status`, `research_eligibility`, and `clinical_validation_status`. `01_original_baseline_reference` (`leaky_reference_only` / `prohibited_leaky_reference`) is prohibited from training/evaluation.
   - Training and evaluation must explicitly select `data.label_column` (`"label"` for 5-class multiclass; `"binary_label"` for 2-class `Abnormal` vs `Normal`) and validate exact class-name parity.
4. **Pre-Inference Bounded Decode & Quality Gate:** Never pass raw unvalidated uploads directly to `predict_image(...)`; decode uploads through `quality.image_validation.decode_image` (or `decode_image_bounded` until PR #3 merges), run `assess_image(...)`, and invoke `predict_pil_image(...)` only when `quality_result.status == "ACCEPT"`.

### 3.4 Dataset Annotation Contracts (`docs/IMAGE_QUALITY_ANNOTATION.schema.json`)
All incoming datasets (including Muse's Phase 5.1 blepharitis corpus and future quality-annotated collections) must separate **quality/capture metadata** from **disease labels**:
- **Quality Manifest (`quality_annotations.jsonl`):** One JSON object per image validated against `docs/IMAGE_QUALITY_ANNOTATION.schema.json` (`schema_version: 1`), including:
  - Provenance & grouping: `image_id`, `source_id`, `source_url`, `license_id`, `sha256`, `patient_group`, `duplicate_group`, `parent_image_id`, `synthetic`, `synthetic_method`.
  - Geometry & localization: `width`, `height`, `eye_present`, `eye_bbox_xyxy` (half-open `[left, top, right, bottom]` on EXIF-oriented original).
  - Capture & eligibility: `capture_modality`, `device_group`, `visibility`, `quality_grade`, `blur_type`, `exposure_issue`, `glare`, `obstruction`, `partial_crop`, `eye_closed`, `eligibility` (`"usable" | "unusable" | "uncertain"`), `eligibility_task`.
  - Review & split hygiene: `annotation_method`, `annotation_guideline_version`, `reviewer_role`, `reviewer_agreement`, `split` (`"unassigned"` until grouped split audit completes).
- **Disease Manifest:** Stored separately and joined by `image_id`, preserving independent disease provenance and preventing quality-only negatives (e.g., non-eye images) from leaking into disease classes.
- **Split Hygiene:** Merge connected `patient_group`, `duplicate_group`, and `parent_image_id` families *before* assigning `train` / `validation` / `internal_test`, and keep `synthetic=true` out of `external_test`.

### 3.5 Fail-Closed Eligibility Behavior (`UNABLE TO ASSESS`)
When combining the quality gate (`QualityResult`), deterministic symptom red-flag checks (per `docs/FRONTEND_SAFETY_SPEC.md`), and the disease classifier:

| Quality Gate `status` | Disease Inference Allowed? | Triage / Screening Output | Required User Action |
| :--- | :---: | :--- | :--- |
| `REJECT` (`invalid_input`, `not_eye`) | **No** | **`UNABLE TO ASSESS`** | Prompt user to select/capture a valid external eye photograph (`FEEDBACK` instructions). |
| `UNCERTAIN` (`unavailable`, `uncertain`, `visibility_uncertain`) | **No** | **`UNABLE TO ASSESS`** | Surface capture hints (`problems` / `instructions`); do **not** compute or display disease probabilities. |
| `RETAKE` (resolution, brightness, contrast, or sharpness failure) | **No** | **`UNABLE TO ASSESS`** | Prompt user to retake photo addressing specific `problems`. |
| `ACCEPT` (`eye_detected` + `visibility == "established"` + thresholds pass) | **Yes** | Combine calibrated model output + symptom assessment (`GREEN` / `YELLOW` / `RED`) | Still enforce deterministic red-flag symptom escalation regardless of image prediction. |

> **Fail-Closed Rule:** If *any* stage throws an exception, returns an invalid/uncalibrated detector response, or produces `status != "ACCEPT"`, the pipeline **must** return `UNABLE TO ASSESS` and **must not** run or display disease classification probabilities.
