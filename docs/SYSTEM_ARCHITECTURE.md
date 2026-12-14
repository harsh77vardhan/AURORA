# AURORA System Architecture

**Document Scope:** End-to-end system architecture, safety invariants, REST API contracts, and fail-closed module adapters for AURORA (Automated Unified Retinal & Ocular Recognition Assistant).  
**Status:** Research prototype architecture — **NOT clinically validated, NOT a diagnostic medical device.**

> **Non-Diagnostic Guardrail:** AURORA is an anterior eye screening and referral-support research prototype. It is **not** a medical device, **not** clinically validated, and **not** a replacement for an ophthalmologist or optometrist. All automated gates and model adapters must **fail closed** and never fabricate clinical eligibility or absence of disease.

---

## 1. End-to-End Screening Pipeline

The AURORA screening workflow follows a strict 11-stage pipeline:

```text
User Interface -> Symptom Intake -> Urgent-Symptom Routing -> Image Capture -> Image Validation -> Eye Localization -> Image Quality Assessment -> Experimental Disease Screening -> Uncertainty Assessment -> Referral Guidance -> Screening Report
```

### 1.1 Pipeline Flowchart

```mermaid
flowchart TD
    UI["User Interface (Bilingual PWA: en / hi)"] --> SI["Symptom Intake (Structured Questionnaire)"]
    SI --> USR{"Urgent-Symptom Routing (Deterministic Red-Flag Rules)"}

    USR -- "Red-flag present (e.g. sudden vision loss, strong pain, injury)" --> RG_RED["Referral Guidance: RED Urgent Care (Bypass Image & ML)"]
    RG_RED --> SR["Screening Report (Exportable Summary)"]

    USR -- "No immediate red flags" --> IC["Image Capture (Camera or Upload <= 10 MB)"]
    IC -- "Photo skipped" --> UTA_SKIP["UNABLE TO ASSESS (No Image Provided)"]
    UTA_SKIP --> RG_UTA["Referral Guidance: Retake or Routine Review"]
    RG_UTA --> SR

    IC -- "Photo provided" --> IV["Image Validation (Size, Magic Bytes, Pixel Bounds, EXIF, Alpha)"]
    IV -- "Invalid / Corrupt / Unsupported" --> UTA_QUAL["UNABLE TO ASSESS (REJECT / RETAKE)"]
    IV -- "Valid Image" --> EL["Eye Localization (EyeDetector Protocol)"]

    EL --> IQA["Image Quality Assessment (Whole-Image & ROI Metrics -> QualityResult)"]
    IQA -- "status != ACCEPT (REJECT, RETAKE, UNCERTAIN)" --> UTA_QUAL
    UTA_QUAL --> RG_UTA

    IQA -- "status == ACCEPT (eye_detected & visibility == established)" --> EDS["Experimental Disease Screening (MobileNetV3-Large, weights_only=True)"]
    EDS --> UA{"Uncertainty Assessment (Calibration / OOD / Abstention Gate)"}

    UA -- "High uncertainty or OOD" --> UTA_MODEL["UNABLE TO ASSESS (Model Abstention)"]
    UTA_MODEL --> RG_UTA

    UA -- "Within calibrated bounds (Research Mode)" --> RG_BAND["Referral Guidance (Combined Symptoms + Calibrated Output)"]
    RG_BAND --> SR
```

---

## 2. Explicit Separation of Concerns

AURORA strictly separates six distinct technical and clinical concepts so that no stage's output is conflated with another:

| Concept | Responsibility | What It Is **NOT** |
| :--- | :--- | :--- |
| **1. Technical Image Eligibility** | Verifies bounded byte reads (`max_bytes`), pixel limits (`max_pixels`), still JPEG/PNG/WebP format, `image.verify()`, EXIF orientation normalization, opaque alpha check, and pixel-level metrics (resolution, brightness, contrast, sharpness). | Does **not** establish that an anterior eye is visible or that the image is clinically interpretable. |
| **2. Eye Detection (`EyeDetector`)** | Localizes an anterior eye bounding box (`EyeBox` `[left, top, right, bottom]` in EXIF-oriented pixels) and reports `EyeStatus` (`"not_evaluated"`, `"unavailable"`, `"uncertain"`, `"not_eye"`, `"eye_detected"`) plus `visibility_established: bool`. | A bounding box alone (e.g., heuristic OpenCV Haar detection with `visibility_established=False`) does **not** authorize disease inference. |
| **3. Experimental Model Predictions** | Runs `MobileNetV3-Large` (`src/aurora/models/inference.py`) over 5 research classes (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`) when gated and enabled. | **Not** a clinical diagnosis, **not** calibrated diagnostic probability, and subject to known dataset limitations (including the `Normal` `41–89 px` thumbnail resolution shortcut). |
| **4. Clinical Uncertainty & Abstention** | Evaluates whether calibrated confidence, out-of-distribution (OOD) checks, or upstream quality/detector gates warrant abstention (`UNABLE TO ASSESS`). | Abstention is **not** a low-risk or `Normal` result. |
| **5. Symptom-Based Urgency** | Deterministic rules inspecting structured symptom answers (`vision === "sudden"`, `pain === "strong"`, `injury === "yes"`, and planned additions such as chemical exposure). | Independent of image appearance; **immediately short-circuits** photo capture and ML inference. |
| **6. Referral Decisions** | Maps combined deterministic symptom rules, quality/uncertainty status, and (when validated and enabled) calibrated screening outputs into `GREEN`, `YELLOW`, `RED`, or `UNABLE TO ASSESS` with region-appropriate care guidance. | **Never** derived solely from classifier softmax probabilities. |

### Non-Negotiable Safety Invariant

> **Invariant:** A failed, skipped, or uncertain image assessment (`status != "ACCEPT"`, missing detector visibility, model abstention, or backend unavailability) must **NEVER** be interpreted as absence of disease, `Normal`, `GREEN`, or `YELLOW`. Every such case must resolve to `UNABLE TO ASSESS` (unless superseded by a deterministic `RED` symptom-based urgent escalation).

---

## 3. Component & Runtime Architecture

- **Frontend (`frontend/`):** Static, offline-capable bilingual (`en` / `hi`) Progressive Web App (HTML/CSS/ES modules, zero build dependencies). Handles UI rendering, structured symptom intake, client-side file pre-checks (`<= 10 MB`, JPEG/PNG/WebP magic bytes, `image.decode()`), camera capture, and report export.
- **Backend (`backend/app/`):** FastAPI + Uvicorn service running on CPU. Loads deterministic safety rules (`configs/`) and, when configured, the PyTorch checkpoint (`models/checkpoints/best_model.pt` via `weights_only=True`).
- **Core ML & Quality Packages (`src/aurora/`):**
  - `src/aurora/quality/`: Offline CPU-only image validation, eye detector protocol, quality metrics, and fail-closed `assess_image(...)` pipeline (PR #3 contract).
  - `src/aurora/models/`: `MobileNetV3-Large` architecture and `load_checkpoint_for_inference` / `predict_batch` / `predict_image` (`weights_only=True`).

---

## 4. REST API Contracts

All endpoints are served by the FastAPI backend (default `http://127.0.0.1:8000`) with JSON responses and explicit CORS configuration (`AURORA_CORS_ORIGINS`).

### 4.1 `GET /health`
Liveness probe confirming the API process is running.
- **Response (`200 OK`):**
  ```json
  {
    "status": "ok",
    "service": "aurora-backend",
    "research_mode": true
  }
  ```

### 4.2 `GET /ready`
Readiness probe verifying configuration, safety rules, and model checkpoint availability (without running inference).
- **Response (`200 OK` when ready, `503 Service Unavailable` if required artifacts fail to load):**
  ```json
  {
    "ready": true,
    "checkpoint_loaded": true,
    "checkpoint_path": "models/checkpoints/best_model.pt",
    "quality_gate_available": true,
    "safety_rules_loaded": true
  }
  ```

### 4.3 `GET /api/v1/capabilities`
Advertises active backend capabilities, supported upload limits, non-diagnostic disclaimer, and whether experimental model inference is enabled (`AURORA_RESEARCH_MODE`).
- **Response (`200 OK`):**
  ```json
  {
    "non_diagnostic_disclaimer": "Research prototype only. Not clinically validated or a diagnostic medical device.",
    "research_mode": true,
    "max_upload_bytes": 10000000,
    "max_image_pixels": 16000000,
    "supported_mime_types": ["image/jpeg", "image/png", "image/webp"],
    "supported_triage_bands": ["GREEN", "YELLOW", "RED", "UNABLE TO ASSESS"],
    "experimental_classes": ["Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis"]
  }
  ```

### 4.4 `POST /api/v1/image-quality`
Runs image validation, eye localization, and quality assessment without running disease classification.
- **Request:** `multipart/form-data` with `image` file (`<= AURORA_MAX_UPLOAD_BYTES`).
- **Response (`200 OK`):** Serialized `QualityResult` contract:
  ```json
  {
    "status": "UNCERTAIN",
    "eye_status": "unavailable",
    "eye_bbox": null,
    "visibility": "unknown",
    "measurements": {
      "whole_image": {
        "width": 640,
        "height": 480,
        "brightness": 124.5,
        "contrast": 42.1,
        "sharpness": 180.3,
        "dark_fraction": 0.02,
        "bright_fraction": 0.01
      }
    },
    "problems": ["eye_not_established"],
    "instructions": ["Ensure one open eye is clearly centered and in focus."],
    "uncertainty": "No calibrated eye-visibility detector is active.",
    "provisional": true
  }
  ```
- **Error Responses:** `400 Bad Request` / `413 Payload Too Large` / `415 Unsupported Media Type` on malformed or oversized uploads.

### 4.5 `POST /api/v1/screening`
Executes deterministic urgent-symptom routing first, followed (only if no red flags) by image quality gating and—when `QualityResult.status == "ACCEPT"` and `AURORA_RESEARCH_MODE=true`—experimental disease screening and uncertainty assessment.
- **Request:** `multipart/form-data` with:
  - `symptoms`: JSON string matching questionnaire fields (`eye`, `symptoms`, `duration`, `pain`, `vision`, `injury`, plus optional extended safety fields).
  - `image`: Optional image file (must be omitted or bypassed when urgent red-flag symptoms are present).
- **Response (`200 OK`):**
  - `triage_band`: `"RED" | "YELLOW" | "GREEN" | "UNABLE TO ASSESS"`
  - `urgent_escalation`: `bool` (true when deterministic red-flag symptom rules fire)
  - `escalation_reasons`: `list[str]`
  - `quality_result`: `QualityResult | null`
  - `experimental_screening`: `null` whenever `urgent_escalation == true` or `quality_result.status != "ACCEPT"` or `research_mode == false`; otherwise contains `predicted_class`, `confidence`, `probabilities`, and `disclaimer`.
  - `referral_guidance`: Plain-language next steps and region-appropriate provider type (e.g., `"Emergency eye care service"` on `RED`).

---

## 5. Fail-Closed Adapter Contracts

### 5.1 Quality & Eye-Detection Adapter (`src/aurora/quality/`)
Matches the PR #3 (`origin/feature/image-quality-assessment`) contract:
- **Entrypoint:** `assess_image(path, config=None, detector=None) -> QualityResult`
- **Statuses:** `QualityResult.status` is strictly one of `"ACCEPT" | "RETAKE" | "REJECT" | "UNCERTAIN"`.
- **EyeDetector Protocol:** `detector(image: PIL.Image.Image) -> EyeDetection` receives an EXIF-oriented `RGB` copy and must enforce:
  1. `status` in `{"unavailable", "uncertain", "not_eye", "eye_detected"}`.
  2. If `status != "eye_detected"`, `bbox` must be `None` and `visibility_established` must be `False` (contradictions fail closed to `EyeDetection("uncertain")`).
  3. If `status == "eye_detected"`, `bbox` must satisfy `valid_eye_box(bbox, image.size)` (`0 <= left < right <= width`, `0 <= top < bottom <= height`).
  4. `visibility_established=True` is permitted only with calibrated, validated evidence of anterior-eye visibility.
- **Adapter Rule:** The backend screening adapter **must** treat any `QualityResult.status != "ACCEPT"` (or any exception raised during decode/assessment) as `UNABLE TO ASSESS` and **must not** invoke `predict_image(...)`.

### 5.2 Disease Inference Adapter (`src/aurora/models/inference.py`)
- **Checkpoint Loading:** `load_checkpoint_for_inference(checkpoint_path, device="cpu")` strictly enforces `torch.load(..., map_location=resolved_device, weights_only=True)` with **no** unsafe pickle fallback.
- **Class Mapping:** Uses the checkpoint's persisted `class_to_idx` mapping (`idx_to_class`) rather than hardcoded label indices.
- **Inference Execution:** Uses `torch.inference_mode()` (`predict_batch` / `predict_image`). If the checkpoint is missing, corrupt, fails `weights_only=True` deserialization, or `AURORA_RESEARCH_MODE` is disabled, the adapter fails closed and returns `UNABLE TO ASSESS` (or omits experimental predictions) rather than fabricating scores.
