# AURORA Round 4 Backend & Integration Guide (For First-Year AIML Students)

Welcome! In [Phase 4.4](PHASE_4_4_GUIDE.md), you learned how AURORA trains a PyTorch image classifier and why dataset shortcuts matter. Now, in **Round 4**, we connect that AI model and our safety rules to a real web backend so the frontend Progressive Web App (PWA) can talk to Python over HTTP.

> **Important Safety Reminder:** AURORA is a **research prototype**, **NOT** a medical device and **NOT** clinically validated. It never gives a medical diagnosis and never issues unvalidated "healthy / GREEN" clearance.

---

## 1. What Is a Backend and What Is an API?

When you open `frontend/` in a browser, everything runs inside your browser tab (HTML, CSS, JavaScript). That is the **frontend**.

A browser tab cannot directly run PyTorch (`torch`), load `.pt` model files from your disk, or enforce server-side safety policies. For that, we need a **backend**: a Python program running on a server (or on your own laptop at `127.0.0.1:8000`) that listens for requests, runs Python code, and sends back answers.

An **API (Application Programming Interface)** is the set of URLs ("endpoints") and data rules the frontend and backend agree to use:
- The frontend sends an **HTTP request** (for example, `POST /api/v1/screening` with symptom answers and an eye photo).
- The backend processes it and returns an **HTTP response** formatted as **JSON** (JavaScript Object Notation—a structured text format that looks like a Python dictionary).

---

## 2. How FastAPI Works in AURORA

AURORA's backend uses **FastAPI** (`backend/app/main.py` and `backend/app/api/v1.py`), a modern Python web framework:

1. **Application Factory & Lifespan (`backend/app/main.py`):**
   - `create_app()` creates the `FastAPI` app, enables **CORS** (Cross-Origin Resource Sharing) so `http://127.0.0.1:4173` (frontend) is allowed to call `http://127.0.0.1:8000` (backend), and attaches the API routes.
   - `lifespan(app)` runs **once** when the server starts up: it loads `Settings` from environment variables, loads `configs/safety_rules.yaml` into `SafetyRouter`, initializes the quality/eye-detection/uncertainty adapters, and—if `AURORA_RESEARCH_MODE=true`—loads the PyTorch model into memory.
2. **Pydantic Schemas (`backend/app/schemas/screening.py`):**
   - FastAPI uses **Pydantic** models (like `SymptomInput`, `ImageQualityResponse`, `ScreeningResponse`) to automatically check that incoming data and outgoing JSON match the exact expected types.
3. **Concurrency & Timeouts (`backend/app/api/v1.py`):**
   - Image decoding and PyTorch inference are CPU-heavy, so FastAPI runs them in a worker thread via `run_in_threadpool(...)` under an `asyncio.Semaphore` (default max `4` concurrent requests) and `asyncio.wait_for(..., timeout=15.0)` so one slow request cannot freeze the whole server.

### Active Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Liveness probe: returns `{"status": "ok", "service": "aurora-backend"}`. |
| `GET /ready` | Readiness probe: reports whether safety rules, quality gate, and disease model are loaded. |
| `GET /api/v1/capabilities` | Advertises non-diagnostic flags, `research_mode`, upload limits (`10 MB`, `16 MP`), and supported languages (`en`, `hi`). |
| `POST /api/v1/image-quality` | Validates an uploaded image in memory and runs the fail-closed quality/eye-visibility gate. |
| `POST /api/v1/screening` | Runs the full 3-stage pipeline: (1) urgent red-flag symptom routing, (2) image quality gate, (3) optional experimental model + uncertainty check. |

---

## 3. How the Frontend Sends an Image (`multipart/form-data` + `XMLHttpRequest`)

Plain JSON cannot easily carry raw binary files like a `.jpg` or `.png` photo. Instead, `frontend/src/api.js` uses **`FormData`** (`multipart/form-data`), which packs text fields and binary image bytes into one HTTP `POST` request.

Why does `submitScreening()` in `frontend/src/api.js` use **`XMLHttpRequest` (`xhr`)** instead of `fetch()`?
- `fetch()` does not give built-in upload progress percentages in browsers.
- `XMLHttpRequest` provides `xhr.upload.addEventListener("progress", ...)`, allowing the UI to show a live upload progress bar while sending the photo, along with clean `ontimeout`, `onerror`, and `onabort` handling.

---

## 4. How the Backend Loads the AI Model Safely (`weights_only=True`)

In PyTorch, standard `torch.load(...)` uses Python's `pickle` module under the hood—which can execute arbitrary malicious code if someone tampers with a `.pt` file.

To stay safe:
1. `DiseaseScreeningAdapter.load()` in `backend/app/adapters/disease_adapter.py` calls `load_checkpoint_for_inference(..., device="cpu")` from `src/aurora/models/inference.py`.
2. That function strictly enforces **`torch.load(..., map_location="cpu", weights_only=True)`** with **no** unsafe fallback.
3. The model is loaded **once** during FastAPI `lifespan` startup (not on every request!) so predictions are fast and memory stays bounded.
4. Uploaded user images are validated in memory (`backend/app/core/security.py`: magic bytes for JPEG/PNG/WebP, `<= 10 MB`, `<= 16 MP`, no animated images, EXIF orientation fix) and are **never written to disk**.

---

## 5. How Inference & Fail-Closed `UNABLE_TO_ASSESS` Work

Inside `ScreeningService.screen()` (`backend/app/services/screening_service.py`), AURORA follows a **strict 3-stage fail-closed order**:

1. **Stage 1 — Urgent Symptom Routing First (`SafetyRouter`):**
   - Evaluates `configs/safety_rules.yaml` (and `frontend/src/safety.js` locally in the browser so offline users are still protected).
   - If any red-flag rule matches (e.g., `vision == "sudden"`, `pain == "strong"`, `injury == "yes"`, `chemical_exposure == "yes"`), AURORA **immediately returns `outcome: "RED"`** with `urgent_bypass: true` and **skips image quality and ML inference**.
2. **Stage 2 — Image Validation & Quality Gate (`QualityAssessmentAdapter`):**
   - If the image is missing or `quality.status != "ACCEPT"` (for example, `RETAKE`, `REJECT`, or `UNCERTAIN` when no calibrated eye-visibility detector is active), AURORA **stops** and returns **`outcome: "UNABLE_TO_ASSESS"`**. It never runs the disease classifier on an unverified photo.
3. **Stage 3 — Experimental Inference + Uncertainty (`DiseaseScreeningAdapter` + `UncertaintyAdapter`):**
   - Runs `predict_batch(...)` inside `torch.inference_mode()` only when `AURORA_RESEARCH_MODE=true` and `quality.status == "ACCEPT"`.
   - `UncertaintyAdapter` checks whether the model is calibrated (`calibrated=False` right now), checks normalized Shannon entropy (`> 0.70`), and checks top-1 minus top-2 probability margin (`< 0.15`).
   - If the model fails to load, crashes, is uncalibrated, or is uncertain, AURORA **fails closed** to **`UNABLE_TO_ASSESS`**. It **never** guesses `"Normal"` or `"GREEN"` when something goes wrong.

---

## 6. End-to-End Flow at a Glance

```text
User (PWA in Browser)
  │
  ├─► 1. Answers 6 symptom questions (+ optional eye photo)
  │      └─► Local check (frontend/src/safety.js): urgent red flag? -> Immediate RED guidance (even offline!)
  │
  ├─► 2. Sends multipart/form-data via XMLHttpRequest (frontend/src/api.js)
  │      └─► POST http://127.0.0.1:8000/api/v1/screening
  │
  ▼
FastAPI Backend (backend/app/)
  ├─► Stage 1: SafetyRouter (configs/safety_rules.yaml) -> RED if urgent
  ├─► Stage 2: Security decode + QualityAssessmentAdapter -> UNABLE_TO_ASSESS if not ACCEPT
  ├─► Stage 3: DiseaseScreeningAdapter (MobileNetV3-Large, CPU) + UncertaintyAdapter
  │            -> UNABLE_TO_ASSESS if uncalibrated/uncertain/error, else EXPERIMENTAL_RESEARCH_ONLY
  │
  └─► Returns JSON (ScreeningResponse) -> Frontend renders localized EN/HI guidance
```

---

## 7. Beginner-Friendly Commands

Run these from the repository root (`AURORA/`):

```bash
# 1. Activate your virtual environment (Fish: source .venv/bin/activate.fish)
source .venv/bin/activate
pip install -e .
pip install -r backend/requirements.txt

# 2. Start the FastAPI backend (Terminal 1)
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# 3. Start the static frontend PWA (Terminal 2)
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend

# 4. Check API health and capabilities with curl (Terminal 3)
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/ready | python3 -m json.tool
curl -s http://127.0.0.1:8000/api/v1/capabilities | python3 -m json.tool

# 5. Run unit tests
pytest -m unit -v
```

*(Tip: While the backend is running, open `http://127.0.0.1:8000/docs` in your browser to explore FastAPI's interactive Swagger UI!)*

---

## 8. Three Practical Exercises

Try these on your own to build confidence with FastAPI, HTTP APIs, and fail-closed ML design:

1. **Exercise 1 — Explore Live Endpoints with `curl` and Swagger UI:**
   - Start `uvicorn` as shown above.
   - Call `/health`, `/ready`, and `/api/v1/capabilities` using `curl`.
   - Then set `AURORA_RESEARCH_MODE=true` before starting `uvicorn` and compare how `research_mode` and `disease_model_loaded` change in `/ready` and `/api/v1/capabilities`.
2. **Exercise 2 — Test Fail-Closed Safety Routing (`RED` vs `UNABLE_TO_ASSESS`):**
   - Send a `POST /api/v1/screening` request using `curl -F` with `symptoms_json='{"vision":"sudden"}'` and **no image**. Verify that `outcome` is `"RED"` and `urgent_bypass` is `true`.
   - Next, send `symptoms_json='{"vision":"normal","pain":"none","injury":"no"}'` with **no image**. Verify that `outcome` is `"UNABLE_TO_ASSESS"` and `reason` is `"image_missing"`.
3. **Exercise 3 — Experiment with Uncertainty Thresholds in Python:**
   - Open a Python shell inside `.venv` and import `UncertaintyAdapter` from `backend.app.adapters.uncertainty_adapter` (with `PYTHONPATH=backend` or `cd backend`).
   - Test `adapter.evaluate({"Normal": 0.90, "Cataract": 0.10}, calibrated=False)` vs `calibrated=True`, and try a near-tie like `{"Normal": 0.45, "Cataract": 0.40, "Uveitis": 0.15}` with `calibrated=True`. Observe how `normalized_entropy`, `top_margin`, and `abstain` behave!
