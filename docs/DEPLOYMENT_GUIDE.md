# AURORA Deployment Guide

**Scope:** Local development, Docker Compose setup, CPU runtime recommendations, and future cloud planning for AURORA.  
**Status:** Research prototype — **NOT clinically validated, NOT a diagnostic medical device.**

> **Deployment Authorization Policy:** **No public medical or clinical deployment is authorized without explicit owner approval and formal clinical validation.** All instructions below are for local research, engineering verification, and controlled prototype testing only.

---

## 1. Prerequisites & Model Artifact Placement

1. **Python & Environment:** Python `>= 3.10` (tested on `3.12` in Docker and local `.venv`).
2. **Environment File:** Copy `.env.example` to `.env` and adjust values as needed (never commit `.env` to Git):
   ```sh
   cp .env.example .env
   ```
3. **Model Checkpoint Placement (`models/checkpoints/best_model.pt`):**
   - Model checkpoints (`.pt`) are gitignored and never baked into Docker images.
   - Ensure the baseline checkpoint exists locally at `models/checkpoints/best_model.pt` (expected size `26,934,037` bytes, SHA-256 `3e4eceb83c159f9ae38ff4117f89b141f24d00ae30d0a0f5dc113395afdcf368` per [`models/artifact_manifest.json`](../models/artifact_manifest.json)).
   - Verify checksum:
     ```sh
     sha256sum models/checkpoints/best_model.pt
     ```
   - The backend loads checkpoints strictly with `torch.load(..., weights_only=True)` via [`src/aurora/models/inference.py`](../src/aurora/models/inference.py).

---

## 2. Local Development Startup (Without Docker)

### 2.1 Backend API (`uvicorn`)

Activate the virtual environment from the repository root:
- **Fish shell:** `source .venv/bin/activate.fish`
- **Bash / Zsh:** `source .venv/bin/activate`

Install the core `aurora` package (editable) and backend dependencies:
```sh
pip install -e .
pip install -r backend/requirements.txt
```

Start the FastAPI backend:
```sh
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
*(Or `cd backend && uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload` when `aurora` is installed via `pip install -e .`.)*

### 2.2 Frontend Static PWA (`http.server`)

In a second terminal from the repository root:
```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```
Open [http://127.0.0.1:4173](http://127.0.0.1:4173).

> **Note:** Browser camera APIs (`getUserMedia`) and PWA service workers require a secure context (`127.0.0.1` / `localhost`, or HTTPS). Serving `frontend/` over plain HTTP on a LAN IP will disable camera access in most browsers.

---

## 3. Docker Compose Usage (Optional Local Setup)

[`docker-compose.yml`](../docker-compose.yml) runs:
- `backend` (built from [`backend/Dockerfile`](../backend/Dockerfile), non-root user `aurora`, port `8000`)
- `frontend` (`python:3.12-slim` static server, port `4173`)

Both `models/` and `configs/` are mounted **read-only** (`:ro`) at `/app/models` and `/app/configs`.

```sh
# Build and start both services
docker compose up --build

# Run in background
docker compose up --build -d

# View logs
docker compose logs -f backend

# Stop services
docker compose down
```

---

## 4. Environment Variables

Configured in [`.env.example`](../.env.example):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURORA_ENV` | `development` | Runtime environment label (`development`, `test`, `staging`). |
| `LOG_LEVEL` | `INFO` | Application log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `AURORA_API_HOST` | `127.0.0.1` | Bind host for Uvicorn (`0.0.0.0` inside Docker). |
| `AURORA_API_PORT` | `8000` | Bind port for Uvicorn. |
| `AURORA_CORS_ORIGINS` | `http://127.0.0.1:4173,http://localhost:4173` | Comma-separated allowed frontend origins for CORS. |
| `AURORA_RESEARCH_MODE` | `true` | Enables experimental model inference when quality gate returns `ACCEPT`. |
| `AURORA_CHECKPOINT_PATH` | `models/checkpoints/best_model.pt` | Path to the PyTorch checkpoint loaded with `weights_only=True`. |
| `AURORA_SAFETY_RULES_PATH` | `configs/safety_rules.yaml` | Path to deterministic symptom escalation and triage rules. |
| `AURORA_MAX_UPLOAD_BYTES` | `10000000` | Maximum accepted upload size in bytes (`10 MB`). |
| `AURORA_MAX_IMAGE_PIXELS` | `16000000` | Maximum decoded pixel count (`16 MP`) to prevent decompression bombs. |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | — | Optional Kaggle credentials for dataset scripts only (not used by backend). |

---

## 5. CPU Deployment Recommendations

- **Hardware Baseline:** Designed for CPU-only hosts (e.g., AMD Ryzen 5 / 16 GB RAM, no GPU).
- **Worker Count:** Run `uvicorn` with `1` worker locally (or `<= 2` workers on modest CPU hosts) so PyTorch model weights and `torch.inference_mode()` buffers stay well within RAM limits.
- **Image Bounds:** Keep `AURORA_MAX_UPLOAD_BYTES=10000000` and `AURORA_MAX_IMAGE_PIXELS=16000000` enabled to bound memory usage per request.
- **Training Policy:** Never run multi-epoch or backbone-unfrozen training on CPU hosts; offload training to GPU environments (Colab/Kaggle) and deploy only verified checkpoints.

---

## 6. Health Checks & Verification

```sh
# Liveness check
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# Readiness check (verifies safety rules & checkpoint availability)
curl -s http://127.0.0.1:8000/ready | python3 -m json.tool

# Capabilities & active limits
curl -s http://127.0.0.1:8000/api/v1/capabilities | python3 -m json.tool
```

---

## 7. Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `GET /ready` returns `503` or `checkpoint_loaded: false` | Missing `models/checkpoints/best_model.pt` or wrong `AURORA_CHECKPOINT_PATH` | Verify the `.pt` file exists locally and matches `models/artifact_manifest.json`. In Docker, confirm `./models:/app/models:ro` is mounted. |
| `ModuleNotFoundError: No module named 'aurora'` | Core package not installed in active `.venv` | Activate `.venv` and run `pip install -e .`. |
| Browser shows CORS error calling `:8000` from `:4173` | Origin mismatch (`localhost` vs `127.0.0.1`) | Ensure `AURORA_CORS_ORIGINS` includes both `http://127.0.0.1:4173` and `http://localhost:4173`. |
| Screening returns `UNABLE TO ASSESS` for valid eye photos | Quality gate or eye-visibility detector failed closed | Expected when no calibrated eye-visibility detector is active (`visibility_established=False`). Do not bypass the quality gate. |
| Frontend changes not visible in browser | Stale PWA service worker (`frontend/sw.js`) | Close open app tabs, hard-refresh, or clear site storage in browser DevTools. |

---

## 8. Optional Future Cloud Deployment Plan (Not Currently Authorized)

> **Reminder:** **No public medical deployment of AURORA is authorized without explicit project-owner approval and formal clinical validation.**

If future clinical validation and owner sign-off are completed, a cloud deployment should follow these architectural guardrails:
1. **TLS & Secure Contexts:** Terminate HTTPS in front of both the static frontend (CDN / object storage) and backend API so browser `getUserMedia` and PWA features work on mobile devices.
2. **Ephemeral In-Memory Processing:** Process uploaded eye photos strictly in memory or ephemeral tmpfs with zero unconsented persistence or third-party telemetry.
3. **Immutable Container + Externalized Artifacts:** Deploy `backend/Dockerfile` as a non-root container with read-only root filesystem where possible, pulling signed model checkpoints from a private artifact store verified against SHA-256 checksums.
4. **Autoscaling & Resource Caps:** Enforce request timeouts, memory limits, and upload size caps at the ingress/reverse-proxy layer in addition to FastAPI validation.
5. **Regional Clinical Governance:** Configure region-specific emergency numbers, referral directories, and clinician-approved triage rules prior to any external user access.
