# AURORA FastAPI Backend

> **Non-Diagnostic Research Prototype:** AURORA is an anterior eye screening and referral-support research prototype. It is **NOT** clinically validated, **NOT** a diagnostic medical device, and **never** issues unvalidated `GREEN` low-risk clinical clearance.

## Local Setup

1. Activate the project virtual environment and install the `aurora` package in editable mode from the repository root:

```bash
source .venv/bin/activate
pip install -e .
pip install -r backend/requirements.txt
```

2. Run the FastAPI development server from the repository root:

```bash
uvicorn app.main:app --app-dir backend --reload --port 8000
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURORA_API_HOST` | `127.0.0.1` | Bind host |
| `AURORA_API_PORT` | `8000` | Bind port |
| `AURORA_CORS_ORIGINS` | `["http://127.0.0.1:4173","http://localhost:4173"]` | Allowed CORS origins (JSON list or comma-separated) |
| `AURORA_MAX_UPLOAD_BYTES` | `10000000` | Maximum upload size in bytes |
| `AURORA_MAX_IMAGE_PIXELS` | `16000000` | Maximum decoded image pixels (decompression bomb guard) |
| `AURORA_RESEARCH_MODE` | `false` | Enable experimental disease classifier (requires `quality.status == "ACCEPT"` and valid local checkpoint) |
| `AURORA_CHECKPOINT_PATH` | `models/checkpoints/best_model.pt` | Local PyTorch checkpoint path (`weights_only=True`) |
| `AURORA_PREPROCESSING_CONFIG` | `configs/preprocessing_config.yaml` | Preprocessing config path |
| `AURORA_SAFETY_RULES_PATH` | `configs/safety_rules.yaml` | Externalized clinician-reviewable safety rules |
| `AURORA_REQUEST_TIMEOUT_SEC` | `15.0` | Per-request execution timeout in seconds |

## Endpoints

- `GET /health` — Liveness probe.
- `GET /ready` — Readiness probe reporting safety rules, quality gate, and model state.
- `GET /api/v1/capabilities` — Reports active capabilities, non-diagnostic flags, and upload limits.
- `POST /api/v1/image-quality` — Validates uploaded JPEG/PNG/WebP image in memory and runs the fail-closed quality/eye gate.
- `POST /api/v1/screening` — Runs deterministic red-flag symptom routing first (`RED` urgent bypass), followed by in-memory image validation/quality gating (`UNABLE_TO_ASSESS` if missing or not `ACCEPT`), and optional experimental research screening (`AURORA_RESEARCH_MODE=true`).
