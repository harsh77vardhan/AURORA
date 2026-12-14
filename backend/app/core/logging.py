"""Structured privacy-preserving logging for the AURORA backend.

Never logs image bytes, base64 payloads, client filenames, or raw symptom answers.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any


def get_logger(name: str = "aurora.backend") -> logging.Logger:
    """Return a configured logger without duplicate stream handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_request_event(
    logger: logging.Logger,
    *,
    request_id: str,
    endpoint: str,
    method: str,
    status_code: int,
    duration_ms: float,
    error_code: str | None = None,
    outcome: str | None = None,
) -> None:
    """Emit a structured JSON log record containing only safe operational metadata."""
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "endpoint": endpoint,
        "method": method,
        "status_code": status_code,
        "duration_ms": round(duration_ms, 2),
    }
    if error_code is not None:
        payload["error_code"] = error_code
    if outcome is not None:
        payload["outcome"] = outcome
    logger.info(json.dumps(payload, sort_keys=True))
