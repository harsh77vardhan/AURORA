#!/usr/bin/env python3
"""One-command local development launcher for AURORA (FastAPI + static PWA).

Verifies dependencies and model availability, launches uvicorn and the frontend
static server on localhost, waits for readiness, and shuts down cleanly on Ctrl+C.
Research prototype only — NOT clinically validated, NOT a diagnostic device.
"""

from __future__ import annotations

import argparse
import importlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_environment() -> list[str]:
    """Verify core dependencies and required configuration files."""
    errors: list[str] = []
    for mod in ("fastapi", "uvicorn", "PIL", "torch", "yaml", "aurora"):
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            errors.append(f"Missing Python package '{mod}': {exc}")
    for req_file in (
        REPO_ROOT / "configs" / "safety_rules.yaml",
        REPO_ROOT / "frontend" / "index.html",
        REPO_ROOT / "backend" / "app" / "main.py",
    ):
        if not req_file.exists():
            errors.append(f"Missing required file: {req_file}")
    return errors


def wait_for_http(url: str, timeout_sec: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=4173)
    parser.add_argument("--bind", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--check-only", action="store_true", help="Verify environment and exit.")
    args = parser.parse_args()

    errors = check_environment()
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    ckpt = REPO_ROOT / "models" / "checkpoints" / "best_model.pt"
    print(f"[AURORA] Repo root : {REPO_ROOT}")
    print(f"[AURORA] Python    : {sys.executable}")
    print(f"[AURORA] Baseline  : {'present' if ckpt.exists() else 'missing (safe unavailable mode)'}")
    if args.check_only:
        print("[AURORA] Environment check passed.")
        return 0

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        args.bind,
        "--port",
        str(args.api_port),
    ]
    web_cmd = [
        sys.executable,
        "-m",
        "http.server",
        str(args.web_port),
        "--bind",
        args.bind,
        "--directory",
        str(REPO_ROOT / "frontend"),
    ]

    api_proc = subprocess.Popen(api_cmd, cwd=str(REPO_ROOT))
    web_proc = subprocess.Popen(web_cmd, cwd=str(REPO_ROOT))

    def shutdown(*_args: object) -> None:
        for proc in (web_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (web_proc, api_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, lambda *a: (shutdown(), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda *a: (shutdown(), sys.exit(0)))

    api_ok = wait_for_http(f"http://{args.bind}:{args.api_port}/health")
    web_ok = wait_for_http(f"http://{args.bind}:{args.web_port}/")
    if not (api_ok and web_ok):
        print("[ERROR] Services failed to become ready in time.", file=sys.stderr)
        shutdown()
        return 1

    print("\n[AURORA] Local research prototype is running:")
    print(f"  Frontend PWA : http://{args.bind}:{args.web_port}/")
    print(f"  Backend API  : http://{args.bind}:{args.api_port}/docs")
    print("  Press Ctrl+C to shut down cleanly.\n")

    try:
        while True:
            if api_proc.poll() is not None or web_proc.poll() is not None:
                print("[ERROR] A child server exited unexpectedly.", file=sys.stderr)
                shutdown()
                return 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
