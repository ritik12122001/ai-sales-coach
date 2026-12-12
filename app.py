"""Render / ASGI entrypoint allowing `uvicorn app:app` without manual PYTHONPATH."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sales_coach.api.main import app  # noqa: E402, F401
