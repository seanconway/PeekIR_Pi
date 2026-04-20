"""Compatibility entry point for the canonical PC FastAPI server.

The live PC backend is kept at the repository root as ``pc_server.py`` because
the frontend and setup docs run ``uvicorn pc_server:app`` from the repo root.
This module lets older ``uvicorn backend.api.main:app`` commands keep working
without maintaining a second copy of the API logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pc_server import app  # noqa: E402,F401
