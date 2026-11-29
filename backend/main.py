"""Entrypoint for running the PROJECT ECHO FastAPI backend."""
from __future__ import annotations

import os
import sys

# Ensure repository root is on sys.path when invoked as `python backend/main.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import uvicorn
from backend.api.routes import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
