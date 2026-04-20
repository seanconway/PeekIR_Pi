# Capstone Project — Backend + (Upcoming) Frontend

This repo is organized into:

- `backend/`: Python backend scripts for:
  - weapon/gun detection (YOLOv8)
  - POI face matching utilities (DeepFace)
- `backend/api/`: local Node/Express API for gun detection
- `frontend/`: TypeScript UI (Vite + React)
- `docs/`: detailed code documentation

## Quick Start (Backend)

- Prereq: use Python **3.10–3.12** (Python 3.14 is currently too new for many ML wheels).
- Create + activate a virtual environment, then install deps:
  - macOS/Linux:
    - `python3.12 -m venv .venv`
    - `source .venv/bin/activate`
    - `python -m pip install -U pip`
    - `pip install -r requirements.txt`
  - Windows (PowerShell):
    - `py -3.12 -m venv .venv`
    - `.\\.venv\\Scripts\\Activate.ps1`
    - `python -m pip install -U pip`
    - `pip install -r requirements.txt`
- Start API (for frontend):
  - macOS/Linux: `python3 -m uvicorn backend.api.main:app --reload --port 8000`
  - Windows: `py -m uvicorn backend.api.main:app --reload --port 8000`
  - Logs are written to `backend/logs/backend.log` and viewable at `http://127.0.0.1:8000/api/logs`
- Verify dataset: `python3 -m backend.scripts.check_dataset`
- Train YOLO: `python3 -m backend.scripts.train_model`
- Run inference (CLI): `python3 -m backend.scripts.gunDetect --conf 0.4`
- (Optional) Build POI DB: `python3 backend/scripts/build_poi_db.py`
- (Optional) Match suspect: `python3 backend/scripts/recognize_poi.py`

## Quick Start (Frontend)

- `cd ../PeekIR/CapstoneProject/frontend`
- `npm install`
- `npm run dev`

## Documentation

See `docs/CODEBASE_DOCUMENTATION.md` for the detailed walkthrough (functions, parameters, data formats, and script interactions).
See `API_DOCUMENTATION.md` at the repo root for the full system API reference (CapstoneProject + PeekIR legacy).

## Quick Start (Gun Detection UI)

See `docs/WEB_UI.md`.

