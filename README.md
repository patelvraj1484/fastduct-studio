# FastDuct Studio

Web-based multi-model YOLO drawing inspection studio for automated HVAC and MEP component takeoff on architectural floor plans and CAD drawings.

## Key Capabilities

- **3-Model Background Ensemble**: Runs three specialized YOLO `.pt` detectors in parallel workflow (`fastduct_model/weights/best.pt`, `models/old.pt`, and `models/reducer.pt`) and merges overlapping predictions per class using `torchvision.ops.nms`.
- **High-Resolution Tiled Scanning**: Optional sliding-window tiled pass (`640×640` crops with `25%` overlap + overview pass) for dense multi-zone blueprints.
- **Interactive CAD Viewport**: Drag-and-drop or clipboard paste upload, smooth cursor-centered zoom & pan, hover inspection HUD with corner reticles, class visibility toggles (double-click any chip to isolate), and instant search/filtering by class or ID.
- **Resolution-Scaled & Safe Exports**: Export annotated full-resolution PNGs (proportionally scaled strokes and labels), formula-injection-safe CSV takeoffs, and structured JSON detection reports.
- **Built-in Sample Blueprints**: One-click sample floor plans (`testing-img/sample-floorplan-1.jpg` and `testing-img/sample-floorplan-2.jpg`) plus a synthetic CAD plan endpoint (`/api/sample-plan`).

## Ensemble Model Breakdown

| Weight File | Tracked Classes | Role |
|---|---|---|
| `fastduct_model/weights/best.pt` | `Damper`, `Diffuser`, `Exhaust_Grill`, `Fire_Damper`, `RCP1`, `Return_Grill`, `Round_Diffuser`, `Slot_Diffuser`, `Thermostat`, `VAV` | HVAC terminals, dampers, grilles, & controls (`yolov8s.pt`, 200 epochs) |
| `models/old.pt` | `duct`, `bend`, `txt`, `3` | Core ductwork runs, bends, & plan text annotations |
| `models/reducer.pt` | `reducer` | Duct transition & reducer fittings |

## Project Structure

- `backend/detector.py` — Thread-safe `EnsembleRegistry` with cached weight discovery, per-model inference locking, tiled inference, and per-class NMS deduplication.
- `backend/server.py` — Starlette + Uvicorn API server, validated parameter parsing, configurable CORS (`FASTDUCT_CORS_ORIGINS`), sample drawing catalog, and static frontend serving.
- `frontend/` — Vanilla HTML/CSS/JS CAD inspection workspace (`index.html`, `styles.css`, `app.js`).
- `testing-img/` — Clean sample HVAC floor plans (`sample-floorplan-1.jpg`, `sample-floorplan-2.jpg`).
- `tests/test_api.py` — Automated API, validation, error-handling, sample, and caching unit tests.

## Quick Start

> **Note on Model Weights**: The `.pt` weight files are stored with **Git LFS**. Install [Git LFS](https://git-lfs.com/) and run `git lfs pull` after cloning if weights were not fetched automatically.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
YOLO_CONFIG_DIR="$PWD/.ultralytics" python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | Port used when running `python -m backend.server` |
| `FASTDUCT_CORS_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated allowed CORS origins |
| `YOLO_CONFIG_DIR` | `.ultralytics/` | Local Ultralytics runtime cache directory |

## API Endpoints

| Method & Path | Description |
|---|---|
| `GET /` | Serves the FastDuct Studio web UI |
| `GET /api/health` | Health status and loaded ensemble model/class metadata |
| `GET /api/classes` | Unified sorted component class catalog with display colors |
| `GET /api/samples` | Lists available real HVAC floor plan samples |
| `GET /api/sample-plan` | Returns synthetic blueprint PNG (or `?sample=<id>` for real JPEG samples) |
| `POST /api/detect` | Runs ensemble detection (`multipart/form-data`, JSON `image_base64`, or raw image bytes; params `conf`, `iou`, `imgsz`, `tiled`, `annotated`) |

## Running Tests

Install development/test dependencies (`httpx`) and run the `unittest` suite:

```powershell
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
