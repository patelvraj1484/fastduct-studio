# FastDuct Studio

Mechanical estimators spend hours manually counting ducts, bends, reducers, dampers, and diffusers across dense HVAC blueprints. **FastDuct Studio** runs three trained YOLO models sequentially in the background behind one browser workspace so you can drop a blueprint image, inspect overlapping components visually, filter classes, and export a clean component takeoff without touching model selectors or CLI flags.

---

## Demo

![Animated workflow showing blueprint upload, enabling high-resolution tiled detection, adjusting overlay opacity, isolating component classes, and zooming into an inspected diffuser](docs/images/workflow.gif)
*End-to-end FastDuct Studio workflow on a self-authored 1600×1100 synthetic HVAC CAD plan: upload, high-res tiled detection, overlay opacity adjustment, class filtering, and component inspection zoom.*

---

## Features & Interface Walkthrough

### 1. Upload & Canvas Workspace
Drop a **PNG**, **JPG**, **WEBP**, or **BMP** drawing, paste directly from your clipboard (`Ctrl+V`), or browse from disk. Server-side validation caps uploads at **50 MB** (streamed with early abort) and **40 megapixels** (`40,000,000` px) before decoding.

![FastDuct Studio initial upload screen with drag-and-drop viewport, confidence and IoU sliders, high-res tiled scan toggle, and class filter panel](docs/images/upload-screen.png)
*Initial workspace ready across 15 mechanical and blueprint classes before an image is loaded.*

### 2. Multi-Model Detection & Overlay Transparency
Three weights run automatically in sequence (`fastduct_model/best.pt`, `models/old.pt`, and `models/reducer.pt`) and merge into a single color-coded canvas. Adjust overlay opacity (`15%–100%`), toggle bounding boxes (`Space`) or labels (`L`), and scroll/drag to pan around tight mechanical rooms. Annotation classes (`txt` and `3`) are hidden by default via **Show txt/3** to keep mechanical counts clean.

![Detections overview on the self-authored 1600x1100 synthetic HVAC plan highlighting 46 mechanical components across ducts, bends, reducers, diffusers, and return grilles](docs/images/detections-overview.png)
*High-res tiled detection output showing 46 mechanical items (`duct`, `bend`, `reducer`, `Diffuser`, `Return_Grill`) while hiding 16 `txt` annotations by default.*

### 3. Class Filtering & Visible-Only Exports
Toggle individual classes, double-click a chip to isolate a single component type, or search the detection table by class or `#ID`. Every export button (**PNG**, **CSV**, **Summary**, and **JSON**) exports **visible items only**—and **PNG** export automatically disables when Overlays are toggled off.

![Class filter view isolating bend, reducer, and Return_Grill classes down to 9 visible components in both the viewport and table](docs/images/class-filter.png)
*Isolating `bend`, `reducer`, and `Return_Grill` narrows both the canvas overlays and exportable takeoff table to the 9 selected components.*

### 4. Component Inspection & Precision Hit-Testing
Click any table row or overlapping canvas box (hit-testing picks the smallest matching box first so diffusers inside large ducts remain clickable) to frame that fitting at zoom with corner reticles and a top-right HUD readout (`#ID • class • confidence • pixel size`).

![Zoomed-in view centered on component #16 Diffuser at 250% zoom with corner selection reticles and component metadata HUD](docs/images/zoomed-view.png)
*Clicking row `#16` zooms to 250% on the selected supply diffuser (`SD-1`), showing its corner reticles and `#16 Diffuser • 90% • 59×57 px` readout.*

---

## Quick Start

Requires **Python 3.12+** and **Git LFS**.

```bash
git lfs pull
python -m venv .venv
```

Activate your virtual environment and install the pinned dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  .\start.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  YOLO_CONFIG_DIR=.ultralytics python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
  ```

Open `http://127.0.0.1:8000` in your browser.

### Running Tests

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

CI (`.github/workflows/tests.yml`) runs the geometry/merge unit suite (`tests/test_merge.py`) on push and pull request using Python 3.12; running `discover -s tests -v` locally covers all 21 unit and API tests (including TIFF rejection, 50 MB upload cap, 40 MP image pixel cap, and sample endpoints).

---

## Benchmarks & Validation Data

### 1. `models/old.pt` Validation Metrics

`models/old.pt` (`22,604,970` bytes, `SHA256: 0772E4B6FC9552052AF8F5AC3FF170441C9840FC28E9509115649C758C911A07`) matches the prior Drive training run **`duct_200_trained/weights/best.pt`** by exact byte size (`22,604,970` bytes). Its final training epoch validation-set scores (all classes combined) were:

| Metric | Value | Scope / Caveat |
| --- | --- | --- |
| Precision | **0.967** | Final training epoch, validation split |
| Recall | **0.932** | Final training epoch, validation split |
| mAP50 | **0.966** | Final training epoch, validation split |
| mAP50-95 | **0.766** | Final training epoch, validation split |

> **Provenance note:** `models/old.pt` was matched by exact file size (`22,604,970` bytes), not verified by cryptographic hash on Drive, and these figures are single-model validation metrics rather than whole-app test-set accuracy. Evaluation datasets for `fastduct_model/best.pt` and `models/reducer.pt` are not available in this repository, so no precision, recall, or mAP numbers are published for those two weights.

### 2. Local Inference & Deduplication Benchmarks (CPU, `conf=0.25`, `iou=0.45`)

| Benchmark Case | Configuration | Detections | CPU Time | Notes |
| --- | --- | --- | --- | --- |
| Synthetic CAD Plan (`1600×1100`) | Baseline `640px` tiled unmerged | 54 non-`txt` | — | Border splits & tile duplicates |
| Synthetic CAD Plan (`1600×1100`) | Non-tiled (`old.pt` @ `1024px`, others @ `640px`) | 56 total | **1121.2 ms** | Fast full-sheet overview |
| Synthetic CAD Plan (`1600×1100`) | Fixed tiled + `merge.py` + `max_det=1000` | **46 non-`txt`** (`62` total) | **3493.2–4650.2 ms** | Visually verified cleaner border handling |
| Internal Plan 1 (`1648×1484`) | Baseline before fix (`tiled=False` / `tiled=True`) | 385 / 558 total | 2821.5 ms / 14781.4 ms | Pre-fix timing baseline |
| Internal Plan 1 (`1648×1484`) | Post-fix visual overlay audit | **595 → 539** items | — | Visually observed duplicate/false reduction |
| Internal Plan 2 (`1620×1362`) | Baseline before fix (`tiled=False` / `tiled=True`) | 324 / 426 total | 1052.5 ms / 14731.4 ms | Pre-fix timing baseline |
| Internal Plan 2 (`1620×1362`) | Post-fix visual overlay audit | **426 → 385** items | — | Visually observed duplicate/false reduction |
| CPU Batching (`tiled=True`) | `batch=1` vs `batch=4` vs `batch=8` | Identical outputs | **Kept `batch=1`** | Plan 1: `b1 10664–11130 ms`, `b4 7927–10556 ms`, `b8 13120 ms`; Plan 2: `b1 8483–8753 ms`, `b4 8962–9191 ms` |
| Automated Test Suite | `unittest discover -s tests -v` | **21/21 passing** | **5.17 s** | 13 API/detector tests + 8 tile-merge tests |

> **Honest reporting:** Because no held-out ground-truth test split across all three models was available, this project does **not** claim an overall percentage accuracy gain; detection reductions above reflect visual inspection of overlay deduplication rather than test-set mAP.

---

## Tiled-Mode Fix

### Why Tiled Mode Produced Duplicates Before
When scanning high-resolution drawings on a `640px` tile grid, components crossing tile boundaries were detected twice—once as full fittings in the whole-sheet overview pass and again as clipped fragments along tile edges—while dense blueprints also hit Ultralytics' default `max_det=300` cap.

The fix in [`backend/merge.py`](backend/merge.py) and [`backend/detector.py`](backend/detector.py):
- Raises `DEFAULT_MAX_DET` to `1000` (`max_det=1000`) for all predictions.
- Adds border-fragment stitching (`stitch_fragments`) and containment filtering (`drop_contained_fragments`) restricted via `is_cut(...)` to boxes touching a tile boundary, so legitimate nested equipment (such as a `Diffuser` inside a `duct`) is preserved while cut tile scraps are dropped.
- Pins `models/old.pt` in `MODEL_OVERRIDES` to `imgsz=1024, tiled=False` while `best.pt` and `reducer.pt` honor the caller's `imgsz` and `tiled` toggle.

![Side-by-side comparison on the self-authored 1600x1100 synthetic HVAC CAD plan comparing 54 unmerged tiled detections before the fix against 46 deduplicated components after the fix](docs/images/tiled-before-after.png)
*Self-authored 1600×1100 synthetic CAD blueprint: raw `640px` unmerged tiled detections (54 non-`txt` items, left) vs. updated multi-model pipeline with `old.pt` at `1024px` non-tiled + border-fragment merging (46 non-`txt` items, right).*

---

## Architecture & Detection Pipeline

### System Architecture

```mermaid
flowchart LR
    U["Browser UI<br/>(HTML5 Canvas + Vanilla JS)"] -->|"POST /api/detect<br/>PNG/JPG/WEBP/BMP <= 50 MB"| S["Starlette Server<br/>backend/server.py"]
    S -->|"Image <= 40 MP"| D["Sequential Engine<br/>backend/detector.py"]
    D --> M1["fastduct_model/best.pt"]
    D --> M2["models/old.pt"]
    D --> M3["models/reducer.pt"]
    M1 --> MG["Tile Merge & Per-Class NMS<br/>backend/merge.py"]
    M2 --> MG
    M3 --> MG
    MG -->|"JSON Detections + Timing"| U
    U --> E["Visible-Only Exports<br/>PNG / CSV / Summary / JSON"]
```

### Multi-Model Detection Pipeline

```mermaid
flowchart LR
    IN["Uploaded Drawing<br/>(RGB Image <= 40 MP)"] --> SEQ["Sequential Model Runner<br/>(batch=1 on CPU, max_det=1000)"]
    SEQ -->|"old.pt override<br/>1024px, non-tiled"| R1["Full-Sheet Predictions"]
    SEQ -->|"best.pt & reducer.pt<br/>640px, tiled optional"| R2["Overview + Overlapping 640px Tiles"]
    R2 -->|"is_cut border fragments"| ST["stitch_fragments &<br/>drop_contained_fragments"]
    R1 --> NMS["Cross-Model Per-Class NMS<br/>(IoU threshold)"]
    ST --> NMS
    NMS --> OUT["15 Classes Tagged & Ranked"]
```

### Supported Classes (15)
- **Ductwork & Fittings:** `duct`, `bend`, `reducer`
- **Air Distribution & Equipment:** `Damper`, `Fire_Damper`, `VAV`, `Diffuser`, `Round_Diffuser`, `Slot_Diffuser`, `Return_Grill`, `Exhaust_Grill`, `Thermostat`, `RCP1`
- **Drawing Annotations (hidden by default):** `txt`, `3`

---

## Limitations & Known Issues

- **Class confusion on grilles & diffusers:** Models can still confuse similar rectangular ceiling symbols (such as `Return_Grill` and `Diffuser`) depending on drafting style.
- **CPU latency:** Tiled multi-model inference runs sequentially (`batch=1`) per model and typically takes several seconds on CPU for large blueprints.
- **Image formats & vector PDFs:** Supported inputs are PNG, JPG, WEBP, and BMP up to 50 MB / 40 MP; TIFF files are rejected and vector PDF parsing is not implemented.
- **GPU batching untested:** Inference benchmarks were run on CPU only (`batch=1`); GPU batched throughput has not been measured.
- **Whole-app metrics:** Without a held-out labeled test set across all three models combined, quantitative end-to-end mAP / F1 cannot be reported.

---

## My Role & License

I built the end-to-end **FastDuct Studio** application—including the Starlette API and validation guardrails ([`backend/server.py`](backend/server.py)), multi-model execution, tile-fragment merging ([`backend/merge.py`](backend/merge.py)), interactive HTML5 Canvas frontend ([`frontend/`](frontend/)), automated test suite ([`tests/`](tests/)), and GitHub Actions CI—around the pre-trained YOLO weights (`fastduct_model/best.pt`, `models/old.pt`, `models/reducer.pt`).

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** to match its Ultralytics YOLO dependency. See [LICENSE](LICENSE) for full terms.
