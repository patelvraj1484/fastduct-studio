from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import math
import os
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any

import anyio
from PIL import Image, ImageDraw
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.detector import (
    PROJECT_ROOT,
    REGISTRY,
    get_ensemble_metadata,
    run_detection,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
SAMPLES_DIR = PROJECT_ROOT / "testing-img"
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MB

logger = logging.getLogger("fastduct.server")

REAL_SAMPLE_SPECS: list[dict[str, str]] = [
    {
        "id": "sample-floorplan-1.jpg",
        "label": "HVAC Plan 1",
        "description": "Multi-zone HVAC plan showcasing ducts, bends, reducers, dampers, VAVs, and diffusers",
    },
    {
        "id": "sample-floorplan-2.jpg",
        "label": "HVAC Plan 2",
        "description": "Commercial ductwork blueprint with reducers, bends, grills, dampers, and VAV terminals",
    },
]
REAL_SAMPLE_IDS = {item["id"] for item in REAL_SAMPLE_SPECS}


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_float_param(value: Any, name: str, min_val: float, max_val: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be a valid number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a valid number.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Parameter '{name}' must be a finite number.")
    if parsed < min_val or parsed > max_val:
        raise ValueError(f"Parameter '{name}' must be between {min_val} and {max_val}.")
    return parsed


def _parse_int_param(value: Any, name: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be an integer.") from exc
    if parsed < min_val or parsed > max_val:
        raise ValueError(f"Parameter '{name}' must be between {min_val} and {max_val}.")
    return parsed


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data using Python stdlib without external dependencies."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    if not message.is_multipart():
        return fields, files

    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name] = (Path(filename).name, payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")

    return fields, files


async def index_page(_request: Request) -> Response:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "Frontend assets not found."}, status_code=404)
    return FileResponse(index_path)


async def health_endpoint(_request: Request) -> JSONResponse:
    try:
        metadata = await anyio.to_thread.run_sync(get_ensemble_metadata)
        return JSONResponse({"status": "ok", "engine": metadata})
    except FileNotFoundError:
        return JSONResponse({"status": "error", "error": "Model weights not found."}, status_code=500)
    except Exception:
        logger.exception("Health check failed")
        return JSONResponse({"status": "error", "error": "Model engine unavailable."}, status_code=500)


async def classes_endpoint(_request: Request) -> JSONResponse:
    try:
        metadata = await anyio.to_thread.run_sync(get_ensemble_metadata)
        return JSONResponse(metadata)
    except Exception:
        logger.exception("Failed to load ensemble classes")
        return JSONResponse({"error": "Failed to load detection classes."}, status_code=500)


async def detect_endpoint(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "").lower()
    params = request.query_params

    try:
        image_bytes: bytes | None = None
        filename = Path(params.get("filename", "drawing.png") or "drawing.png").name or "drawing.png"
        conf = _parse_float_param(params.get("conf", 0.25), "conf", 0.05, 0.95)
        iou = _parse_float_param(params.get("iou", 0.45), "iou", 0.1, 0.95)
        imgsz = _parse_int_param(params.get("imgsz", 640), "imgsz", 320, 1920)
        tiled = _parse_bool(params.get("tiled"), False)
        include_annotated = _parse_bool(params.get("annotated"), False)

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_IMAGE_BYTES:
                    return JSONResponse(
                        {"error": "Image exceeds 50 MB upload limit."}, status_code=413
                    )
            except ValueError:
                pass

        buf = bytearray()
        async for chunk in request.stream():
            buf.extend(chunk)
            if len(buf) > MAX_IMAGE_BYTES:
                return JSONResponse(
                    {"error": "Image exceeds 50 MB upload limit."}, status_code=413
                )
        body = bytes(buf)

        if "multipart/form-data" in content_type:
            fields, files = _parse_multipart(
                request.headers.get("content-type", ""), body
            )
            file_entry = files.get("file") or files.get("image") or next(iter(files.values()), None)
            if file_entry is None:
                return JSONResponse(
                    {"error": "No image file field found in multipart upload."},
                    status_code=400,
                )
            raw_name, image_bytes = file_entry
            filename = Path(raw_name or filename).name or "drawing.png"
            if "conf" in fields:
                conf = _parse_float_param(fields["conf"], "conf", 0.05, 0.95)
            if "iou" in fields:
                iou = _parse_float_param(fields["iou"], "iou", 0.1, 0.95)
            if "imgsz" in fields:
                imgsz = _parse_int_param(fields["imgsz"], "imgsz", 320, 1920)
            tiled = _parse_bool(fields.get("tiled"), tiled)
            include_annotated = _parse_bool(fields.get("annotated"), include_annotated)
        elif "application/json" in content_type:
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object.")
            raw_b64 = data.get("image_base64", "")
            if not isinstance(raw_b64, str) or not raw_b64.strip():
                raise ValueError("Missing or empty 'image_base64' field.")
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            image_bytes = base64.b64decode(raw_b64.strip(), validate=True)
            filename = Path(str(data.get("filename", filename) or filename)).name or "drawing.png"
            if "conf" in data:
                conf = _parse_float_param(data["conf"], "conf", 0.05, 0.95)
            if "iou" in data:
                iou = _parse_float_param(data["iou"], "iou", 0.1, 0.95)
            if "imgsz" in data:
                imgsz = _parse_int_param(data["imgsz"], "imgsz", 320, 1920)
            tiled = _parse_bool(data.get("tiled"), tiled)
            include_annotated = _parse_bool(data.get("annotated"), include_annotated)
        else:
            image_bytes = body
            if "x-filename" in request.headers:
                filename = Path(request.headers["x-filename"]).name or "drawing.png"

        if not image_bytes:
            return JSONResponse({"error": "Empty image payload."}, status_code=400)

        result = await anyio.to_thread.run_sync(
            run_detection,
            image_bytes,
            filename,
            conf,
            iou,
            imgsz,
            tiled,
            include_annotated,
        )
        return JSONResponse(result)
    except FileNotFoundError:
        return JSONResponse({"error": "Required detection model weights were not found."}, status_code=404)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        return JSONResponse(
            {"error": f"Invalid image or inference parameter: {exc}"}, status_code=400
        )
    except Exception:
        logger.exception("Inference failed")
        return JSONResponse(
            {"error": "Inference failed due to an internal server error."}, status_code=500
        )


def _generate_sample_blueprint_png() -> bytes:
    """Create a synthetic architectural HVAC ceiling plan sample for quick UI verification."""
    w, h = 1280, 860
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    # Light drafting grid
    for gx in range(0, w, 40):
        draw.line([(gx, 0), (gx, h)], fill=(235, 240, 246), width=1)
    for gy in range(0, h, 40):
        draw.line([(0, gy), (w, gy)], fill=(235, 240, 246), width=1)

    # Room walls
    draw.rectangle([70, 70, 1210, 790], outline=(35, 42, 54), width=5)
    draw.line([(480, 70), (480, 520)], fill=(35, 42, 54), width=4)
    draw.line([(860, 280), (860, 790)], fill=(35, 42, 54), width=4)
    draw.line([(70, 520), (860, 520)], fill=(35, 42, 54), width=4)

    # Main supply duct trunk & reducer transition
    draw.rectangle([120, 220, 580, 270], outline=(24, 90, 180), width=3)
    draw.polygon([(580, 220), (650, 232), (650, 258), (580, 270)], outline=(24, 90, 180), width=3)
    draw.rectangle([650, 232, 1080, 258], outline=(24, 90, 180), width=3)

    # Branch bends & ducts
    draw.line([(290, 270), (290, 410)], fill=(24, 90, 180), width=3)
    draw.line([(310, 270), (310, 410)], fill=(24, 90, 180), width=3)
    draw.line([(740, 258), (740, 430)], fill=(24, 90, 180), width=3)
    draw.line([(756, 258), (756, 430)], fill=(24, 90, 180), width=3)

    # Return duct loop
    draw.rectangle([170, 610, 790, 650], outline=(180, 60, 40), width=3)

    # Diffusers (square with cross)
    for cx, cy in [(300, 430), (748, 445), (1050, 245), (1050, 610)]:
        draw.rectangle([cx - 24, cy - 24, cx + 24, cy + 24], outline=(20, 25, 35), width=2)
        draw.line([(cx - 24, cy - 24), (cx + 24, cy + 24)], fill=(20, 25, 35), width=2)
        draw.line([(cx + 24, cy - 24), (cx - 24, cy + 24)], fill=(20, 25, 35), width=2)

    # VAV box
    draw.rectangle([500, 208, 565, 282], fill=(225, 236, 252), outline=(24, 90, 180), width=3)
    draw.text((514, 238), "VAV-01", fill=(20, 30, 50))

    # Fire Damper at wall penetration
    draw.line([(480, 210), (480, 280)], fill=(200, 35, 35), width=5)
    draw.text((442, 190), "FD", fill=(180, 30, 30))

    # Thermostat
    draw.ellipse([440, 480, 466, 506], outline=(20, 130, 90), width=3)
    draw.text((448, 486), "T", fill=(20, 130, 90))

    # Title block
    draw.rectangle([890, 700, 1190, 775], outline=(35, 42, 54), width=2)
    draw.text((905, 712), "SAMPLE HVAC CEILING PLAN", fill=(25, 30, 40))
    draw.text((905, 734), "UPLOAD REAL CAD/MEP PLAN FOR TAKEOFF", fill=(90, 100, 115))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def samples_endpoint(_request: Request) -> JSONResponse:
    available: list[dict[str, str]] = []
    for spec in REAL_SAMPLE_SPECS:
        sample_path = SAMPLES_DIR / spec["id"]
        if sample_path.is_file():
            available.append(
                {
                    **spec,
                    "url": f"/api/sample-plan?sample={spec['id']}",
                }
            )
    return JSONResponse({"samples": available})


async def sample_plan_endpoint(request: Request) -> Response:
    sample_name = request.query_params.get("sample", "").strip()
    if sample_name and sample_name != "synthetic":
        safe_name = Path(sample_name).name
        if safe_name not in REAL_SAMPLE_IDS:
            return JSONResponse({"error": "Unknown sample drawing requested."}, status_code=400)
        sample_path = SAMPLES_DIR / safe_name
        if not sample_path.is_file():
            return JSONResponse({"error": "Sample drawing not found."}, status_code=404)
        return FileResponse(sample_path, media_type="image/jpeg")

    png_bytes = await anyio.to_thread.run_sync(_generate_sample_blueprint_png)
    return Response(content=png_bytes, media_type="image/png")


@contextlib.asynccontextmanager
async def lifespan(_app: Starlette):
    # Preload all ensemble YOLO models at startup so first upload responds fast
    try:
        await anyio.to_thread.run_sync(REGISTRY.get_all_models)
    except Exception:
        pass
    yield


routes = [
    Route("/", index_page, methods=["GET"]),
    Route("/api/health", health_endpoint, methods=["GET"]),
    Route("/api/classes", classes_endpoint, methods=["GET"]),
    Route("/api/detect", detect_endpoint, methods=["POST"]),
    Route("/api/samples", samples_endpoint, methods=["GET"]),
    Route("/api/sample-plan", sample_plan_endpoint, methods=["GET"]),
]

if FRONTEND_DIR.exists():
    routes.append(Mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static"))

_raw_cors = os.environ.get(
    "FASTDUCT_CORS_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000",
)
CORS_ORIGINS = [origin.strip() for origin in _raw_cors.split(",") if origin.strip()]

app = Starlette(routes=routes, lifespan=lifespan)
if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("backend.server:app", host="127.0.0.1", port=port, reload=False)
