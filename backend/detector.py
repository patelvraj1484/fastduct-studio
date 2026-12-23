from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_CACHE_DIR = PROJECT_ROOT / ".ultralytics"
YOLO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CACHE_DIR))

import torch
from torchvision.ops import nms
from ultralytics import YOLO

from backend.merge import drop_contained_fragments, is_cut, stitch_fragments

DEFAULT_MAX_DET = 1000
MAX_IMAGE_PIXELS = 40_000_000

# Primary ensemble weights active in the background
ENSEMBLE_RELATIVE_PATHS = [
    "fastduct_model/weights/best.pt",
    "models/old.pt",
    "models/reducer.pt",
]

# Per-model inference overrides (old.pt was trained at 1024 and avoids tile duplicates/noise non-tiled)
MODEL_OVERRIDES: dict[str, dict[str, Any]] = {
    "old.pt": {"imgsz": 1024, "tiled": False},
}

# Curated high-contrast palette keyed by class name for CAD/MEP drawings
CLASS_COLORS: dict[str, str] = {
    "duct": "#0EA5E9",          # Electric Sky Blue
    "bend": "#F59E0B",          # Amber Gold
    "reducer": "#F43F5E",       # Signal Coral
    "Diffuser": "#10B981",      # Emerald
    "Round_Diffuser": "#14B8A6",
    "Slot_Diffuser": "#3B82F6",
    "Return_Grill": "#6366F1",
    "Exhaust_Grill": "#EC4899",
    "Damper": "#8B5CF6",
    "Fire_Damper": "#EF4444",
    "VAV": "#EAB308",
    "Thermostat": "#22C55E",
    "RCP1": "#A855F7",
    "txt": "#64748B",
    "3": "#94A3B8",
}

FALLBACK_PALETTE = [
    "#0EA5E9",
    "#F59E0B",
    "#F43F5E",
    "#10B981",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
    "#3B82F6",
    "#EAB308",
    "#6366F1",
]

# Display priority puts core ductwork first, then HVAC terminals/controls, then annotations
CLASS_PRIORITY: dict[str, int] = {
    "duct": 0,
    "bend": 1,
    "reducer": 2,
    "Damper": 3,
    "Fire_Damper": 4,
    "VAV": 5,
    "Diffuser": 6,
    "Round_Diffuser": 7,
    "Slot_Diffuser": 8,
    "Return_Grill": 9,
    "Exhaust_Grill": 10,
    "Thermostat": 11,
    "RCP1": 12,
    "txt": 90,
    "3": 91,
}


def color_for_class_name(class_name: str, fallback_index: int = 0) -> str:
    if class_name in CLASS_COLORS:
        return CLASS_COLORS[class_name]
    return FALLBACK_PALETTE[fallback_index % len(FALLBACK_PALETTE)]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def discover_ensemble_paths() -> list[Path]:
    """Return all unique active YOLO .pt weights used together in the background pipeline."""
    paths: list[Path] = []
    seen_paths: set[Path] = set()
    seen_hashes: set[str] = set()

    def _try_add(pt_path: Path) -> None:
        resolved = pt_path.resolve()
        if not resolved.is_file() or resolved in seen_paths:
            return
        digest = REGISTRY.get_cached_sha256(resolved)
        if digest in seen_hashes:
            return
        seen_paths.add(resolved)
        seen_hashes.add(digest)
        paths.append(resolved)

    for rel in ENSEMBLE_RELATIVE_PATHS:
        _try_add(PROJECT_ROOT / rel)

    # Also include any additional unique .pt files placed in models/
    models_dir = PROJECT_ROOT / "models"
    if models_dir.is_dir():
        for pt_path in sorted(models_dir.glob("*.pt")):
            _try_add(pt_path)

    if not paths:
        raise FileNotFoundError(
            "No YOLO .pt weight files found (expected fastduct_model/weights/best.pt, models/old.pt, models/reducer.pt)."
        )
    return paths


class EnsembleRegistry:
    """Thread-safe loader, metadata cache, and per-model inference lock store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._digest_lock = threading.Lock()
        self._models: dict[str, YOLO] = {}
        self._model_locks: dict[str, threading.Lock] = {}
        self._digest_cache: dict[Path, tuple[int, int, str]] = {}
        self._cached_signature: tuple[tuple[str, int, int], ...] | None = None
        self._cached_entries: list[tuple[str, YOLO, threading.Lock]] = []
        self._cached_metadata: dict[str, Any] | None = None

    def get_cached_sha256(self, resolved_path: Path) -> str:
        """Compute and cache a weight file SHA-256 keyed by file size and mtime_ns."""
        stat = resolved_path.stat()
        key_meta = (stat.st_size, stat.st_mtime_ns)
        with self._digest_lock:
            cached = self._digest_cache.get(resolved_path)
            if cached is not None and cached[0] == key_meta[0] and cached[1] == key_meta[1]:
                return cached[2]
        digest = _file_sha256(resolved_path)
        with self._digest_lock:
            self._digest_cache[resolved_path] = (key_meta[0], key_meta[1], digest)
        return digest

    def _refresh_cache_if_needed(self) -> tuple[list[tuple[str, YOLO, threading.Lock]], dict[str, Any]]:
        paths = discover_ensemble_paths()
        signature = tuple(
            (p.relative_to(PROJECT_ROOT).as_posix(), st.st_size, st.st_mtime_ns)
            for p in paths
            for st in (p.stat(),)
        )
        with self._lock:
            if (
                self._cached_signature == signature
                and self._cached_entries
                and self._cached_metadata is not None
            ):
                return self._cached_entries, self._cached_metadata

            entries: list[tuple[str, YOLO, threading.Lock]] = []
            for path in paths:
                rel_id = path.relative_to(PROJECT_ROOT).as_posix()
                model = self._models.get(rel_id)
                if model is None:
                    model = YOLO(str(path))
                    self._models[rel_id] = model
                infer_lock = self._model_locks.setdefault(rel_id, threading.Lock())
                entries.append((rel_id, model, infer_lock))

            class_map: dict[str, dict[str, Any]] = {}
            idx_counter = 0
            for rel_id, model, _infer_lock in entries:
                names = {int(k): str(v) for k, v in model.names.items()}
                for _cid, cname in sorted(names.items()):
                    if cname not in class_map:
                        class_map[cname] = {
                            "name": cname,
                            "color": color_for_class_name(cname, idx_counter),
                            "source_model": Path(rel_id).name,
                        }
                        idx_counter += 1

            ordered_classes = sorted(
                class_map.values(),
                key=lambda c: (CLASS_PRIORITY.get(c["name"], 50), c["name"].lower()),
            )
            metadata: dict[str, Any] = {
                "model_count": len(entries),
                "models": [Path(rel_id).name for rel_id, _, _ in entries],
                "classes": ordered_classes,
            }

            self._cached_signature = signature
            self._cached_entries = entries
            self._cached_metadata = metadata
            return entries, metadata

    def get_all_models(self) -> list[tuple[str, YOLO]]:
        entries, _metadata = self._refresh_cache_if_needed()
        return [(rel_id, model) for rel_id, model, _lock in entries]

    def get_models_and_metadata(self) -> tuple[list[tuple[str, YOLO, threading.Lock]], dict[str, Any]]:
        return self._refresh_cache_if_needed()


REGISTRY = EnsembleRegistry()


def get_ensemble_metadata() -> dict[str, Any]:
    """Return unified class catalog across all loaded background YOLO models."""
    _entries, metadata = REGISTRY.get_models_and_metadata()
    return metadata


def _extract_named_boxes(
    result: Any,
    names: dict[int, str],
    source_name: str,
) -> list[tuple[float, float, float, float, float, str, str]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    extracted: list[tuple[float, float, float, float, float, str, str]] = []
    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
        cname = names.get(int(cls_id), f"class_{int(cls_id)}")
        extracted.append(
            (float(x1), float(y1), float(x2), float(y2), float(conf), cname, source_name)
        )
    return extracted


def _predict_single_model(
    model: YOLO,
    source_name: str,
    pil_img: Image.Image,
    conf: float,
    iou: float,
    imgsz: int,
    tiled: bool,
    tile_size: int = 640,
    overlap: float = 0.25,
    max_det: int = DEFAULT_MAX_DET,
) -> list[tuple[float, float, float, float, float, str, str]]:
    names = {int(k): str(v) for k, v in model.names.items()}
    width, height = pil_img.size

    if not tiled or (width <= tile_size and height <= tile_size):
        res = model.predict(pil_img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, verbose=False)
        return _extract_named_boxes(res[0], names, source_name)

    stride = max(128, int(tile_size * (1.0 - overlap)))
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))

    ys = list(range(0, max(1, height - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))

    raw_boxes: list[tuple[float, float, float, float, float, str, str]] = []
    fragments: dict[str, list[tuple[tuple[float, float, float, float], float]]] = {}

    overview_res = model.predict(pil_img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, verbose=False)
    raw_boxes.extend(_extract_named_boxes(overview_res[0], names, source_name))

    for y0 in ys:
        for x0 in xs:
            x1 = min(width, x0 + tile_size)
            y1 = min(height, y0 + tile_size)
            crop = pil_img.crop((x0, y0, x1, y1))
            tile_res = model.predict(crop, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, verbose=False)
            for bx1, by1, bx2, by2, bconf, cname, src in _extract_named_boxes(
                tile_res[0], names, source_name
            ):
                box = (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)
                if is_cut(box, (x0, y0, x1, y1), width, height):
                    fragments.setdefault(cname, []).append((box, bconf))
                else:
                    raw_boxes.append((*box, bconf, cname, src))

    for cname, items in fragments.items():
        stitched = stitch_fragments(items)
        direct_same_class = [
            (bx1, by1, bx2, by2)
            for bx1, by1, bx2, by2, _bconf, bcname, _src in raw_boxes
            if bcname == cname
        ]
        for box, score in drop_contained_fragments(stitched, direct_same_class):
            raw_boxes.append((*box, score, cname, source_name))

    return raw_boxes


def _render_annotated_png_b64(
    pil_img: Image.Image,
    detections: list[dict[str, Any]],
) -> str:
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    line_w = max(2, min(6, int(round(max(pil_img.size) / 450))))

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color_hex = det["color"]
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)

        draw.rectangle([x1, y1, x2, y2], fill=(r, g, b, 38), outline=(r, g, b, 240), width=line_w)
        label = f"{det['class_name']} {int(round(det['confidence'] * 100))}%"
        text_bbox = draw.textbbox((x1, y1), label)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        ty = max(0.0, y1 - th - 6)
        draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=(r, g, b, 235))
        draw.text((x1 + 5, ty + 3), label, fill=(255, 255, 255, 255))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_detection(
    image_bytes: bytes,
    filename: str = "image.png",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    tiled: bool = False,
    include_annotated: bool = False,
) -> dict[str, Any]:
    """Run all background YOLO models on the image and merge detections via per-class NMS."""
    conf = max(0.05, min(0.95, float(conf)))
    iou = max(0.1, min(0.95, float(iou)))
    imgsz = max(320, min(1920, int(imgsz)))

    with Image.open(io.BytesIO(image_bytes)) as opened:
        if opened.width * opened.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image is larger than 40 megapixels.")
        pil_img = ImageOps.exif_transpose(opened).convert("RGB")

    width, height = pil_img.size
    entries, metadata = REGISTRY.get_models_and_metadata()
    color_lookup = {c["name"]: c["color"] for c in metadata["classes"]}

    t0 = time.perf_counter()
    raw_all: list[tuple[float, float, float, float, float, str, str]] = []
    for rel_id, model, infer_lock in entries:
        model_name = Path(rel_id).name
        override = MODEL_OVERRIDES.get(model_name, {})
        model_imgsz = int(override.get("imgsz", imgsz))
        model_tiled = bool(override.get("tiled", tiled))
        with infer_lock:
            raw_all.extend(
                _predict_single_model(
                    model=model,
                    source_name=model_name,
                    pil_img=pil_img,
                    conf=conf,
                    iou=iou,
                    imgsz=model_imgsz,
                    tiled=model_tiled,
                )
            )

    # Deduplicate overlapping boxes per class across tiles and ensemble models
    merged: list[tuple[float, float, float, float, float, str, str]] = []
    by_class: dict[str, list[tuple[float, float, float, float, float, str, str]]] = {}
    for item in raw_all:
        by_class.setdefault(item[5], []).append(item)

    for _cname, items in by_class.items():
        if len(items) == 1:
            merged.append(items[0])
            continue
        coords = torch.tensor([i[:4] for i in items], dtype=torch.float32)
        scores = torch.tensor([i[4] for i in items], dtype=torch.float32)
        keep = nms(coords, scores, iou).tolist()
        for idx in keep:
            merged.append(items[idx])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    img_area = max(1, width * height)
    merged.sort(key=lambda item: item[4], reverse=True)

    detections: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for idx, (x1, y1, x2, y2, score, cname, src_model) in enumerate(merged, start=1):
        cx1 = max(0.0, min(float(width), x1))
        cy1 = max(0.0, min(float(height), y1))
        cx2 = max(0.0, min(float(width), x2))
        cy2 = max(0.0, min(float(height), y2))
        bw = max(0.0, cx2 - cx1)
        bh = max(0.0, cy2 - cy1)
        counts[cname] = counts.get(cname, 0) + 1
        detections.append(
            {
                "id": idx,
                "class_name": cname,
                "color": color_lookup.get(cname, color_for_class_name(cname, idx)),
                "confidence": round(score, 4),
                "bbox": [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)],
                "width": round(bw, 1),
                "height": round(bh, 1),
                "area_pct": round((bw * bh / img_area) * 100.0, 3),
                "source_model": src_model,
            }
        )

    payload: dict[str, Any] = {
        "image": {
            "filename": filename,
            "width": width,
            "height": height,
        },
        "engine": metadata,
        "params": {
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "tiled": tiled,
        },
        "inference_ms": elapsed_ms,
        "total_detections": len(detections),
        "counts": counts,
        "detections": detections,
    }

    if include_annotated:
        payload["annotated_image_base64"] = _render_annotated_png_b64(pil_img, detections)

    return payload
