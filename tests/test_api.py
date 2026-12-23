from __future__ import annotations

import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torchvision.ops import nms
from starlette.testclient import TestClient

from backend import detector, server
from backend.server import app


class FastDuctApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    @staticmethod
    def _tiny_png_bytes() -> bytes:
        img = Image.new("RGB", (64, 64), (245, 245, 245))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_root_serves_studio_html_without_model_selector(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("FastDuct Studio", resp.text)
        self.assertNotIn("model-select", resp.text)
        self.assertNotIn("Add .pt", resp.text)
        self.assertNotIn("image/tiff", resp.text)
        self.assertIn("Exports include visible items only.", resp.text)
        self.assertIn("export-summary-btn", resp.text)

    def test_health_and_ensemble_classes(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        engine = data["engine"]
        self.assertEqual(engine["model_count"], 3)
        self.assertEqual(set(engine["models"]), {"best.pt", "old.pt", "reducer.pt"})

        class_names = {c["name"] for c in engine["classes"]}
        for expected in ("duct", "bend", "reducer", "Damper", "Diffuser", "VAV"):
            self.assertIn(expected, class_names)

    def test_sample_plan_and_multipart_detect(self) -> None:
        sample_resp = self.client.get("/api/sample-plan")
        self.assertEqual(sample_resp.status_code, 200)
        self.assertEqual(sample_resp.headers["content-type"], "image/png")

        detect_resp = self.client.post(
            "/api/detect",
            files={"file": ("sample-plan.png", sample_resp.content, "image/png")},
            data={"conf": "0.15", "iou": "0.45", "tiled": "false", "annotated": "true"},
        )
        self.assertEqual(detect_resp.status_code, 200)
        payload = detect_resp.json()
        self.assertEqual(payload["image"]["width"], 1280)
        self.assertEqual(payload["image"]["height"], 860)
        self.assertEqual(payload["engine"]["model_count"], 3)
        self.assertIn("detections", payload)
        self.assertIn("annotated_image_base64", payload)
        self.assertGreater(len(payload["annotated_image_base64"]), 100)

    def test_json_base64_and_tiled_detect(self) -> None:
        img = Image.new("RGB", (900, 700), (245, 245, 245))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        resp = self.client.post(
            "/api/detect",
            json={
                "image_base64": b64,
                "filename": "blank-tiled.png",
                "conf": 0.25,
                "tiled": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertTrue(payload["params"]["tiled"])
        self.assertEqual(payload["image"]["width"], 900)
        self.assertEqual(payload["image"]["height"], 700)

    def test_real_samples_catalog_and_fetch(self) -> None:
        catalog_resp = self.client.get("/api/samples")
        self.assertEqual(catalog_resp.status_code, 200)
        samples = catalog_resp.json()["samples"]
        ids = {s["id"] for s in samples}
        self.assertIn("sample-floorplan-1.jpg", ids)
        self.assertIn("sample-floorplan-2.jpg", ids)

        sample_resp = self.client.get("/api/sample-plan?sample=sample-floorplan-1.jpg")
        self.assertEqual(sample_resp.status_code, 200)
        self.assertEqual(sample_resp.headers["content-type"], "image/jpeg")

        bad_sample_resp = self.client.get("/api/sample-plan?sample=../server.py")
        self.assertEqual(bad_sample_resp.status_code, 400)

    def test_invalid_uploads_return_400(self) -> None:
        empty_resp = self.client.post("/api/detect", content=b"")
        self.assertEqual(empty_resp.status_code, 400)

        bad_img_resp = self.client.post(
            "/api/detect",
            files={"file": ("broken.png", b"not-a-valid-image", "image/png")},
        )
        self.assertEqual(bad_img_resp.status_code, 400)

        no_file_resp = self.client.post(
            "/api/detect",
            data={"conf": "0.25"},
        )
        self.assertEqual(no_file_resp.status_code, 400)

        bad_b64_resp = self.client.post(
            "/api/detect",
            json={"image_base64": "!!!not-base64!!!"},
        )
        self.assertEqual(bad_b64_resp.status_code, 400)

    def test_invalid_inference_params_return_400(self) -> None:
        png_bytes = self._tiny_png_bytes()
        bad_queries = [
            "conf=abc",
            "conf=NaN",
            "conf=inf",
            "conf=-0.1",
            "conf=1.2",
            "iou=abc",
            "iou=nan",
            "iou=0.05",
            "imgsz=abc",
            "imgsz=100",
        ]
        for qs in bad_queries:
            resp = self.client.post(
                f"/api/detect?{qs}",
                content=png_bytes,
                headers={"content-type": "image/png"},
            )
            self.assertEqual(resp.status_code, 400, f"Expected 400 for query '{qs}', got {resp.status_code}")

    def test_oversized_payload_returns_413(self) -> None:
        with patch.object(server, "MAX_IMAGE_BYTES", 128):
            resp = self.client.post(
                "/api/detect",
                content=b"x" * 256,
                headers={"content-type": "application/octet-stream"},
            )
            self.assertEqual(resp.status_code, 413)

    def test_internal_500_does_not_leak_exception_details(self) -> None:
        png_bytes = self._tiny_png_bytes()
        with patch.object(server, "run_detection", side_effect=RuntimeError("internal_secret_trace")):
            resp = self.client.post(
                "/api/detect",
                content=png_bytes,
                headers={"content-type": "image/png"},
            )
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("internal_secret_trace", resp.text)

    def test_oversized_pixel_dimensions_return_400(self) -> None:
        png_bytes = self._tiny_png_bytes()
        with patch.object(detector, "MAX_IMAGE_PIXELS", 1000):
            resp = self.client.post(
                "/api/detect",
                content=png_bytes,
                headers={"content-type": "image/png"},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("40 megapixels", resp.text)

    def test_nms_merges_overlapping_same_class_and_keeps_distinct(self) -> None:
        boxes = torch.tensor(
            [
                [100.0, 100.0, 200.0, 200.0],
                [104.0, 102.0, 198.0, 198.0],
                [400.0, 400.0, 500.0, 500.0],
            ],
            dtype=torch.float32,
        )
        scores = torch.tensor([0.92, 0.78, 0.85], dtype=torch.float32)
        keep = nms(boxes, scores, iou_threshold=0.45).tolist()
        self.assertEqual(keep, [0, 2])

    def test_old_pt_uses_1024_non_tiled_override(self) -> None:
        png_bytes = self._tiny_png_bytes()
        calls: list[tuple[str, int, bool]] = []

        def fake_predict(*, model, source_name, pil_img, conf, iou, imgsz, tiled, **kwargs):
            calls.append((source_name, imgsz, tiled))
            return []

        with patch.object(detector, "_predict_single_model", side_effect=fake_predict):
            detector.run_detection(png_bytes, filename="test.png", imgsz=640, tiled=True)

        by_name = {name: (sz, t) for name, sz, t in calls}
        self.assertEqual(by_name["old.pt"], (1024, False))
        self.assertEqual(by_name["best.pt"], (640, True))
        self.assertEqual(by_name["reducer.pt"], (640, True))

    def test_metadata_cache_avoids_repeated_sha256_hashing(self) -> None:
        # Ensure models are loaded once, then subsequent metadata calls must not re-hash files.
        first = detector.get_ensemble_metadata()
        with patch.object(detector, "_file_sha256", side_effect=AssertionError("Unexpected re-hash")):
            second = detector.get_ensemble_metadata()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
