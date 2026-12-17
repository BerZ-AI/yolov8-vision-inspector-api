"""API and detector tests using FastAPI TestClient and in-memory Pillow/NumPy PNGs."""

import io
import sys
from types import ModuleType, SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.detector import YOLOv8Detector
from app.main import create_app


def make_png_bytes(width: int = 320, height: int = 240, fill: tuple[int, int, int] = (128, 128, 128)) -> bytes:
    """Generate an in-memory PNG image using NumPy and Pillow."""
    arr = np.full((height, width, 3), fill, dtype=np.uint8)
    arr[40:180, 60:220] = (230, 210, 170)
    buffer = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    with TestClient(create_app()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["backend"] == "mock"
    assert "model" in payload
    assert isinstance(payload["ultralytics_available"], bool)
    assert payload["version"] == "1.0.0"


def test_detect_valid_png_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    png_bytes = make_png_bytes(width=400, height=300)

    with TestClient(create_app()) as client:
        response = client.post(
            "/detect",
            files={"file": ("inspection.png", png_bytes, "image/png")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "inspection.png"
    assert data["backend"] == "mock"
    assert data["image"] == {"width": 400, "height": 300, "format": "PNG"}
    assert data["count"] == len(data["detections"])
    assert data["count"] >= 1

    for det in data["detections"]:
        assert 0.0 <= det["confidence"] <= 1.0
        assert isinstance(det["class_name"], str) and det["class_name"]
        bbox = det["bbox"]
        assert 0.0 <= bbox["x1"] < bbox["x2"] <= 400.0
        assert 0.0 <= bbox["y1"] < bbox["y2"] <= 300.0


def test_detect_confidence_threshold_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    png_bytes = make_png_bytes()

    with TestClient(create_app()) as client:
        low_conf = client.post(
            "/detect",
            params={"conf": 0.20},
            files={"file": ("frame.png", png_bytes, "image/png")},
        ).json()
        high_conf = client.post(
            "/detect",
            params={"conf": 0.88},
            files={"file": ("frame.png", png_bytes, "image/png")},
        ).json()

    assert low_conf["count"] > high_conf["count"]
    assert all(d["confidence"] >= 0.88 for d in high_conf["detections"])


def test_detect_invalid_image_returns_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    with TestClient(create_app()) as client:
        response = client.post(
            "/detect",
            files={"file": ("not_an_image.png", b"corrupted-bytes", "image/png")},
        )

    assert response.status_code == 400
    assert "Invalid" in response.json()["detail"]


def test_detect_empty_file_returns_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    with TestClient(create_app()) as client:
        response = client.post(
            "/detect",
            files={"file": ("empty.png", b"", "image/png")},
        )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_detect_oversized_file_returns_413(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_BACKEND", "mock")
    monkeypatch.setenv("MAX_IMAGE_BYTES", "128")
    png_bytes = make_png_bytes()
    assert len(png_bytes) > 128

    with TestClient(create_app()) as client:
        response = client.post(
            "/detect",
            files={"file": ("large.png", png_bytes, "image/png")},
        )

    assert response.status_code == 413


def test_yolov8_detector_parses_ultralytics_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify YOLOv8Detector result parsing using a lightweight stubbed ultralytics module."""

    class FakeTensor:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def predict(self, source, conf: float, iou: float, verbose: bool):
            assert isinstance(source, Image.Image)
            assert conf == 0.3
            assert iou == 0.5
            assert verbose is False
            boxes = SimpleNamespace(
                xyxy=FakeTensor([[10.123, 20.456, 110.789, 220.0]]),
                conf=FakeTensor([0.93456]),
                cls=FakeTensor([2.0]),
            )
            return [SimpleNamespace(names={2: "car"}, boxes=boxes)]

    fake_module = ModuleType("ultralytics")
    fake_module.YOLO = FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    detector = YOLOv8Detector(model_path="yolov8n.pt")
    img = Image.open(io.BytesIO(make_png_bytes()))
    detections = detector.detect(img, conf=0.3, iou=0.5)

    assert len(detections) == 1
    det = detections[0]
    assert det.class_id == 2
    assert det.class_name == "car"
    assert det.confidence == 0.9346
    assert det.bbox.x1 == 10.12
    assert det.bbox.y1 == 20.46
    assert det.bbox.x2 == 110.79
    assert det.bbox.y2 == 220.0
