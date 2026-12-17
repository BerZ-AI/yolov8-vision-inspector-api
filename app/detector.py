"""Object detection backends (YOLOv8 via ultralytics + deterministic CI mock)."""

from abc import ABC, abstractmethod
import importlib.util
import logging

import numpy as np
from PIL import Image

from app.config import Settings
from app.schemas import BoundingBox, Detection

logger = logging.getLogger(__name__)


def is_ultralytics_available() -> bool:
    """Return True if the ultralytics package can be imported."""
    return importlib.util.find_spec("ultralytics") is not None


class BaseDetector(ABC):
    """Abstract interface for object detection backends."""

    backend_name: str
    model_name: str

    @abstractmethod
    def detect(self, image: Image.Image, conf: float, iou: float) -> list[Detection]:
        """Run object detection on a PIL image and return normalized detections."""


class YOLOv8Detector(BaseDetector):
    """Production detector powered by Ultralytics YOLOv8."""

    backend_name = "yolov8"

    def __init__(self, model_path: str = "yolov8n.pt") -> None:
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model_name = model_path
        self._model = YOLO(model_path)

    def detect(self, image: Image.Image, conf: float, iou: float) -> list[Detection]:
        results = self._model.predict(source=image, conf=conf, iou=iou, verbose=False)
        detections: list[Detection] = []

        for result in results:
            names = result.names or {}
            boxes = result.boxes
            if boxes is None:
                continue

            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist()
            cls_list = boxes.cls.tolist()

            for coords, score, cls_idx in zip(xyxy_list, conf_list, cls_list):
                class_id = int(cls_idx)
                class_name = str(names.get(class_id, f"class_{class_id}"))
                x1, y1, x2, y2 = (round(float(v), 2) for v in coords)
                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=round(float(score), 4),
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    )
                )

        return detections


class MockDetector(BaseDetector):
    """Deterministic image-aware mock detector for CPU-only CI environments."""

    backend_name = "mock"

    _CANDIDATES = (
        (0, "person", 0.91, (0.12, 0.15, 0.45, 0.85)),
        (63, "laptop", 0.84, (0.48, 0.40, 0.88, 0.78)),
        (41, "cup", 0.42, (0.72, 0.55, 0.86, 0.74)),
    )

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        self.model_name = f"{model_name} (mock)"

    def detect(self, image: Image.Image, conf: float, iou: float) -> list[Detection]:
        del iou  # Unused in deterministic mock backend
        width, height = image.size
        # Compute mean luminance so the image is genuinely inspected.
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        luminance_factor = float(arr.mean()) / 255.0
        score_offset = round((luminance_factor - 0.5) * 0.04, 4)

        detections: list[Detection] = []
        for class_id, class_name, base_score, (rx1, ry1, rx2, ry2) in self._CANDIDATES:
            score = round(min(0.99, max(0.01, base_score + score_offset)), 4)
            if score < conf:
                continue
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=score,
                    bbox=BoundingBox(
                        x1=round(rx1 * width, 2),
                        y1=round(ry1 * height, 2),
                        x2=round(rx2 * width, 2),
                        y2=round(ry2 * height, 2),
                    ),
                )
            )
        return detections


def create_detector(settings: Settings) -> BaseDetector:
    """Instantiate the configured detector backend with safe auto-fallback."""
    backend = settings.backend

    if backend == "mock":
        return MockDetector(model_name=settings.model_path)

    if backend == "yolo":
        if not is_ultralytics_available():
            raise RuntimeError("DETECTOR_BACKEND=yolo requested, but ultralytics is not installed.")
        return YOLOv8Detector(model_path=settings.model_path)

    if backend == "auto":
        if is_ultralytics_available():
            try:
                return YOLOv8Detector(model_path=settings.model_path)
            except Exception as exc:  # pragma: no cover - defensive fallback
                logger.warning("Failed to load YOLOv8 model (%s); falling back to mock.", exc)
        return MockDetector(model_name=settings.model_path)

    raise ValueError(f"Unsupported DETECTOR_BACKEND: {backend!r}. Expected 'auto', 'yolo', or 'mock'.")
