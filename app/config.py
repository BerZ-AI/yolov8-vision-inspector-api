"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Vision Inspector microservice."""

    app_title: str = "YOLOv8 Vision Inspector API"
    app_version: str = "1.0.0"
    backend: str = os.getenv("DETECTOR_BACKEND", "auto").lower()
    model_path: str = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    iou_threshold: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    max_image_bytes: int = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))


def get_settings() -> Settings:
    """Return a Settings instance reflecting current environment variables."""
    return Settings(
        backend=os.getenv("DETECTOR_BACKEND", "auto").lower(),
        model_path=os.getenv("YOLO_MODEL_PATH", "yolov8n.pt"),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.25")),
        iou_threshold=float(os.getenv("IOU_THRESHOLD", "0.45")),
        max_image_bytes=int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024))),
    )
