"""Pydantic schemas for request validation and API responses."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (xyxy)."""

    x1: float = Field(..., ge=0, description="Left X coordinate in pixels")
    y1: float = Field(..., ge=0, description="Top Y coordinate in pixels")
    x2: float = Field(..., ge=0, description="Right X coordinate in pixels")
    y2: float = Field(..., ge=0, description="Bottom Y coordinate in pixels")


class Detection(BaseModel):
    """Single detected object with class label, confidence, and bounding box."""

    class_id: int = Field(..., ge=0, description="Numeric COCO/model class ID")
    class_name: str = Field(..., description="Human-readable class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    bbox: BoundingBox


class ImageInfo(BaseModel):
    """Metadata of the inspected image."""

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    format: str


class DetectResponse(BaseModel):
    """Response payload returned by POST /detect."""

    filename: str
    backend: str
    model: str
    inference_time_ms: float = Field(..., ge=0.0)
    image: ImageInfo
    count: int = Field(..., ge=0)
    detections: list[Detection]


class HealthResponse(BaseModel):
    """Response payload returned by GET /health."""

    status: str
    backend: str
    model: str
    ultralytics_available: bool
    version: str
