"""FastAPI application entrypoint for the YOLOv8 Vision Inspector API."""

from contextlib import asynccontextmanager
import io
import time

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from PIL import Image, UnidentifiedImageError

from app.config import Settings, get_settings
from app.detector import BaseDetector, create_detector, is_ultralytics_available
from app.schemas import DetectResponse, HealthResponse, ImageInfo


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize detector and settings on application startup."""
    settings = get_settings()
    app.state.settings = settings
    app.state.detector = create_detector(settings)
    yield


def create_app() -> FastAPI:
    """Application factory for testing and production serving."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        description="REST microservice for real-time object inspection and detection using YOLOv8.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        """Return service health, active inference backend, and model metadata."""
        detector: BaseDetector = request.app.state.detector
        cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            backend=detector.backend_name,
            model=detector.model_name,
            ultralytics_available=is_ultralytics_available(),
            version=cfg.app_version,
        )

    @application.post("/detect", response_model=DetectResponse, tags=["Inference"])
    async def detect(
        request: Request,
        file: UploadFile = File(..., description="Image file (PNG, JPEG, WebP, etc.)"),
        conf: float | None = Query(default=None, ge=0.0, le=1.0, description="Confidence threshold override"),
        iou: float | None = Query(default=None, ge=0.0, le=1.0, description="IoU NMS threshold override"),
    ) -> DetectResponse:
        """Run object detection on an uploaded image and return bounding boxes."""
        cfg: Settings = request.app.state.settings
        detector: BaseDetector = request.app.state.detector

        payload = await file.read()
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )
        if len(payload) > cfg.max_image_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image exceeds maximum allowed size of {cfg.max_image_bytes} bytes.",
            )

        try:
            with Image.open(io.BytesIO(payload)) as img:
                img_format = (img.format or "UNKNOWN").upper()
                rgb_image = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or corrupted image file.",
            ) from exc

        effective_conf = cfg.confidence_threshold if conf is None else conf
        effective_iou = cfg.iou_threshold if iou is None else iou

        start = time.perf_counter()
        detections = detector.detect(rgb_image, conf=effective_conf, iou=effective_iou)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        width, height = rgb_image.size
        return DetectResponse(
            filename=file.filename or "upload",
            backend=detector.backend_name,
            model=detector.model_name,
            inference_time_ms=elapsed_ms,
            image=ImageInfo(width=width, height=height, format=img_format),
            count=len(detections),
            detections=detections,
        )

    return application


app = create_app()
