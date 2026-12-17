# YOLOv8 Vision Inspector API

A production-ready Computer Vision REST microservice built with **FastAPI** and **Ultralytics YOLOv8** for automated object inspection and bounding-box detection. Designed with clean dependency injection, strict Pydantic v2 schemas, Docker containerization, and a deterministic CPU/CI-friendly mock backend fallback when GPU weights or `ultralytics` are unavailable.

## Features

- **RESTful Inference API**: `POST /detect` accepts image uploads (PNG, JPEG, WebP) and returns structured JSON detections (`class_id`, `class_name`, `confidence`, `bbox` in `xyxy` pixel coordinates) plus inference latency and image metadata.
- **Health & Readiness**: `GET /health` reports service status, active inference backend (`yolov8` or `mock`), loaded model name, and `ultralytics` availability.
- **Configurable Backend (`auto` | `yolo` | `mock`)**: Automatically uses `YOLOv8n` when `ultralytics` is installed, or falls back cleanly to a deterministic, image-aware mock detector for lightweight CPU-only CI pipelines.
- **Input Validation & Safety**: Enforces upload size limits (`413`), rejects empty or corrupted images (`400`), and validates `conf` / `iou` thresholds (`0.0`–`1.0`).
- **Container-Ready**: Multi-layer `Dockerfile` with `HEALTHCHECK` and non-root execution.

## Architecture

```mermaid
flowchart LR
    Client["Client / Edge Camera"] -->|"POST /detect (multipart image)"| API["FastAPI Service"]
    Client -->|"GET /health"| API
    API -->|"Validate size & decode RGB"| Pillow["Pillow / NumPy"]
    Pillow -->|"RGB Image + conf/iou"| Factory{"Detector Backend"}
    Factory -->|"DETECTOR_BACKEND=yolo / auto"| YOLO["YOLOv8n (Ultralytics)"]
    Factory -->|"DETECTOR_BACKEND=mock / CI fallback"| Mock["Deterministic Mock Detector"]
    YOLO -->|"Bounding Boxes + Scores"| Response["JSON DetectResponse"]
    Mock -->|"Bounding Boxes + Scores"| Response
    Response --> Client
```

## Project Structure

```text
yolov8-vision-inspector-api/
├── app/
│   ├── __init__.py
│   ├── config.py        # Environment-driven Settings
│   ├── detector.py      # YOLOv8Detector, MockDetector & factory
│   ├── main.py          # FastAPI app, /health & /detect endpoints
│   └── schemas.py       # Pydantic v2 request/response models
├── scripts/
│   └── demo.py          # CLI demo (remote HTTP or in-process)
├── tests/
│   ├── __init__.py
│   └── test_api.py      # Pytest suite with in-memory PNG generation
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the API server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### 2. Docker

```bash
docker build -t yolov8-vision-inspector-api .
docker run --rm -p 8000:8000 -e DETECTOR_BACKEND=auto yolov8-vision-inspector-api
```

### 3. Run the Demo Script

```bash
# In-process (no running server required)
python scripts/demo.py --local

# Against a running server or Docker container
python scripts/demo.py --url http://127.0.0.1:8000 --conf 0.30
```

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "backend": "yolov8",
  "model": "yolov8n.pt",
  "ultralytics_available": true,
  "version": "1.0.0"
}
```

### `POST /detect`

Query parameters:
- `conf` *(optional, float `0.0`–`1.0`)*: Override confidence threshold.
- `iou` *(optional, float `0.0`–`1.0`)*: Override IoU NMS threshold.

Example `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/detect?conf=0.25" \
  -F "file=@sample.png"
```

Example response:

```json
{
  "filename": "sample.png",
  "backend": "yolov8",
  "model": "yolov8n.pt",
  "inference_time_ms": 18.42,
  "image": {
    "width": 640,
    "height": 480,
    "format": "PNG"
  },
  "count": 2,
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.91,
      "bbox": {
        "x1": 76.8,
        "y1": 72.0,
        "x2": 288.0,
        "y2": 408.0
      }
    }
  ]
}
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `DETECTOR_BACKEND` | `auto` | `auto` (use YOLOv8 if available, else mock), `yolo`, or `mock` |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Path or weights identifier passed to `ultralytics.YOLO` |
| `CONFIDENCE_THRESHOLD` | `0.25` | Default minimum confidence score |
| `IOU_THRESHOLD` | `0.45` | Default NMS IoU threshold |
| `MAX_IMAGE_BYTES` | `10485760` | Maximum allowed upload size in bytes (10 MiB) |

## Testing

The test suite uses `FastAPI TestClient` and generates PNG images in memory with **Pillow** and **NumPy**—no external image fixtures or GPU required:

```bash
pytest -v
```
