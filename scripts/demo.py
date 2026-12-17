"""Demo script for the YOLOv8 Vision Inspector API."""

import argparse
import io
import json
from pathlib import Path
import sys

import httpx
import numpy as np
from PIL import Image


def build_synthetic_image(width: int = 640, height: int = 480) -> bytes:
    """Create a synthetic RGB PNG image in memory using NumPy and Pillow."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (30, 40, 55)
    # Add two bright rectangular regions to simulate foreground objects.
    canvas[80:380, 90:280] = (210, 180, 140)
    canvas[180:370, 320:560] = (120, 190, 230)

    buf = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def run_local(image_bytes: bytes, filename: str, conf: float) -> None:
    """Run the demo in-process via FastAPI TestClient."""
    from fastapi.testclient import TestClient

    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from app.main import app

    with TestClient(app) as client:
        health_resp = client.get("/health")
        health_resp.raise_for_status()
        print("GET /health ->")
        print(json.dumps(health_resp.json(), indent=2))

        detect_resp = client.post(
            "/detect",
            params={"conf": conf},
            files={"file": (filename, image_bytes, "image/png")},
        )
        detect_resp.raise_for_status()
        print("\nPOST /detect ->")
        print(json.dumps(detect_resp.json(), indent=2))


def run_remote(base_url: str, image_bytes: bytes, filename: str, conf: float) -> None:
    """Run the demo against a running HTTP server."""
    base = base_url.rstrip("/")
    with httpx.Client(timeout=30.0) as client:
        health_resp = client.get(f"{base}/health")
        health_resp.raise_for_status()
        print("GET /health ->")
        print(json.dumps(health_resp.json(), indent=2))

        detect_resp = client.post(
            f"{base}/detect",
            params={"conf": conf},
            files={"file": (filename, image_bytes, "image/png")},
        )
        detect_resp.raise_for_status()
        print("\nPOST /detect ->")
        print(json.dumps(detect_resp.json(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo client for YOLOv8 Vision Inspector API")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of running API server")
    parser.add_argument("--image", type=Path, default=None, help="Optional path to an image file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.0 - 1.0)")
    parser.add_argument("--local", action="store_true", help="Run in-process using FastAPI TestClient")
    args = parser.parse_args()

    if args.image is not None:
        image_bytes = args.image.read_bytes()
        filename = args.image.name
    else:
        image_bytes = build_synthetic_image()
        filename = "synthetic_inspection.png"

    if args.local:
        run_local(image_bytes, filename, args.conf)
    else:
        run_remote(args.url, image_bytes, filename, args.conf)


if __name__ == "__main__":
    main()
