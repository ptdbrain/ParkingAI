"""Run dashboard DOM integration tests against a disposable local database."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="parking-dom-") as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        environment = {
            **os.environ,
            "PARKING_DATABASE_PATH": str(Path(directory) / "parking.sqlite3"),
            "PARKING_TEST_URL": f"http://127.0.0.1:{port}",
            "PARKING_API_KEY": "dashboard-dom-key",
            "PARKING_TEST_API_KEY": "dashboard-dom-key",
            "PARKING_ENABLE_DEMO": "true",
            "VEHICLE_ENRICHMENT_ENABLED": "false",
            "NODE_PATH": str(ROOT / "frontend" / "node_modules"),
            "OCR_REVIEW_ROOT": str(Path(directory) / "review-media"),
        }
        from PIL import Image, ImageDraw

        from app.domain import ANPRResult
        from app.ocr_review import OCRReviewStore
        from app.parking import ParkingStore
        from scripts.prepare_ocr_review import prepare_samples

        fixture = Image.new("RGB", (200, 100), "white")
        draw = ImageDraw.Draw(fixture)
        draw.text((5, 5), "30A12345", fill="black")
        draw.text((5, 55), "30A12345", fill="black")
        fixture.save(Path(directory) / "fixture.png")
        annotation_path = Path(directory) / "fixture.json"
        annotation_path.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": "fixture.png"}],
                    "categories": [{"id": 1, "name": "license_plate"}],
                    "annotations": [
                        {"image_id": 1, "category_id": 1, "bbox": box} for box in ([0, 0, 190, 45], [0, 50, 190, 45])
                    ],
                }
            )
        )
        fixture_store = ParkingStore(environment["PARKING_DATABASE_PATH"])
        review = OCRReviewStore(fixture_store, Path(environment["OCR_REVIEW_ROOT"]))
        review.import_samples(
            prepare_samples(annotation_path, review.media_root, dataset="synthetic-ui-fixture", split="test")
        )
        fixture_store.seed_demo_data()
        fixture_store.simulate_observation("A-01", observed_at=datetime.now(UTC) - timedelta(hours=1))
        fixture_store.observe(ANPRResult(2000, 1200, 0, [], []), spot_ids={"A-01"}, source_id="ui-fixture")
        import numpy as np

        from app.cameras import CameraConfig
        from app.domain import PersonDetection
        from app.safety import SafetyService

        safety = SafetyService(fixture_store, Path(environment["OCR_REVIEW_ROOT"]))
        safety.save_zone(
            {
                "zone_id": "synthetic-zone",
                "camera_id": "synthetic-camera",
                "name": "Synthetic zone",
                "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "rules": ["person_lane"],
                "enabled": True,
                "durations": {},
                "direction": None,
            }
        )
        for second in range(3):
            safety.evaluate(
                CameraConfig("synthetic-camera", "Synthetic", "webcam", "0", ()),
                {
                    "session_id": "synthetic-run",
                    "timestamp_seconds": second,
                    "tracks": [],
                    "image_width": 200,
                    "image_height": 100,
                },
                np.zeros((100, 200, 3), np.uint8),
                ANPRResult(200, 100, 1, [], [], [PersonDetection([20, 20, 60, 80], 0.9)]),
            )
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Test API failed to start")
                try:
                    with urllib.request.urlopen(environment["PARKING_TEST_URL"] + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Test API did not become ready")
            subprocess.run(["node", "tests/dashboard_dom.cjs"], cwd=ROOT, env=environment, check=True, timeout=30)
        finally:
            server.terminate()
            server.wait(timeout=5)


if __name__ == "__main__":
    main()
