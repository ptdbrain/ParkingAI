"""Exercise public pretrained models and parking APIs against downloaded real media."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_annotations(path: Path) -> list[dict]:
    """Read upstream OpenALPR image, x/y/width/height and full-plate annotations."""
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 6:
            raise ValueError(f"Unexpected annotation format: {path.name}")
        x, y, width, height = map(int, parts[1:5])
        if width <= 0 or height <= 0:
            raise ValueError("Annotation box must have positive dimensions")
        rows.append({"bbox": [x, y, x + width, y + height], "text": parts[5]})
    return rows


def intersection_over_union(a: list[int], b: list[int]) -> float:
    """Measure box overlap without using OCR text to choose a detection."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def benchmark_images(pipeline, data_root: Path, output: Path) -> dict:
    """Report a diagnostic public sample score; never present it as a held-out Vietnam benchmark."""
    import cv2

    from app.metrics import levenshtein_distance
    from app.text import normalize_plate_text
    from app.visualization import draw_recognitions

    rows, image_times = [], []
    detected, end_to_end, crop_correct, chars, edits = 0, 0, 0, 0, 0
    image_paths = sorted(data_root.glob("*/*.jpg"))
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PARKING_DATABASE_PATH"] = str(output / "module-default.sqlite3")

    for image_path in image_paths:
        truths = load_annotations(image_path.with_suffix(".txt"))
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to decode downloaded image: {image_path}")
        result = pipeline.recognize(image)
        image_times.append(result.processing_ms)
        unused = set(range(len(result.plates)))
        for truth in truths:
            expected = normalize_plate_text(truth["text"])
            x1, y1, x2, y2 = truth["bbox"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(image.shape[1], x2), min(image.shape[0], y2)
            crop_result = pipeline.recognizer.recognize(image[y1:y2, x1:x2])
            crop_prediction = normalize_plate_text(crop_result.text)
            crop_correct += crop_prediction == expected
            chars += len(expected)
            edits += levenshtein_distance(expected, crop_prediction)
            candidate = max(
                unused, key=lambda i: intersection_over_union(result.plates[i].bbox, truth["bbox"]), default=None
            )
            overlap = (
                intersection_over_union(result.plates[candidate].bbox, truth["bbox"]) if candidate is not None else 0
            )
            match = result.plates[candidate] if overlap >= 0.5 else None
            if match is not None:
                unused.remove(candidate)
                detected += 1
                end_to_end += normalize_plate_text(match.text) == expected
            rows.append(
                {
                    "image": str(image_path.relative_to(ROOT)),
                    "group": image_path.parent.name,
                    "expected": expected,
                    "ground_truth_bbox": truth["bbox"],
                    "crop_ocr": crop_prediction,
                    "crop_confidence": crop_result.confidence,
                    "detection_iou": round(overlap, 4),
                    "prediction": match.to_dict()
                    if hasattr(match, "to_dict")
                    else (
                        {
                            "text": match.text,
                            "bbox": match.bbox,
                            "ocr_confidence": match.ocr_confidence,
                            "detection_confidence": match.detection_confidence,
                        }
                        if match
                        else None
                    ),
                }
            )
        cv2.imwrite(str(output / f"{image_path.parent.name}-{image_path.stem}.jpg"), draw_recognitions(image, result))
    count = len(rows)
    if not count:
        raise ValueError("No public annotations found; run scripts/fetch_public_assets.py first")
    return {
        "images": len(image_paths),
        "plates": count,
        "detected_at_iou_0_5": detected,
        "detection_recall": detected / count,
        "end_to_end_exact": end_to_end,
        "end_to_end_exact_recall": end_to_end / count,
        "ground_truth_crop_ocr_exact": crop_correct,
        "ground_truth_crop_ocr_accuracy": crop_correct / count,
        "crop_character_error_rate": edits / chars,
        "mean_pipeline_ms": mean(image_times),
        "max_pipeline_ms": max(image_times),
        "cases": rows,
        "scope": "Public smoke sample, potentially present in upstream training data; not Vietnam accuracy",
    }


def inspect_vehicle_video(pipeline, video: Path, output: Path, reference_case: dict) -> tuple[dict, object]:
    """Use a separate public vehicle detector to expose plate-visibility gaps on real traffic footage."""
    import cv2
    from ultralytics import YOLO

    detector = YOLO(str(ROOT / "models/public/yolo11n.pt"))
    from app.parking import ParkingStore

    occupancy_store = ParkingStore(output / "traffic-occupancy.sqlite3")
    occupancy_store.create_spot("TRAFFIC", "Traffic regression", (0, 0, 1920, 1080))
    classes = [i for i, name in detector.names.items() if name in {"car", "motorcycle", "bus", "truck"}]

    def vehicles(image):
        prediction = detector.predict(image, classes=classes, conf=0.25, device="cpu", verbose=False)[0]
        return prediction.boxes.xyxy.cpu().tolist()

    reference = cv2.imread(str(ROOT / reference_case["image"]))
    plate = reference_case["ground_truth_bbox"]
    cx, cy = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
    candidates = [b for b in vehicles(reference) if b[0] <= cx < b[2] and b[1] <= cy < b[3]]
    if not candidates:
        raise ValueError("Vehicle model could not localize the independently labelled reference vehicle")
    x1, y1, x2, y2 = map(int, min(candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
    crop = reference[max(0, y1) : min(reference.shape[0], y2), max(0, x1) : min(reference.shape[1], x2)]
    if not crop.size:
        raise ValueError("Vehicle model returned an empty crop")
    cv2.imwrite(str(output / "reference-vehicle.jpg"), crop)
    capture = cv2.VideoCapture(str(video))
    cases = []
    try:
        if not capture.isOpened():
            raise ValueError("Unable to decode the downloaded traffic video")
        for second in range(0, 60, 5):
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            if not ok:
                break
            boxes = vehicles(frame)
            recognition = pipeline.recognize(frame)
            observation = occupancy_store.observe(recognition)
            observed_status = observation["spots"][0]["status"]
            if recognition.vehicles and not recognition.plates:
                assert observed_status == "vehicle_present", observation
            for a, b, c, d in boxes:
                cv2.rectangle(frame, (int(a), int(b)), (int(c), int(d)), (60, 220, 100), 2)
            cv2.imwrite(str(output / f"traffic-{second:02d}s.jpg"), frame)
            cases.append(
                {
                    "second": second,
                    "vehicle_detections": len(boxes),
                    "plate_detections": len(recognition.plates),
                    "readable_plates": [p.text for p in recognition.plates if p.ocr_confidence >= 0.7],
                    "risk_of_false_empty": bool(boxes) and not recognition.plates,
                    "observed_status": observed_status,
                }
            )
    finally:
        capture.release()
    if not cases or not any(c["vehicle_detections"] for c in cases):
        raise ValueError("No usable traffic frames/vehicle detections")
    return {
        "sampled_frames": len(cases),
        "vehicle_present_without_detected_plate": sum(c["risk_of_false_empty"] for c in cases),
        "cases": cases,
        "occupancy_regression_passed": all(
            c["observed_status"] == "vehicle_present" for c in cases if c["risk_of_false_empty"]
        ),
        "scope": (
            "Unlabelled traffic diagnostics and no-plate occupancy regression; "
            "not occupancy accuracy or a real parking ROI"
        ),
    }, crop


def exercise_parking(provider, report: dict, output: Path, video: Path) -> dict:
    """Use real image inference through FastAPI; keep every state mutation in a disposable database."""
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.parking import ParkingStore
    from scripts.backup_db import backup

    candidates = [
        r
        for r in report["cases"]
        if r["prediction"]
        and r["prediction"]["text"] == r["expected"]
        and 7 <= len(r["expected"]) <= 10
        and r["prediction"]["ocr_confidence"] >= provider.settings.ocr_confidence
    ]
    if not candidates:
        raise ValueError("No reliably recognized labelled image available for the parking integration scenario")
    case = candidates[0]
    plate = case["expected"]
    store = ParkingStore(output / "parking.sqlite3")
    app = create_app(provider, store)
    headers = {"X-API-Key": provider.settings.api_key}
    result = {"fixture": case["image"], "expected_plate": plate}
    with TestClient(app, headers=headers) as client:

        def require(response, status=200):
            if response.status_code != status:
                raise AssertionError(f"Unexpected API response {response.status_code}: {response.text[:300]}")
            return response.json() if response.content else None

        for i, spot_id in enumerate(("REAL-A", "WRONG-B", "EXPIRED-C", "VIDEO-D")):
            require(
                client.post(
                    "/parking/spots",
                    json={
                        "spot_id": spot_id,
                        "name": spot_id,
                        "bbox": [i * 110, 0, i * 110 + 100, 100],
                        "hourly_rate": 10000,
                    },
                ),
                201,
            )
        today = datetime.now().date()
        for spot_id, registered_plate, start, end in [
            ("REAL-A", plate, today - timedelta(days=1), today + timedelta(days=30)),
            ("WRONG-B", "30A00000", today - timedelta(days=1), today + timedelta(days=30)),
            ("EXPIRED-C", plate, today - timedelta(days=60), today - timedelta(days=1)),
        ]:
            require(
                client.post(
                    "/parking/contracts",
                    json={
                        "spot_id": spot_id,
                        "contract_type": "rental",
                        "customer_name": "Public integration fixture",
                        "plate": registered_plate,
                        "vehicle_make": "Manually assigned test metadata",
                        "start_date": start.isoformat(),
                        "end_date": end.isoformat(),
                    },
                ),
                201,
            )
        for camera_id, spot_id in [
            ("real-a", "REAL-A"),
            ("wrong-b", "WRONG-B"),
            ("expired-c", "EXPIRED-C"),
            ("video-d", "VIDEO-D"),
        ]:
            require(
                client.post(
                    "/cameras",
                    json={
                        "camera_id": camera_id,
                        "name": camera_id,
                        "source_type": "file",
                        "source": video.name,
                        "regions": [{"spot_id": spot_id, "bbox": [0, 0, 1, 1]}],
                    },
                ),
                201,
            )
        image_bytes = (ROOT / case["image"]).read_bytes()

        def observe(camera_id):
            return require(
                client.post(
                    "/parking/observe",
                    params={"camera_id": camera_id},
                    content=image_bytes,
                    headers={**headers, "Content-Type": "application/octet-stream"},
                )
            )

        first = observe("real-a")
        assert first["spots"][0]["status"] == "occupied"
        observe("real-a")
        sessions = require(client.get("/parking/sessions"))
        assert len(sessions) == 1
        wrong = observe("wrong-b")
        assert wrong["alerts"][0]["type"] == "wrong_vehicle"
        expired = observe("expired-c")
        assert expired["alerts"][0]["type"] == "contract_expired"
        assert len(require(client.get("/parking/sessions"))) == 1
        started = datetime.fromisoformat(sessions[0]["started_at"])
        invoice = require(
            client.post(
                "/parking/spots/REAL-A/checkout", params={"ended_at": (started + timedelta(minutes=90)).isoformat()}
            )
        )
        assert invoice["amount"] == 20000
        require(client.post("/parking/payments", json={"session_id": invoice["id"]}), 201)
        require(client.post("/parking/payments", json={"session_id": invoice["id"]}), 400)
        assert require(client.get("/parking/reports/revenue"))["paid_amount"] == 20000
        result["real_image_to_billing"] = {
            "passed": True,
            "fee_for_90_minutes": invoice["amount"],
            "duplicate_payment_rejected": True,
        }
        require(client.post("/cameras/video-d/start"))
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            status = next(c for c in require(client.get("/cameras")) if c["camera_id"] == "video-d")
            if status["processed_frames"] >= 3:
                break
            if status["state"] == "error":
                raise AssertionError(status["last_error"])
            time.sleep(0.1)
        assert status["processed_frames"] >= 3, status
        snapshot = client.get("/cameras/video-d/snapshot")
        assert snapshot.status_code == 200 and snapshot.content.startswith(b"\xff\xd8")
        (output / "camera-preview.jpg").write_bytes(snapshot.content)
        stopped = require(client.post("/cameras/video-d/stop"))
        assert stopped["state"] == "stopped"
        assert len(require(client.get("/parking/sessions"))) == 1
        assert require(client.get("/parking/reports/revenue"))["paid_amount"] == 20000
        result["real_video_worker"] = {
            "passed": True,
            "processed_frames": status["processed_frames"],
            "last_frame_at": status["last_frame_at"],
            "revenue_unchanged": True,
        }
    backup(store.database_path, output / "verified-backup.sqlite3")
    restored = ParkingStore(output / "verified-backup.sqlite3")
    assert restored.revenue_report()["paid_amount"] == 20000
    result["backup_restore"] = {"passed": True, "paid_amount": 20000}
    return result


def exercise_camera_load(provider, video: Path, output: Path, camera_count: int, seconds: float) -> dict:
    """Measure local worker concurrency using a real video replayed through separate sources."""
    import psutil

    from app.cameras import CameraConfig, CameraRegion, CameraService
    from app.parking import ParkingStore

    store = ParkingStore(output / "camera-load.sqlite3")
    service = CameraService(store, provider, provider.settings)
    for i in range(camera_count):
        spot_id = f"LOAD-{i}"
        store.create_spot(spot_id, spot_id, (i * 110, 0, i * 110 + 100, 100))
        service.save(CameraConfig(f"load-{i}", f"Load {i}", "file", video.name, (CameraRegion(spot_id, (0, 0, 1, 1)),)))
    process = psutil.Process()
    rss_before = process.memory_info().rss
    started = time.monotonic()
    try:
        for i in range(camera_count):
            service.start(f"load-{i}")
        while time.monotonic() - started < seconds:
            if any(c["state"] == "error" for c in service.list()):
                raise AssertionError(service.list())
            time.sleep(0.1)
        statuses = service.list()
        elapsed = time.monotonic() - started
        rss_after = process.memory_info().rss
        assert all(c["processed_frames"] >= 3 for c in statuses), statuses
        assert store.list_sessions() == []
        assert store.revenue_report()["paid_amount"] == 0
    finally:
        service.shutdown()
    stopped = all(c["state"] == "stopped" for c in service.list())
    assert stopped
    return {
        "passed": True,
        "camera_count": camera_count,
        "elapsed_seconds": round(elapsed, 3),
        "frames_per_worker": [c["processed_frames"] for c in statuses],
        "aggregate_processed_fps": sum(c["processed_frames"] for c in statuses) / elapsed,
        "rss_before_mib": round(rss_before / 1024**2, 1),
        "rss_after_mib": round(rss_after / 1024**2, 1),
        "all_workers_stopped": stopped,
        "no_unassigned_vehicle_billing": True,
        "scope": "Concurrent local replay of the same public video; not distinct physical cameras or a soak test",
    }


def exercise_intelligence(settings, image, output: Path) -> dict:
    """Require real Re-ID and VLM results to persist through the public HTTP interface."""
    import cv2
    from fastapi.testclient import TestClient

    from app.main import PipelineProvider, create_app
    from app.parking import ParkingStore

    settings = replace(settings, enrichment_enabled=True)
    store = ParkingStore(output / "intelligence.sqlite3")
    application = create_app(PipelineProvider(settings), store)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    with TestClient(application, headers={"X-API-Key": settings.api_key}) as client:
        before = client.get("/parking/reports/revenue").json()
        response = client.post(
            "/parking/vehicles/analyze", content=encoded.tobytes(), headers={"Content-Type": "application/octet-stream"}
        )
        assert response.status_code == 200, response.text[:300]
        result = response.json()
        assert result["status"] == "complete", result
        assert not result["errors"] and result["attributes"]
        history = client.get("/parking/vehicles/insights")
        assert history.status_code == 200 and any(row["id"] == result["id"] for row in history.json())
        intelligence = application.state.intelligence
        submissions = [
            intelligence.submit(image, camera_id="repeat-test", spot_id="repeat-test", plate=None)
            for _ in range(30)
        ]
        assert sum(submissions) == 1, submissions
        deadline = time.monotonic() + settings.vlm_timeout + 10
        while intelligence.status()["processed"] < 1 and time.monotonic() < deadline:
            time.sleep(0.1)
        queue_status = intelligence.status()
        assert queue_status["processed"] == 1 and queue_status["failed"] == 0, queue_status
        assert not intelligence.submit(image, camera_id="repeat-test", spot_id="repeat-test", plate=None)
        assert len(client.get("/parking/vehicles/insights").json()) == 2
        assert client.get("/parking/reports/revenue").json() == before
    return {**result, "persisted_via_api": True, "revenue_unchanged": True,
            "repeated_submissions": 30, "enrichment_queue": intelligence.status()}


def exercise_reviewed_departure(provider, output: Path) -> dict:
    """A real vehicle photo followed by a controlled blank image must require operator confirmation."""
    import cv2
    import numpy as np
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.parking import ParkingStore

    store = ParkingStore(output / "reviewed-departure.sqlite3")
    store.create_spot("EXIT-A", "Exit test", (0, 0, 1900, 1100), hourly_rate=10000)
    store.assign_vehicle("EXIT-A", "AYO9034", "Public fixture")
    application = create_app(provider, store)
    with TestClient(application, headers={"X-API-Key": provider.settings.api_key}) as client:
        start = datetime.now().astimezone() - timedelta(hours=2)
        absence = start + timedelta(minutes=30)
        content = (ROOT / "datasets/public/openalpr/endtoend/br/AYO9034.jpg").read_bytes()
        headers = {"Content-Type": "application/octet-stream"}
        response = client.post("/parking/observe", params={"observed_at": start.isoformat()},
                               content=content, headers=headers)
        assert response.status_code == 200 and store.active_session("EXIT-A"), response.text[:300]
        ok, blank = cv2.imencode(".jpg", np.full((480, 640, 3), 255, np.uint8))
        assert ok
        response = client.post("/parking/observe", params={"observed_at": absence.isoformat()},
                               content=blank.tobytes(), headers=headers)
        assert response.status_code == 200 and response.json()["spots"][0]["status"] == "empty", response.text[:300]
        review = client.get("/parking/departures").json()[0]
        assert store.active_session("EXIT-A") is not None
        # Newer empty observations must not force a later billing cutoff after an explicit review.
        response = client.post(
            "/parking/observe", params={"observed_at": (absence + timedelta(minutes=10)).isoformat()},
            content=blank.tobytes(), headers=headers,
        )
        assert response.status_code == 200
        route = f"/parking/departures/{review['id']}/resolve"
        payload = {"action": "confirm", "reviewed_by": "Automated integration fixture", "note": "Controlled replay",
                   "confirmed": True}
        assert client.post(route, json=payload).status_code == 200
        assert client.post(route, json=payload).status_code == 409
        session = store.list_sessions()[0]
        assert store.active_session("EXIT-A") is None and session["amount"] == 10000
        assert store.revenue_report()["paid_amount"] == 0
    return {"passed": True, "scope": "Real photo plus controlled blank frame; not labelled footage of a departing car",
            "fee_for_30_minutes": session["amount"], "human_confirmation_required": True, "duplicate_rejected": True}


def main() -> None:
    import numpy as np

    from app.config import Settings
    from app.factory import create_pipeline
    from app.intelligence import VehicleReIdentifier

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vlm", action="store_true", help="Require a successful call to the real configured Ollama model"
    )
    parser.add_argument("--vlm-url", default="http://127.0.0.1:11435")
    parser.add_argument("--detector-image-size", type=int, default=640)
    parser.add_argument("--detector-weights", type=Path, default=ROOT / "models/public/license-plate-finetune-v1n.onnx")
    parser.add_argument("--camera-count", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--load-seconds", type=float, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/public_test/latest")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh --output directory to keep independent test runs isolated")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PARKING_DATABASE_PATH"] = str(output / "module-default.sqlite3")
    from app.main import PipelineProvider

    settings = replace(
        Settings.from_env(),
        detector_weights=args.detector_weights.resolve(),
        detector_image_size=args.detector_image_size,
        ocr_weights=ROOT / "models/public/cct_xs_v2_global.onnx",
        ocr_backend="cct-onnx",
        ocr_config=ROOT / "models/public/cct_xs_v2_global_plate_config.yaml",
        device="cpu",
        parking_database_path=output / "unused-default.sqlite3",
        api_key="public-test-only",
        enrichment_enabled=False,
        camera_media_root=ROOT / "videos/public",
        camera_confirmations=3,
        vlm_url=args.vlm_url,
        vlm_timeout=120,
    )
    report = {
        "scope": "Real downloaded models/media, disposable database; no production accuracy guarantee",
        "configuration": {
            "detector_weights": str(settings.detector_weights.relative_to(ROOT)),
            "detector_image_size": settings.detector_image_size,
            "ocr_backend": settings.ocr_backend,
        },
    }

    try:
        pipeline = create_pipeline(settings)
        provider = PipelineProvider(settings)
        provider._pipeline = pipeline
        report["images"] = benchmark_images(pipeline, ROOT / "datasets/public/openalpr/endtoend", output / "annotated")
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Public image benchmark:", {k: v for k, v in report["images"].items() if k != "cases"}, flush=True)
        report["parking"] = exercise_parking(
            provider, report["images"], output, ROOT / "videos/public/pexels-mike-bird-2103099-1080p.mp4"
        )
        report["reviewed_departure"] = exercise_reviewed_departure(provider, output)
        reference_case = next(c for c in report["images"]["cases"] if c["image"] == report["parking"]["fixture"])
        report["video_diagnostics"], image = inspect_vehicle_video(
            pipeline,
            ROOT / "videos/public/pexels-mike-bird-2103099-1080p.mp4",
            output,
            reference_case,
        )
        vector = VehicleReIdentifier(settings.reid_weights).embed(image)
        assert (
            vector.shape == (512,)
            and np.isfinite(vector).all()
            and math.isclose(float(np.linalg.norm(vector)), 1, abs_tol=0.001)
        )
        if args.load_seconds:
            if not 2 <= args.load_seconds <= 86400:
                parser.error("load-seconds must be between 2 and 86400")
            report["camera_load"] = exercise_camera_load(
                provider,
                ROOT / "videos/public/pexels-mike-bird-2103099-1080p.mp4",
                output,
                args.camera_count,
                args.load_seconds,
            )
        report["reid"] = {
            "passed": True,
            "dimensions": 512,
            "norm": float(np.linalg.norm(vector)),
            "scope": "Numerical model inference check; no labelled cross-camera identity accuracy measured",
        }
        report["vlm"] = exercise_intelligence(settings, image, output) if args.vlm else {"status": "not_requested"}
        report["passed"] = True
    except Exception as exc:
        report["passed"] = False
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
