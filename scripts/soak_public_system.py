"""Replay real video with real models, injected read failures and service restarts in an isolated database."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import cv2
    import psutil

    from app.cameras import CameraConfig, CameraRegion, CameraService
    from app.config import Settings
    from app.parking import ParkingStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=3600)
    parser.add_argument("--cameras", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--fault-interval", type=float, default=45)
    parser.add_argument("--restart-interval", type=float, default=180)
    parser.add_argument("--max-rss-mib", type=float, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not all(math.isfinite(v) for v in (args.duration, args.fault_interval, args.restart_interval, args.max_rss_mib))
            or not 10 <= args.duration <= 86400 or min(args.fault_interval, args.restart_interval) < 5
            or not 0 < args.max_rss_mib < float("inf")):
        parser.error("duration must be 10..86400 seconds; fault/restart intervals must be at least five seconds")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PARKING_DATABASE_PATH"] = str(output / "module-default.sqlite3")
    from app.main import PipelineProvider

    settings = replace(
        Settings.from_env(), detector_weights=ROOT / "models/public/license-plate-finetune-v1n.onnx",
        ocr_backend="cct-onnx", ocr_weights=ROOT / "models/public/cct_xs_v2_global.onnx",
        ocr_config=ROOT / "models/public/cct_xs_v2_global_plate_config.yaml",
        vehicle_weights=ROOT / "models/public/yolo11n.pt", device="cpu", enrichment_enabled=False,
        camera_media_root=ROOT / "videos/public", camera_interval=0.5,
    )
    provider = PipelineProvider(settings)
    provider.get()
    store = ParkingStore(output / "soak.sqlite3")
    video = settings.camera_media_root / "pexels-mike-bird-2103099-1080p.mp4"
    faults, samples, events = [], [], []
    fault_lock = threading.Lock()

    class LoopingCapture:
        def __init__(self, config):
            self.camera_id = config.camera_id
            self.capture = cv2.VideoCapture(str(video))
            self.started = time.monotonic()

        def isOpened(self):
            return self.capture.isOpened()

        def get(self, prop):
            return self.capture.get(prop)

        def read(self):
            if time.monotonic() - self.started >= args.fault_interval:
                with fault_lock:
                    faults.append({"camera": self.camera_id, "elapsed": round(time.monotonic() - started, 2)})
                return False, None
            ok, frame = self.capture.read()
            if not ok:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.capture.read()
            return ok, frame

        def release(self):
            self.capture.release()

    def new_service():
        return CameraService(store, provider, settings, capture_factory=LoopingCapture)

    service = new_service()
    for i in range(args.cameras):
        spot = f"SOAK-{i}"
        store.create_spot(spot, spot, (i * 110, 0, i * 110 + 100, 100))
        service.save(CameraConfig(
            f"soak-{i}", spot, "file", video.name, (CameraRegion(spot, (0, 0, 1, 1)),), autostart=True,
        ))
    # Start a session from a labelled real image, then verify video faults never close or duplicate it.
    store.assign_vehicle("SOAK-0", "AYO9034", "Public test fixture")
    image = cv2.imread(str(ROOT / "datasets/public/openalpr/endtoend/br/AYO9034.jpg"))
    service.observe_upload(service.registry.get("soak-0"), provider.recognize(image))
    session = store.active_session("SOAK-0")
    if session is None:
        raise AssertionError("Real-image session setup failed")
    process = psutil.Process()
    started = time.monotonic()
    last_sample, last_restart = float("-inf"), started
    frame_totals = {f"soak-{i}": 0 for i in range(args.cameras)}
    previous_frames = dict(frame_totals)
    last_activity = dict.fromkeys(frame_totals, started)
    report = {
        "scope": "Local video replay; injected decoder failure and service recreation, not physical RTSP/power loss",
        "duration_requested": args.duration, "cameras": args.cameras,
        "rss_limit_mib": args.max_rss_mib,
        "enrichment_enabled": False, "started_at": time.time(), "passed": False,
    }

    def accumulate(statuses):
        for status in statuses:
            camera = status["camera_id"]
            current = status["processed_frames"]
            if current != previous_frames[camera]:
                last_activity[camera] = time.monotonic()
            frame_totals[camera] += max(0, current - previous_frames[camera])
            previous_frames[camera] = current

    try:
        service.startup()
        while time.monotonic() - started < args.duration:
            now = time.monotonic()
            statuses = service.list()
            accumulate(statuses)
            if any(now - last_activity[camera] > 30 for camera in last_activity):
                raise AssertionError("A camera made no progress for thirty seconds")
            if process.memory_info().rss / 1024**2 > args.max_rss_mib:
                raise AssertionError("Process exceeded the configured RSS budget")
            if any(status["state"] == "error" for status in statuses):
                raise AssertionError(statuses)
            active = store.active_session("SOAK-0")
            if len(store.list_sessions()) != 1 or active is None or active["id"] != session["id"]:
                raise AssertionError("An open session was lost, closed or duplicated")
            if store.revenue_report()["paid_amount"] != 0:
                raise AssertionError("Replay unexpectedly changed paid revenue")
            for status in statuses:
                if status["state"] == "ended":
                    spot = next(s for s in store.dashboard_spots() if s["spot_id"] == status["regions"][0]["spot_id"])
                    assert spot["status"] == "unknown"
                    service.start(status["camera_id"])
                    previous_frames[status["camera_id"]] = 0
                    last_activity[status["camera_id"]] = time.monotonic()
            if now - last_restart >= args.restart_interval:
                service.shutdown()
                accumulate(service.list())
                assert all(s["status"] == "unknown" for s in store.dashboard_spots())
                service = new_service()
                service.startup()
                previous_frames = dict.fromkeys(previous_frames, 0)
                last_activity = dict.fromkeys(last_activity, time.monotonic())
                events.append({"service_restart_at": round(now - started, 2)})
                last_restart = now
            if now - last_sample >= 30:
                samples.append({
                    "elapsed": round(now - started, 2), "rss_mib": round(process.memory_info().rss / 1024**2, 1),
                    "threads": process.num_threads(), "frames": dict(frame_totals), "faults": len(faults),
                })
                print(json.dumps(samples[-1]), flush=True)
                (output / "progress.json").write_text(json.dumps(samples[-1], indent=2) + "\n")
                last_sample = now
            time.sleep(0.25)
        report["passed"] = all(total >= 3 for total in frame_totals.values())
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        service.shutdown()
        accumulate(service.list())
        provider.close()
        active = store.active_session("SOAK-0")
        report.update({
            "elapsed_seconds": round(time.monotonic() - started, 2), "frames": frame_totals,
            "samples": samples, "faults": faults, "events": events,
            "rss_final_mib": round(process.memory_info().rss / 1024**2, 1),
            "all_workers_stopped": all(s["state"] == "stopped" for s in service.list()),
            "session_preserved": active is not None and active["id"] == session["id"],
            "session_count": len(store.list_sessions()), "paid_amount": store.revenue_report()["paid_amount"],
        })
        report["passed"] = bool(
            report["passed"] and report["session_preserved"] and report["all_workers_stopped"]
            and report["session_count"] == 1 and report["paid_amount"] == 0
        )
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {output / 'results.json'}", flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
