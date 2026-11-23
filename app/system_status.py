"""Read-only process and camera health without probing external model services."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime

import psutil


class SystemMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.started = time.monotonic()
        self.lock = threading.Lock()

    def snapshot(self, provider, cameras, intelligence, store) -> dict:
        with self.lock:
            cpu = self.process.cpu_percent()
            rss = self.process.memory_info().rss / 1024**2
            threads = self.process.num_threads()
        settings = provider.settings
        now = datetime.now(UTC)
        warnings, statuses = [], []
        try:
            with store._connect() as connection:
                connection.execute("SELECT 1").fetchone()
            configured_cameras = cameras.list()
            analyses = intelligence.list(limit=1)
            database_ready = True
        except Exception:
            database_ready = False
            configured_cameras, analyses = [], []
            warnings.append("Database unavailable")
        for camera in configured_cameras:
            age = (
                max(0, (now - datetime.fromisoformat(camera["last_frame_at"])).total_seconds())
                if camera["last_frame_at"]
                else None
            )
            stale = camera["state"] == "running" and (age is None or age > max(15, settings.camera_interval * 5))
            if stale or camera["state"] in {"error", "reconnecting"}:
                warnings.append(f"Camera {camera['camera_id']}: {'stale frames' if stale else camera['state']}")
            if camera.get("archive_errors"):
                warnings.append(f"Camera {camera['camera_id']}: tracking history has write gaps")
            statuses.append(
                {key: camera[key] for key in ("camera_id", "name", "state", "processed_frames", "last_error")}
                | {"frame_age_seconds": round(age, 2) if age is not None else None, "stale": stale}
            )
        pipeline = provider._pipeline
        vehicle_available = bool(settings.vehicle_weights and settings.vehicle_weights.is_file())
        vehicle_error = bool(pipeline and getattr(pipeline, "_vehicle_error_reported", False))
        if not vehicle_available or vehicle_error:
            warnings.append("Vehicle presence unavailable; empty spots cannot be confirmed")
        queue = intelligence.status()
        if queue["queued"] >= 16:
            warnings.append("Vehicle enrichment queue full")
        latest = analyses[0] if analyses else None
        if settings.enrichment_enabled and latest and latest["errors"]:
            warnings.append("The latest vehicle analysis reported model errors; check its recorded result")
        return {
            "observed_at": now.isoformat(),
            "status": "degraded" if warnings else "ok",
            "warnings": warnings,
            "uptime_seconds": round(time.monotonic() - self.started, 2),
            "database_ready": database_ready,
            "process": {
                "rss_mib": round(rss, 1),
                "cpu_percent": cpu,
                "threads": threads,
                "cpu_count": psutil.cpu_count(),
            },
            "models": {
                "loaded": pipeline is not None,
                "vehicle_weights_found": vehicle_available,
                "vehicle_inference_error": vehicle_error,
                "reid_weights_found": settings.reid_weights.is_file(),
                "vlm_model": settings.vlm_model,
            },
            "enrichment": queue,
            "last_analysis": {key: latest[key] for key in ("status", "observed_at", "errors", "latency_ms")}
            if latest
            else None,
            "cameras": statuses,
        }
