"""Persistent camera configuration and background ANPR workers."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from app.config import Settings
from app.domain import ANPRResult
from app.parking import ParkingStore
from app.regions import CameraRegion, plate_region
from app.text import normalize_plate_text
from app.track_archive import TrackArchive
from app.track_enrichment import TrackEnrichment
from app.tracking import VehicleTracker, draw_tracks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraConfig:
    """A source definition with camera-specific regions and restart policy."""

    camera_id: str
    name: str
    source_type: str
    source: str
    regions: tuple[CameraRegion, ...]
    autostart: bool = False

    def public(self) -> dict[str, Any]:
        """Return a configuration with stream credentials and query strings removed."""
        source = self.source
        if self.source_type == "stream":
            parts = urlsplit(source)
            host = parts.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            source = urlunsplit((parts.scheme, host + (f":{parts.port}" if parts.port else ""), parts.path, "", ""))
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "source_type": self.source_type,
            "source": source,
            "autostart": self.autostart,
            "regions": [r.public() for r in self.regions],
        }


class CameraRegistry:
    """Persist sources and exclusive camera-to-spot mappings in SQLite."""

    def __init__(self, store: ParkingStore, settings: Settings) -> None:
        self.store, self.settings = store, settings
        with store._connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id TEXT PRIMARY KEY, name TEXT NOT NULL, source_type TEXT NOT NULL,
                    source TEXT NOT NULL, regions TEXT NOT NULL, autostart INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS camera_spots (
                    spot_id TEXT PRIMARY KEY REFERENCES parking_spots(spot_id),
                    camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE
                );
            """)

    def list(self) -> list[CameraConfig]:
        with self.store._connect() as connection:
            rows = connection.execute("SELECT * FROM cameras ORDER BY camera_id").fetchall()
        return [self._decode(row) for row in rows]

    def get(self, camera_id: str) -> CameraConfig:
        with self.store._connect() as connection:
            row = connection.execute("SELECT * FROM cameras WHERE camera_id=?", (camera_id,)).fetchone()
        if row is None:
            raise ValueError("Camera not found")
        return self._decode(row)

    @staticmethod
    def _decode(row) -> CameraConfig:
        return CameraConfig(
            row["camera_id"],
            row["name"],
            row["source_type"],
            row["source"],
            tuple(
                CameraRegion(
                    r["spot_id"],
                    tuple(r["bbox"]) if "bbox" in r else None,
                    tuple(tuple(p) for p in r["polygon"]) if "polygon" in r else None,
                )
                for r in json.loads(row["regions"])
            ),
            bool(row["autostart"]),
        )

    def validate(self, config: CameraConfig) -> None:
        if (
            not config.camera_id
            or len(config.camera_id) > 64
            or not all(c.isascii() and (c.isalnum() or c in "-_") for c in config.camera_id)
        ):
            raise ValueError("camera_id must use 1-64 ASCII letters, numbers, '-' or '_'")
        if not config.name.strip() or len(config.name) > 100:
            raise ValueError("Camera name must use 1-100 characters")
        if config.source_type == "webcam":
            if not config.source.isdecimal() or not 0 <= int(config.source) <= 16:
                raise ValueError("Webcam source must be a device index between 0 and 16")
        elif config.source_type == "stream":
            try:
                url = urlsplit(config.source)
                valid = url.scheme in {"rtsp", "rtsps", "http", "https"} and url.hostname and url.port != 0
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("Stream source must be a valid RTSP or HTTP URL")
        elif config.source_type == "file":
            self.file_path(config.source)
        else:
            raise ValueError("source_type must be webcam, stream, or file")
        if len(config.regions) > 100:
            raise ValueError("Configure at most 100 camera regions")
        if len({r.spot_id for r in config.regions}) != len(config.regions):
            raise ValueError("A spot can only have one region in a camera")
        for i, region in enumerate(config.regions):
            self.store.get_spot(region.spot_id)
            region.validate()
            for other in config.regions[:i]:
                if region.overlaps(other):
                    raise ValueError("Camera regions cannot overlap")

    def file_path(self, source: str) -> Path:
        root = self.settings.camera_media_root.resolve()
        path = (root / source).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Video must be an existing file inside CAMERA_MEDIA_ROOT")
        if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            raise ValueError("Unsupported video extension")
        return path

    def save(self, config: CameraConfig) -> None:
        self.validate(config)
        with self.store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            count = connection.execute("SELECT COUNT(*) FROM cameras").fetchone()[0]
            exists = connection.execute("SELECT 1 FROM cameras WHERE camera_id=?", (config.camera_id,)).fetchone()
            if not exists and count >= self.settings.camera_max_count:
                raise ValueError("Maximum camera count reached")
            for region in config.regions:
                row = connection.execute(
                    "SELECT camera_id FROM camera_spots WHERE spot_id=?", (region.spot_id,)
                ).fetchone()
                if row and row["camera_id"] != config.camera_id:
                    raise ValueError(f"Spot {region.spot_id} is already assigned to another camera")
            connection.execute(
                """INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(camera_id) DO UPDATE SET
                name=excluded.name, source_type=excluded.source_type, source=excluded.source,
                regions=excluded.regions, autostart=excluded.autostart""",
                (
                    config.camera_id,
                    config.name.strip(),
                    config.source_type,
                    config.source,
                    json.dumps(config.public()["regions"]),
                    int(config.autostart),
                ),
            )
            connection.execute("DELETE FROM camera_spots WHERE camera_id=?", (config.camera_id,))
            connection.executemany(
                "INSERT INTO camera_spots VALUES (?, ?)", [(r.spot_id, config.camera_id) for r in config.regions]
            )

    def delete(self, camera_id: str) -> None:
        self.get(camera_id)
        with self.store._connect() as connection:
            connection.execute("DELETE FROM cameras WHERE camera_id=?", (camera_id,))


@dataclass
class CameraRuntime:
    """Thread-safe worker status and the latest preview frame."""

    stop: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    state: str = "connecting"
    processed_frames: int = 0
    last_frame_at: str | None = None
    last_error: str | None = None
    jpeg: bytes | None = None
    tracking: dict | None = None


class CameraService:
    """Manage one worker per source with temporal confirmation and explicit shutdown."""

    def __init__(
        self, store: ParkingStore, provider, settings: Settings, capture_factory=None, intelligence=None
    ) -> None:
        self.store, self.provider, self.settings = store, provider, settings
        self.intelligence = intelligence
        self.safety = None
        self.archive = TrackArchive(store, settings.ocr_review_root)
        self.registry = CameraRegistry(store, settings)
        self.capture_factory = capture_factory or self._open_capture
        self._runtimes: dict[str, CameraRuntime] = {}
        self._lock = threading.RLock()

    def _open_capture(self, config: CameraConfig):
        import cv2

        if config.source_type == "webcam":
            capture = cv2.VideoCapture(int(config.source))
        else:
            source = str(self.registry.file_path(config.source)) if config.source_type == "file" else config.source
            capture = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    5000,
                ],
            )
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def list(self) -> list[dict[str, Any]]:
        return [self.status(c.camera_id) for c in self.registry.list()]

    def status(self, camera_id: str) -> dict[str, Any]:
        config = self.registry.get(camera_id)
        with self._lock:
            runtime = self._runtimes.get(camera_id)
        details = {"state": "stopped", "processed_frames": 0, "last_frame_at": None, "last_error": None}
        if runtime:
            with runtime.lock:
                details = {key: getattr(runtime, key) for key in details}
                details["archive_errors"] = self.archive.errors
                details["tracking"] = {
                    key: value
                    for key, value in (runtime.tracking or {}).items()
                    if key not in {"tracks", "recent_tracks"}
                }
        return {**config.public(), **details}

    def save(self, config: CameraConfig) -> dict[str, Any]:
        with self._lock:
            runtime = self._runtimes.get(config.camera_id)
            if runtime and runtime.thread and runtime.thread.is_alive():
                raise ValueError("Stop the camera before editing its configuration")
            previous = next((c for c in self.registry.list() if c.camera_id == config.camera_id), None)
            self.registry.save(config)
            self._runtimes.pop(config.camera_id, None)
            spot_ids = {r.spot_id for r in config.regions}
            if previous:
                spot_ids.update(r.spot_id for r in previous.regions)
            self.store.mark_unknown(spot_ids, source_id=config.camera_id)
            return self.status(config.camera_id)

    def start(self, camera_id: str) -> dict[str, Any]:
        with self._lock:
            config = self.registry.get(camera_id)
            runtime = self._runtimes.get(camera_id)
            if runtime and runtime.thread and runtime.thread.is_alive():
                if runtime.stop.is_set():
                    raise ValueError("Camera is still stopping; retry shortly")
                return self.status(camera_id)
            self.registry.validate(config)
            self.provider.get()
            if self.intelligence:
                self.intelligence.start()
            runtime = CameraRuntime()
            runtime.thread = threading.Thread(
                target=self._run, args=(config, runtime), daemon=True, name=f"camera-{camera_id}"
            )
            self._runtimes[camera_id] = runtime
            runtime.thread.start()
        return self.status(camera_id)

    def stop(self, camera_id: str) -> dict[str, Any]:
        with self._lock:
            config = self.registry.get(camera_id)
            runtime = self._runtimes.get(camera_id)
            if runtime:
                runtime.stop.set()
                if runtime.thread:
                    runtime.thread.join(timeout=7)
                with runtime.lock:
                    runtime.state = "stopping" if runtime.thread and runtime.thread.is_alive() else "stopped"
                    runtime.jpeg = None
            self.store.mark_unknown({r.spot_id for r in config.regions}, source_id=config.camera_id)
        return self.status(camera_id)

    def delete(self, camera_id: str) -> None:
        with self._lock:
            self.stop(camera_id)
            runtime = self._runtimes.get(camera_id)
            if runtime and runtime.thread and runtime.thread.is_alive():
                raise ValueError("Camera is still stopping; retry shortly")
            self.registry.delete(camera_id)
            self._runtimes.pop(camera_id, None)

    def snapshot(self, camera_id: str) -> bytes | None:
        self.registry.get(camera_id)
        with self._lock:
            runtime = self._runtimes.get(camera_id)
        if runtime:
            with runtime.lock:
                return runtime.jpeg
        return None

    def tracks(self, camera_id: str) -> dict:
        """Read bounded trajectories from this source's most recent run."""
        self.registry.get(camera_id)
        with self._lock:
            runtime = self._runtimes.get(camera_id)
        if runtime:
            with runtime.lock:
                if runtime.tracking is not None:
                    # Published snapshots are replaced atomically and never mutated by the worker.
                    return {"camera_id": camera_id, "camera_state": runtime.state, **runtime.tracking}
        return {
            "camera_id": camera_id,
            "camera_state": "stopped",
            "session_id": None,
            "tracks": [],
            "recent_tracks": [],
            "detector_available": False,
        }

    def startup(self) -> None:
        self.archive.startup()
        for config in self.registry.list():
            self.store.mark_unknown({r.spot_id for r in config.regions}, source_id=config.camera_id)
            if config.autostart:
                try:
                    self.start(config.camera_id)
                except Exception:
                    logger.exception("Autostart failed for camera %s", config.camera_id)
                    self._runtimes[config.camera_id] = CameraRuntime(
                        state="error",
                        last_error="Autostart failed; check checkpoints and camera configuration",
                    )

    def shutdown(self) -> None:
        for config in self.registry.list():
            self.stop(config.camera_id)
        self.archive.shutdown()

    def _run(self, config: CameraConfig, runtime: CameraRuntime) -> None:
        capture = None
        streaks: dict[str, tuple[str | None, int]] = {}
        tracker = VehicleTracker(
            max_age=self.settings.tracking_max_age,
            trail_points=self.settings.tracking_trail_points,
            min_hits=self.settings.tracking_min_hits,
        )
        enricher = TrackEnrichment(
            self.intelligence.reidentifier if self.intelligence and self.settings.tracking_reid_enabled else None
        )
        analyzed = {}
        started = time.monotonic()
        final_reason = "stopped"
        try:
            self.archive.start_run(
                config,
                tracker.session_id,
                self.registry.file_path(config.source) if config.source_type == "file" else None,
            )
            import cv2

            while not runtime.stop.is_set():
                with runtime.lock:
                    runtime.state = "connecting"
                capture = self.capture_factory(config)
                if capture.isOpened():
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    frame_delay = 1 / fps if math.isfinite(fps) and fps > 0 else 1 / 25
                    last_processed = float("-inf")
                    decoded_frames = 0
                    while not runtime.stop.is_set():
                        before = time.monotonic()
                        ok, frame = capture.read()
                        if not ok:
                            break
                        source_time = decoded_frames * frame_delay if config.source_type == "file" else before - started
                        decoded_frames += 1
                        sample_clock = source_time if config.source_type == "file" else before
                        if sample_clock - last_processed + 1e-9 >= self.settings.camera_interval:
                            if frame.shape[0] * frame.shape[1] > self.settings.max_image_pixels:
                                raise ValueError("Camera frame exceeds ANPR_MAX_IMAGE_PIXELS")
                            result = self.provider.recognize(frame)
                            if runtime.stop.is_set():
                                break
                            tracking_started = time.perf_counter()
                            embeddings = enricher.embeddings(tracker, result.vehicles, frame, source_time)
                            tracking = tracker.update(
                                result.vehicles,
                                timestamp=source_time,
                                width=result.image_width,
                                height=result.image_height,
                                embeddings=embeddings,
                            )
                            tracking["tracking_ms"] = round((time.perf_counter() - tracking_started) * 1000, 3)
                            self._observe(config, result, streaks)
                            tracking.update(source_fps=1 / frame_delay, frame_index=decoded_frames - 1)
                            images = enricher.update(tracking, frame, result.plates, self.store.readable_plate)
                            for track in tracking["tracks"]:
                                tracker._tracks[track["track_id"]].plate = track.get("plate")
                            self.archive.submit(tracking, images)
                            if self.safety:
                                self.safety.submit(config, tracking, frame, result)
                                self.safety.worker.submit(config, tracking, frame)
                            analyzed = {k: v for k, v in analyzed.items() if k in tracker._tracks}
                            if self.intelligence and self.settings.enrichment_enabled:
                                for track in tracking["tracks"]:
                                    key = track["track_id"]
                                    reference = f"track:{tracker.session_id}:{key}"
                                    retry = False
                                    if key in analyzed and time.monotonic() - analyzed[key] >= 30:
                                        with self.store._connect() as connection:
                                            row = connection.execute(
                                                "SELECT status FROM vehicle_insights WHERE spot_id=? "
                                                "ORDER BY id DESC LIMIT 1",
                                                (reference,),
                                            ).fetchone()
                                        retry = bool(row and row[0] != "complete")
                                    if track["confirmed"] and (key not in analyzed or retry) and key in enricher.best:
                                        accepted = self.intelligence.submit(
                                            enricher.best[key][2],
                                            camera_id=config.camera_id,
                                            spot_id=f"track:{tracker.session_id}:{key}",
                                            plate=track.get("plate"),
                                        )
                                        if accepted:
                                            analyzed[key] = time.monotonic()
                            tracking["reid_errors"] = enricher.errors
                            tracking["archive_errors"] = self.archive.errors
                            jpeg = self._preview(config, frame, result, tracking)
                            with runtime.lock:
                                runtime.state, runtime.last_error = "running", None
                                runtime.processed_frames += 1
                                runtime.last_frame_at = datetime.now(UTC).isoformat()
                                runtime.jpeg = jpeg
                                runtime.tracking = tracking
                            last_processed = sample_clock
                        if config.source_type == "file":
                            runtime.stop.wait(max(0, frame_delay - (time.monotonic() - before)))
                capture.release()
                capture = None
                self.store.mark_unknown({r.spot_id for r in config.regions}, source_id=config.camera_id)
                streaks.clear()
                final_reason = (
                    "stopped"
                    if runtime.stop.is_set()
                    else ("end_of_video" if config.source_type == "file" else "source_disconnected")
                )
                if self.safety:
                    self.safety.disconnect(config.camera_id)
                tracker.finish(final_reason)
                with runtime.lock:
                    runtime.jpeg = None
                    runtime.tracking = tracker.snapshot()
                    if config.source_type == "file":
                        runtime.state = "ended" if runtime.processed_frames else "error"
                        runtime.last_error = None if runtime.processed_frames else "Unable to read video file"
                        break
                    runtime.state, runtime.last_error = "reconnecting", "Video source disconnected or unavailable"
                runtime.stop.wait(2)
        except Exception as exc:
            final_reason = "processing_error"
            logger.exception("Camera worker failed: %s", config.camera_id)
            with runtime.lock:
                runtime.state, runtime.last_error = "error", f"Camera processing failed ({type(exc).__name__})"
        finally:
            if self.safety:
                self.safety.disconnect(config.camera_id)
            tracker.finish("stopped" if runtime.stop.is_set() else final_reason)
            self.archive.submit(tracker.snapshot(), end="stopped" if runtime.stop.is_set() else final_reason)
            with runtime.lock:
                runtime.tracking = tracker.snapshot()
            if capture is not None:
                capture.release()
            self.store.mark_unknown({r.spot_id for r in config.regions}, source_id=config.camera_id)
            if runtime.stop.is_set():
                with runtime.lock:
                    runtime.state = "stopped"

    def _observe(self, config: CameraConfig, result: ANPRResult, streaks: dict) -> list:
        if result.image_width <= 0 or result.image_height <= 0:
            raise ValueError("Recognition result must have positive image dimensions")
        confirmed, ready_spots, mapped = [], set(), []
        mapped_vehicles = [] if result.vehicles is not None else None
        for region in config.regions:
            candidates = [
                p
                for p in result.plates
                if plate_region(config.regions, p, result.image_width, result.image_height) == region.spot_id
            ]
            usable = [p for p in candidates if self.store.readable_plate(p)]
            match = max(usable, key=lambda p: (p.ocr_confidence, p.detection_confidence), default=None)
            vehicles = self._region_vehicles(result, region)
            signature = (
                normalize_plate_text(match.text)
                if match
                else ("vehicle" if vehicles else "?" if candidates or result.vehicles is None else None)
            )
            previous, count = streaks.get(region.spot_id, (None, 0))
            count = count + 1 if previous == signature else 1
            streaks[region.spot_id] = signature, count
            required = (
                self.settings.camera_empty_confirmations if signature is None else self.settings.camera_confirmations
            )
            if count < required:
                if count == 1:
                    self.store.mark_unknown({region.spot_id}, source_id=config.camera_id)
                continue
            spot = self.store.get_spot(region.spot_id)
            bbox = [spot[k] for k in ("x1", "y1", "x2", "y2")]
            mapped.extend(replace(p, bbox=bbox) for p in candidates)
            if mapped_vehicles is not None:
                mapped_vehicles.extend(replace(v, bbox=bbox) for v in vehicles)
            ready_spots.add(region.spot_id)
            if candidates or vehicles:
                confirmed.append((region, normalize_plate_text(match.text) if match else None))
            elif signature is None and self.intelligence:
                self.intelligence.forget_region(config.camera_id, region.spot_id)
        if ready_spots:
            self.store.observe(
                ANPRResult(2000, 1200, result.processing_ms, mapped, mapped_vehicles),
                spot_ids=ready_spots,
                source_id=config.camera_id,
            )
        return confirmed

    @staticmethod
    def _region_vehicles(result: ANPRResult, region: CameraRegion) -> list:
        return [
            v for v in result.vehicles or [] if region.vehicle_overlap(v.bbox, result.image_width, result.image_height)
        ]

    def _enrich(self, config: CameraConfig, region: CameraRegion, frame, plate: str | None) -> None:
        height, width = frame.shape[:2]
        points = region.points()
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        crop = frame[
            int(y1 * height) : max(int(y1 * height) + 1, int(y2 * height)),
            int(x1 * width) : max(int(x1 * width) + 1, int(x2 * width)),
        ]
        self.intelligence.submit(crop, camera_id=config.camera_id, spot_id=region.spot_id, plate=plate)

    def observe_upload(
        self,
        config: CameraConfig,
        result: ANPRResult,
        *,
        observed_at: datetime | None = None,
    ) -> dict[str, object]:
        """Apply a manually uploaded image to exactly this camera's regions, atomically."""
        if result.image_width <= 0 or result.image_height <= 0:
            raise ValueError("Recognition result must have positive image dimensions")
        with self._lock:
            runtime = self._runtimes.get(config.camera_id)
            if runtime and runtime.thread and runtime.thread.is_alive():
                raise ValueError("Stop the live camera before uploading an observation")
            mapped = []
            vehicles = [] if result.vehicles is not None else None
            for region in config.regions:
                spot = self.store.get_spot(region.spot_id)
                if vehicles is not None:
                    vehicles.extend(
                        replace(v, bbox=[spot[k] for k in ("x1", "y1", "x2", "y2")])
                        for v in self._region_vehicles(result, region)
                    )
                for plate in result.plates:
                    if plate_region(config.regions, plate, result.image_width, result.image_height) == region.spot_id:
                        mapped.append(replace(plate, bbox=[spot[k] for k in ("x1", "y1", "x2", "y2")]))
            return self.store.observe(
                ANPRResult(2000, 1200, result.processing_ms, mapped, vehicles),
                observed_at=observed_at,
                spot_ids={r.spot_id for r in config.regions},
                source_id=config.camera_id,
            )

    @staticmethod
    def _preview(config: CameraConfig, frame, result: ANPRResult, tracking: dict | None = None) -> bytes:
        import cv2

        preview = frame.copy()
        height, width = preview.shape[:2]
        for vehicle in result.vehicles or []:
            a, b, c, d = vehicle.bbox
            cv2.rectangle(preview, (a, b), (c, d), (255, 160, 40), 1)
        if tracking is not None:
            draw_tracks(preview, tracking)
        for region in config.regions:
            points = region.points(width, height).astype("int32")
            a, b = points[0]
            cv2.polylines(preview, [points], True, (80, 200, 80), 2)
            cv2.putText(preview, region.spot_id, (a, max(15, b + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 200, 80), 2)
        for plate in result.plates:
            a, b, c, d = plate.bbox
            cv2.rectangle(preview, (a, b), (c, d), (0, 200, 255), 2)
            cv2.putText(preview, plate.text, (a, max(15, b - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        if width > 1280:
            preview = cv2.resize(preview, (1280, max(1, round(height * 1280 / width))))
        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise RuntimeError("Unable to encode camera preview")
        return encoded.tobytes()
