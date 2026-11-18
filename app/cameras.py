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
from app.geometry import vehicle_overlaps_region
from app.parking import ParkingStore
from app.text import normalize_plate_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraRegion:
    """One spot's rectangle in normalized image coordinates."""

    spot_id: str
    bbox: tuple[float, float, float, float]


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
            "regions": [{"spot_id": r.spot_id, "bbox": list(r.bbox)} for r in self.regions],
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
            tuple(CameraRegion(r["spot_id"], tuple(r["bbox"])) for r in json.loads(row["regions"])),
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
        if not config.regions or len(config.regions) > 100:
            raise ValueError("Configure between 1 and 100 camera regions")
        if len({r.spot_id for r in config.regions}) != len(config.regions):
            raise ValueError("A spot can only have one region in a camera")
        for i, region in enumerate(config.regions):
            self.store.get_spot(region.spot_id)
            if len(region.bbox) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in region.bbox):
                raise ValueError("Camera region coordinates must be finite numbers between 0 and 1")
            x1, y1, x2, y2 = region.bbox
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Camera region must have positive width and height")
            for other in config.regions[:i]:
                a, b, c, d = other.bbox
                if x1 < c and x2 > a and y1 < d and y2 > b:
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


class CameraService:
    """Manage one worker per source with temporal confirmation and explicit shutdown."""

    def __init__(
        self, store: ParkingStore, provider, settings: Settings, capture_factory=None, intelligence=None
    ) -> None:
        self.store, self.provider, self.settings = store, provider, settings
        self.intelligence = intelligence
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

    def startup(self) -> None:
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

    def _run(self, config: CameraConfig, runtime: CameraRuntime) -> None:
        capture = None
        streaks: dict[str, tuple[str | None, int]] = {}
        try:
            import cv2

            while not runtime.stop.is_set():
                with runtime.lock:
                    runtime.state = "connecting"
                capture = self.capture_factory(config)
                if capture.isOpened():
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    frame_delay = 1 / fps if math.isfinite(fps) and fps > 0 else 1 / 25
                    last_processed = float("-inf")
                    while not runtime.stop.is_set():
                        before = time.monotonic()
                        ok, frame = capture.read()
                        if not ok:
                            break
                        if before - last_processed >= self.settings.camera_interval:
                            if frame.shape[0] * frame.shape[1] > self.settings.max_image_pixels:
                                raise ValueError("Camera frame exceeds ANPR_MAX_IMAGE_PIXELS")
                            result = self.provider.recognize(frame)
                            if runtime.stop.is_set():
                                break
                            confirmed = self._observe(config, result, streaks)
                            if self.intelligence:
                                for region, plate in confirmed:
                                    self._enrich(config, region, frame, plate)
                            jpeg = self._preview(config, frame, result)
                            with runtime.lock:
                                runtime.state, runtime.last_error = "running", None
                                runtime.processed_frames += 1
                                runtime.last_frame_at = datetime.now(UTC).isoformat()
                                runtime.jpeg = jpeg
                            last_processed = before
                        if config.source_type == "file":
                            runtime.stop.wait(max(0, frame_delay - (time.monotonic() - before)))
                capture.release()
                capture = None
                self.store.mark_unknown({r.spot_id for r in config.regions}, source_id=config.camera_id)
                streaks.clear()
                with runtime.lock:
                    runtime.jpeg = None
                    if config.source_type == "file":
                        runtime.state = "ended" if runtime.processed_frames else "error"
                        runtime.last_error = None if runtime.processed_frames else "Unable to read video file"
                        break
                    runtime.state, runtime.last_error = "reconnecting", "Video source disconnected or unavailable"
                runtime.stop.wait(2)
        except Exception as exc:
            logger.exception("Camera worker failed: %s", config.camera_id)
            with runtime.lock:
                runtime.state, runtime.last_error = "error", f"Camera processing failed ({type(exc).__name__})"
        finally:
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
            x1, y1, x2, y2 = region.bbox
            candidates = [
                p
                for p in result.plates
                if x1 <= (p.bbox[0] + p.bbox[2]) / (2 * result.image_width) < x2
                and y1 <= (p.bbox[1] + p.bbox[3]) / (2 * result.image_height) < y2
            ]
            usable = [p for p in candidates if self.store.readable_plate(p)]
            match = max(usable, key=lambda p: (p.ocr_confidence, p.detection_confidence), default=None)
            vehicles = self._region_vehicles(result, region)
            signature = normalize_plate_text(match.text) if match else (
                "vehicle" if vehicles else "?" if candidates or result.vehicles is None else None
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
                spot_ids=ready_spots, source_id=config.camera_id,
            )
        return confirmed

    @staticmethod
    def _region_vehicles(result: ANPRResult, region: CameraRegion) -> list:
        x1, y1, x2, y2 = region.bbox
        pixels = [x1 * result.image_width, y1 * result.image_height,
                  x2 * result.image_width, y2 * result.image_height]
        return [v for v in result.vehicles or [] if vehicle_overlaps_region(v.bbox, pixels)]

    def _enrich(self, config: CameraConfig, region: CameraRegion, frame, plate: str | None) -> None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = region.bbox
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
                x1, y1, x2, y2 = region.bbox
                spot = self.store.get_spot(region.spot_id)
                if vehicles is not None:
                    vehicles.extend(
                        replace(v, bbox=[spot[k] for k in ("x1", "y1", "x2", "y2")])
                        for v in self._region_vehicles(result, region)
                    )
                for plate in result.plates:
                    cx = (plate.bbox[0] + plate.bbox[2]) / (2 * result.image_width)
                    cy = (plate.bbox[1] + plate.bbox[3]) / (2 * result.image_height)
                    if x1 <= cx < x2 and y1 <= cy < y2:
                        mapped.append(replace(plate, bbox=[spot[k] for k in ("x1", "y1", "x2", "y2")]))
            return self.store.observe(
                ANPRResult(2000, 1200, result.processing_ms, mapped, vehicles),
                observed_at=observed_at,
                spot_ids={r.spot_id for r in config.regions},
                source_id=config.camera_id,
            )

    @staticmethod
    def _preview(config: CameraConfig, frame, result: ANPRResult) -> bytes:
        import cv2

        preview = frame.copy()
        height, width = preview.shape[:2]
        for vehicle in result.vehicles or []:
            a, b, c, d = vehicle.bbox
            cv2.rectangle(preview, (a, b), (c, d), (255, 160, 40), 1)
        for region in config.regions:
            x1, y1, x2, y2 = region.bbox
            a, b, c, d = int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)
            cv2.rectangle(preview, (a, b), (c, d), (80, 200, 80), 2)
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
