"""Eligibility-first advisory parking choices and reviewable geometric layout proposals."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import cv2
import numpy as np

from app.regions import CameraRegion
from app.text import normalize_plate_text
from app.track_archive import fingerprint


class ParkingAdvice:
    def __init__(self, store, cameras, safety):
        self.store, self.cameras, self.safety = store, cameras, safety
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout")
        self.slots = threading.BoundedSemaphore(4)
        with store._connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS parking_preferences(spot_id TEXT PRIMARY KEY REFERENCES parking_spots,
              data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS layout_proposals(id TEXT PRIMARY KEY,camera_id TEXT NOT NULL,
              status TEXT NOT NULL,data TEXT NOT NULL,error TEXT);
            CREATE TABLE IF NOT EXISTS layout_images(proposal_id TEXT PRIMARY KEY REFERENCES layout_proposals,
              path TEXT NOT NULL,sha256 TEXT NOT NULL);
            """)
            c.execute(
                "UPDATE layout_proposals SET status='interrupted',error='Service restarted' "
                "WHERE status IN ('queued','running')"
            )

        with store._connect() as c:
            if "captured_at" not in {r[1] for r in c.execute("PRAGMA table_info(layout_images)")}:
                c.execute("ALTER TABLE layout_images ADD COLUMN captured_at TEXT")
                c.execute("UPDATE layout_images SET captured_at=?", (datetime.now(UTC).isoformat(),))
        safety.layout_cleanup = self.cleanup

    def cleanup(self):
        cutoff = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        with self.store._connect() as c:
            rows = c.execute("SELECT path FROM layout_images WHERE captured_at<?", (cutoff,)).fetchall()
            c.execute("DELETE FROM layout_images WHERE captured_at<?", (cutoff,))
        for row in rows:
            path = (self.safety.root / row[0]).resolve()
            if path.is_relative_to(self.safety.root.resolve()):
                path.unlink(missing_ok=True)

    def preferences(self):
        with self.store._connect() as c:
            return {r[0]: json.loads(r[1]) for r in c.execute("SELECT spot_id,data FROM parking_preferences")}

    def save_preferences(self, spot, data):
        self.store.get_spot(spot)
        if (
            data["access"] not in {"contract", "public"}
            or not data["vehicle_types"]
            or any(v not in {"car", "motorcycle", "bus", "truck"} for v in data["vehicle_types"])
        ):
            raise ValueError("Invalid access or vehicle types")
        with self.store._connect() as c:
            c.execute(
                "INSERT INTO parking_preferences VALUES(?,?) ON CONFLICT(spot_id) DO UPDATE SET data=excluded.data",
                (spot, json.dumps(data)),
            )

    def recommendations(self, plate, kind, entry):
        if (
            kind not in {"car", "motorcycle", "bus", "truck"}
            or len(entry) != 2
            or any(not math.isfinite(v) for v in entry)
            or not 0 <= entry[0] <= 2000
            or not 0 <= entry[1] <= 1200
        ):
            raise ValueError("Invalid vehicle type or map entry point")
        plate = normalize_plate_text(plate or "")
        preferences = self.preferences()
        spots = self.store.dashboard_spots()
        now = datetime.now(UTC)
        contracts = self.store.list_contracts()
        unsafe = set()
        for event in self.safety.events(limit=10000):
            if event["severity"] != "danger" or event["condition"] == "inactive":
                continue
            z = event["data"]["rule_config"]
            zone = CameraRegion(z["zone_id"], polygon=tuple(tuple(p) for p in z["polygon"]))
            for camera in self.cameras.registry.list():
                if camera.camera_id == event["camera_id"]:
                    unsafe.update(r.spot_id for r in camera.regions if r.overlaps(zone))
        choices = []
        for spot in spots:
            key = spot["spot_id"]
            pref = preferences.get(
                key, {"access": "contract", "vehicle_types": ["car", "motorcycle", "bus", "truck"], "locked": False}
            )
            if pref["locked"] or kind not in pref["vehicle_types"] or key in unsafe:
                continue
            if spot["status"] != "empty" or spot["session"] or not spot["observed_at"]:
                continue
            age = (now - datetime.fromisoformat(spot["observed_at"])).total_seconds()
            if not 0 <= age <= 15:
                continue
            active = [c for c in contracts if c["active"] and c["spot_id"] == key]
            if active:
                eligible = any(
                    c["plate"] == plate
                    and c["start_date"] <= now.date().isoformat()
                    and (not c["end_date"] or now.date().isoformat() <= c["end_date"])
                    for c in active
                )
            elif spot["assigned_plate"]:
                eligible = bool(plate and plate == spot["assigned_plate"])
            else:
                eligible = pref["access"] == "public" and spot["ownership_status"] == "available"
            if not eligible:
                continue
            distance = math.hypot((spot["x1"] + spot["x2"]) / 2 - entry[0], (spot["y1"] + spot["y2"]) / 2 - entry[1])
            choices.append(
                {
                    "spot_id": key,
                    "name": spot["name"],
                    "distance_map_units": round(distance, 3),
                    "hourly_rate": spot["hourly_rate"],
                    "observed_at": spot["observed_at"],
                    "reason": "Trống đã xác nhận, phù hợp loại xe và quyền sử dụng; gần điểm vào trên sơ đồ",
                }
            )
        return {
            "advisory": True,
            "reserved": False,
            "choices": sorted(choices, key=lambda s: (s["distance_map_units"], s["hourly_rate"], s["spot_id"]))[:3],
        }

    def propose(self, camera_id, image=None):
        self.cleanup()
        config = self.cameras.registry.get(camera_id)
        if image is None and config.source_type != "file":
            raise ValueError("Upload a reference image for live sources")
        if not self.slots.acquire(blocking=False):
            raise ValueError("Layout queue full; retry later")
        job = uuid4().hex
        with self.store._connect() as c:
            c.execute("INSERT INTO layout_proposals VALUES(?,?,?,?,NULL)", (job, camera_id, "queued", "{}"))
        self.pool.submit(self._run, job, config, image)
        return {"id": job, "status": "queued"}

    def _run(self, job, config, image):
        try:
            source_sha = fingerprint(self.cameras.registry.file_path(config.source)) if image is None else None
            with self.store._connect() as c:
                c.execute("UPDATE layout_proposals SET status='running' WHERE id=?", (job,))
            if image is None:
                capture = cv2.VideoCapture(str(self.cameras.registry.file_path(config.source)))
                try:
                    if not capture.isOpened():
                        raise ValueError("Cannot read video")
                    frames = []
                    for seconds in np.linspace(0, 10, 20):
                        capture.set(cv2.CAP_PROP_POS_MSEC, float(seconds * 1000))
                        ok, frame = capture.read()
                        if ok:
                            if frame.shape[0] * frame.shape[1] > self.cameras.settings.max_image_pixels:
                                raise ValueError("Reference frame too large")
                            scale = min(1, 1280 / max(frame.shape[:2]))
                            frames.append(
                                cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                            )
                    if not frames:
                        raise ValueError("No reference frames available")
                    image = np.median(np.stack(frames), axis=0).astype(np.uint8)
                finally:
                    capture.release()
            scale = min(1, 1280 / max(image.shape[:2]))
            image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
            height, width = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 180)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=max(20, width // 25), maxLineGap=12)
            canvas = np.zeros_like(gray)
            if lines is not None:
                for x1, y1, x2, y2 in lines[:, 0]:
                    cv2.line(canvas, (x1, y1), (x2, y2), 255, 2)
            contours, _ = cv2.findContours(canvas, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            for contour in contours:
                approx = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue
                area = cv2.contourArea(approx) / (width * height)
                if not 0.001 <= area <= 0.25:
                    continue
                polygon = tuple((float(p[0][0]) / width, float(p[0][1]) / height) for p in approx)
                region = CameraRegion("candidate", polygon=polygon)
                try:
                    region.validate()
                except ValueError:
                    continue
                if any(region.overlaps(r) for r in config.regions):
                    continue
                if any(
                    region.overlaps(CameraRegion("other", polygon=tuple(map(tuple, c["polygon"])))) for c in candidates
                ):
                    continue
                candidates.append(
                    {
                        "candidate_id": len(candidates) + 1,
                        "polygon": polygon,
                        "ranking_score": round(area, 5),
                        "score_type": "geometry_not_probability",
                    }
                )
                if len(candidates) >= 100:
                    break
            ok, payload = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("Cannot encode reference image")
            digest = hashlib.sha256(payload.tobytes()).hexdigest()
            relative = f"layout/{job}-{digest}.png"
            path = self.safety.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload.tobytes())
            with self.store._connect() as c:
                c.execute(
                    "INSERT INTO layout_images(proposal_id,path,sha256,captured_at) VALUES(?,?,?,?)",
                    (job, relative, digest, datetime.now(UTC).isoformat()),
                )
                c.execute(
                    "UPDATE layout_proposals SET status='ready',data=? WHERE id=?",
                    (
                        json.dumps(
                            {
                                "source_fingerprint": hashlib.sha256(config.source.encode()).hexdigest(),
                                "source_sha256": source_sha,
                                "candidates": candidates,
                                "reason": None if candidates else "Không đủ vạch rõ để đề xuất ô đỗ",
                                "image_width": width,
                                "image_height": height,
                                "accepted": [],
                            }
                        ),
                        job,
                    ),
                )
        except Exception as exc:
            with self.store._connect() as c:
                c.execute(
                    "UPDATE layout_proposals SET status='error',error=? WHERE id=?",
                    (str(exc) if isinstance(exc, ValueError) else type(exc).__name__, job),
                )
        finally:
            self.slots.release()

    def proposal(self, job):
        with self.store._connect() as c:
            row = c.execute("SELECT * FROM layout_proposals WHERE id=?", (job,)).fetchone()
        if row is None:
            raise ValueError("Layout proposal not found")
        return dict(row) | {"data": json.loads(row["data"])}

    def accept(self, job, candidate, spot, polygon):
        with self.cameras._lock:
            proposal = self.proposal(job)
            with self.store._connect() as c:
                reference = c.execute("SELECT captured_at FROM layout_images WHERE proposal_id=?", (job,)).fetchone()
            if not reference or reference[0] < (datetime.now(UTC) - timedelta(days=7)).isoformat():
                raise ValueError("Reference expired; create a new proposal")
            if proposal["status"] != "ready":
                raise ValueError("Proposal is not ready")
            if candidate in proposal["data"]["accepted"]:
                raise ValueError("Candidate already accepted")
            if not any(c["candidate_id"] == candidate for c in proposal["data"]["candidates"]):
                raise ValueError("Candidate not found")
            config = self.cameras.registry.get(proposal["camera_id"])
            if hashlib.sha256(config.source.encode()).hexdigest() != proposal["data"].get("source_fingerprint"):
                raise ValueError("Camera source changed; create a fresh layout proposal")
            if (
                proposal["data"].get("source_sha256")
                and fingerprint(self.cameras.registry.file_path(config.source)) != proposal["data"]["source_sha256"]
            ):
                raise ValueError("Video changed; create a fresh layout proposal")
            from dataclasses import replace

            region = CameraRegion(spot, polygon=tuple(map(tuple, polygon)))
            new = replace(config, regions=tuple(r for r in config.regions if r.spot_id != spot) + (region,))
            self.cameras.save(new)
            proposal["data"]["accepted"].append(candidate)
            with self.store._connect() as c:
                c.execute("UPDATE layout_proposals SET data=? WHERE id=?", (json.dumps(proposal["data"]), job))
        return new.public()
