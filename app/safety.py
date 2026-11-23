"""Camera-local, evidence-backed advisory events. Never changes parking or billing."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2

from app.regions import CameraRegion

RULES = {
    "restricted": 2.0,
    "blocking": 30.0,
    "wrong_way": 3.0,
    "straddling": 10.0,
    "person_lane": 2.0,
    "smoke": 2.0,
    "fire": 2.0,
}


class SafetyService:
    def __init__(self, store, media_root):
        self.store, self.root = store, Path(media_root)
        self.lock = threading.RLock()
        self.condition = threading.Condition()
        self.pending = {}
        self.behavior_thread = None
        self.closed = False
        self.dropped = 0
        self.behavior_error = None
        self.evaluated_sources = {}
        self.state = {}
        self.sources = {}
        self.worker = None
        self.next_cleanup = time.monotonic() + 3600
        with store._connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS safety_zones (
              zone_id TEXT PRIMARY KEY,camera_id TEXT NOT NULL,data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS safety_events (
              id INTEGER PRIMARY KEY, camera_id TEXT NOT NULL,zone_id TEXT NOT NULL,rule TEXT NOT NULL,
              severity TEXT NOT NULL,status TEXT NOT NULL,condition TEXT NOT NULL,
              created_at TEXT NOT NULL,last_seen_at TEXT NOT NULL,cleared_at TEXT,data TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS safety_active ON safety_events(camera_id,zone_id,rule,condition);
            CREATE TABLE IF NOT EXISTS safety_actions (
              id INTEGER PRIMARY KEY,event_id INTEGER NOT NULL REFERENCES safety_events,
              action TEXT NOT NULL,reviewer TEXT NOT NULL,note TEXT NOT NULL,created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS safety_images (
              event_id INTEGER PRIMARY KEY REFERENCES safety_events,path TEXT NOT NULL,sha256 TEXT NOT NULL);
            """)

        with store._connect() as c:
            if "captured_at" not in {r[1] for r in c.execute("PRAGMA table_info(safety_images)")}:
                c.execute("ALTER TABLE safety_images ADD COLUMN captured_at TEXT")
                c.execute("UPDATE safety_images SET captured_at=?", (datetime.now(UTC).isoformat(),))

    def submit(self, config, snapshot, frame, result):
        with self.condition:
            camera = config.camera_id
            self.sources[camera] = snapshot["session_id"]
            if camera in self.pending:
                self.dropped += 1
            if len(self.pending) >= 8 and camera not in self.pending:
                self.dropped += 1
                return
            scale = min(1, 1280 / max(frame.shape[:2]))
            image = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
            self.pending[camera] = (config, snapshot, image, result)
            if self.behavior_thread is None:
                self.behavior_thread = threading.Thread(target=self._behavior_run, daemon=True, name="safety-rules")
                self.behavior_thread.start()
            self.condition.notify()

    def _behavior_run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending)
                if self.closed:
                    return
                item = self.pending.pop(next(iter(self.pending)))
            config, snapshot, frame, result = item
            try:
                with self.lock:
                    if self.sources.get(config.camera_id) != snapshot["session_id"]:
                        self.dropped += 1
                        continue
                    self.evaluate(config, snapshot, frame, result)
                    self.behavior_error = None
            except Exception as exc:
                self.behavior_error = type(exc).__name__
                self.unavailable(config.camera_id)

    def shutdown(self):
        with self.condition:
            self.closed = True
            self.pending.clear()
            self.condition.notify_all()
        if self.behavior_thread:
            self.behavior_thread.join(timeout=15)

    def zones(self, camera=None):
        with self.store._connect() as c:
            return [
                json.loads(r[0])
                for r in c.execute(
                    "SELECT data FROM safety_zones WHERE (? IS NULL OR camera_id=?) ORDER BY zone_id", (camera, camera)
                )
            ]

    def save_zone(self, data):
        region = CameraRegion(data["zone_id"], polygon=tuple(tuple(p) for p in data["polygon"]))
        region.validate()
        if not data["rules"] or any(rule not in RULES for rule in data["rules"]):
            raise ValueError("Unknown or empty safety rules")
        data = {**data, "rules": list(dict.fromkeys(data["rules"]))}
        direction = data.get("direction")
        if direction is not None or "wrong_way" in data["rules"]:
            if (
                not direction
                or len(direction) != 2
                or any(len(p) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in p) for p in direction)
            ):
                raise ValueError("Wrong-way requires two normalized direction points")
            if math.dist(*direction) < 0.01:
                raise ValueError("Direction arrow too short")
        for rule, seconds in data.get("durations", {}).items():
            if rule not in RULES or not math.isfinite(seconds) or not 0 < seconds <= 3600:
                raise ValueError("Invalid rule duration")
        with self.store._connect() as c:
            if (
                not c.execute("SELECT 1 FROM safety_zones WHERE zone_id=?", (data["zone_id"],)).fetchone()
                and len(self.zones(data["camera_id"])) >= 128
            ):
                raise ValueError("Maximum safety zones reached")
            c.execute(
                "INSERT INTO safety_zones VALUES(?,?,?) ON CONFLICT(zone_id) DO UPDATE SET "
                "camera_id=excluded.camera_id,data=excluded.data",
                (data["zone_id"], data["camera_id"], json.dumps(data)),
            )
        with self.store._connect() as c:
            c.execute(
                "UPDATE safety_events SET condition='unknown' WHERE zone_id=? AND condition!='inactive'",
                (data["zone_id"],),
            )
        with self.lock:
            self.state = {k: v for k, v in self.state.items() if k[1] != data["zone_id"]}

    def disconnect(self, camera):
        with self.condition:
            self.sources[camera] = None
            if self.pending.pop(camera, None) is not None:
                self.dropped += 1
        with self.lock:
            self.unavailable(camera)

    def unavailable(self, camera, rules=None):
        with self.lock, self.store._connect() as c:
            for zone in self.zones(camera):
                for rule in zone["rules"]:
                    if rules is not None and rule not in rules:
                        continue
                    self.state.pop((camera, zone["zone_id"], rule), None)
                    c.execute(
                        "UPDATE safety_events SET condition='unknown' WHERE camera_id=? AND zone_id=? "
                        "AND rule=? AND condition!='inactive'",
                        (camera, zone["zone_id"], rule),
                    )

    def evaluate(self, config, snapshot, frame, result=None, hazards=None):
        """Use source seconds for confirmation, UTC only for audit/retention."""
        with self.lock:
            if time.monotonic() >= self.next_cleanup:
                self.next_cleanup = time.monotonic() + 3600
                self.cleanup()
            camera, session, t = config.camera_id, snapshot["session_id"], snapshot["timestamp_seconds"]
            if t is None:
                return
            if self.evaluated_sources.get(camera) != session:
                self.unavailable(camera)
                self.evaluated_sources[camera] = session
            self.sources.setdefault(camera, session)
            width, height = snapshot["image_width"], snapshot["image_height"]
            for zone in self.zones(camera):
                if not zone.get("enabled", True):
                    continue
                region = CameraRegion(zone["zone_id"], polygon=tuple(tuple(p) for p in zone["polygon"]))
                inside = []
                for track in snapshot["tracks"]:
                    if track["observed"] and track["confirmed"]:
                        a, b, c, d = track["bbox"]
                        if region.contains((a + c) / (2 * width), d / height):
                            inside.append(track)
                for rule in zone["rules"]:
                    fire_rule = rule in {"fire", "smoke"}
                    if (hazards is not None) != fire_rule:
                        continue
                    available = (
                        hazards is not None
                        if fire_rule
                        else (
                            result is not None
                            and (result.people is not None if rule == "person_lane" else result.vehicles is not None)
                        )
                    )
                    key = (camera, zone["zone_id"], rule)
                    if not available:
                        self.unavailable(camera, {rule})
                        continue
                    positives = []
                    if fire_rule:
                        positives = [
                            h
                            for h in hazards
                            if h["kind"] == rule
                            and h["confidence"] >= 0.5
                            and region.contains(
                                (h["bbox"][0] + h["bbox"][2]) / (2 * width),
                                (h["bbox"][1] + h["bbox"][3]) / (2 * height),
                            )
                        ]
                    elif rule == "person_lane":
                        positives = [
                            p
                            for p in result.people
                            if p.confidence >= 0.5
                            and region.contains((p.bbox[0] + p.bbox[2]) / (2 * width), p.bbox[3] / height)
                        ]
                    elif rule == "restricted":
                        positives = inside
                    else:
                        for track in inside:
                            points = track["trajectory"]
                            recent = [p for p in points if t - p["time_seconds"] <= 5]
                            stationary = (
                                len(recent) >= 2
                                and recent[-1]["time_seconds"] - recent[0]["time_seconds"] >= 1
                                and (
                                    math.hypot(recent[-1]["x"] - recent[0]["x"], recent[-1]["y"] - recent[0]["y"])
                                    / math.hypot(width, height)
                                    / (recent[-1]["time_seconds"] - recent[0]["time_seconds"])
                                    < 0.01
                                )
                            )
                            if rule == "blocking" and stationary:
                                positives.append(track)
                            elif rule == "straddling" and stationary:
                                a, b, c, d = track["bbox"]
                                footprint = [a, d - (d - b) * 0.25, c, d]
                                if sum(r.vehicle_overlap(footprint, width, height) for r in config.regions) >= 2:
                                    positives.append(track)
                            elif rule == "wrong_way":
                                points = [p for p in points if t - p["time_seconds"] <= 3]
                                if len(points) >= 5:
                                    dx = (points[-1]["x"] - points[0]["x"]) / width
                                    dy = (points[-1]["y"] - points[0]["y"]) / height
                                    arrow = zone["direction"]
                                    ax, ay = arrow[1][0] - arrow[0][0], arrow[1][1] - arrow[0][1]
                                    distance = math.hypot(dx, dy)
                                    if (
                                        distance >= 0.05
                                        and (dx * ax + dy * ay) / (distance * math.hypot(ax, ay)) < -0.7
                                    ):
                                        positives.append(track)
                    state = self.state.setdefault(key, {"first": t, "last": t, "count": 0, "false": None})
                    if t - state["last"] > max(2.0, 3 * getattr(self, "interval", 0.5)):
                        state.update(first=t, count=0, false=None)
                    state["last"] = t
                    duration = zone.get("durations", {}).get(rule, RULES[rule])
                    if positives:
                        if state["count"] == 0:
                            state["first"] = t
                        state["count"] += 1
                        state["false"] = None
                        minimum = 3 if rule in {"person_lane", "fire", "smoke"} else 2
                        if t - state["first"] >= duration and state["count"] >= minimum:
                            self._event(config, snapshot, zone, rule, frame, positives)
                    else:
                        state["count"] = 0
                        if state["false"] is None:
                            state["false"] = t
                        if t - state["false"] >= 10:
                            with self.store._connect() as c:
                                c.execute(
                                    "UPDATE safety_events SET condition='inactive',cleared_at=? "
                                    "WHERE camera_id=? AND zone_id=? AND rule=? AND condition!='inactive'",
                                    (datetime.now(UTC).isoformat(), *key),
                                )

    def _event(self, config, snapshot, zone, rule, frame, positives):
        now = datetime.now(UTC).isoformat()
        small = cv2.resize(frame, (128, 128))
        score = math.log1p(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        objects = [
            {"bbox": p["bbox"], "confidence": p.get("confidence"), "kind": p.get("kind")}
            if isinstance(p, dict)
            else {"bbox": p.bbox, "confidence": p.confidence, "kind": "person"}
            for p in positives
        ]
        score += max((p.get("confidence") or 0 for p in objects), default=0)
        with self.store._connect() as c:
            row = c.execute(
                "SELECT id,data FROM safety_events WHERE camera_id=? AND zone_id=? AND rule=? "
                "AND condition!='inactive' ORDER BY id DESC LIMIT 1",
                (config.camera_id, zone["zone_id"], rule),
            ).fetchone()
            if row:
                event = row[0]
                c.execute("UPDATE safety_events SET condition='active',last_seen_at=? WHERE id=?", (now, event))
                if (
                    score <= json.loads(row[1]).get("evidence_score", -1)
                    and json.loads(row[1]).get("session_id") == snapshot["session_id"]
                    and c.execute("SELECT 1 FROM safety_images WHERE event_id=?", (event,)).fetchone()
                ):
                    return
            data = {
                "session_id": snapshot["session_id"],
                "source_seconds": snapshot["timestamp_seconds"],
                "track_ids": [p["track_id"] for p in positives if isinstance(p, dict) and "track_id" in p],
                "objects": objects,
                "image_width": snapshot["image_width"],
                "image_height": snapshot["image_height"],
                "rule_config": zone,
                "evidence_score": score,
                "evidence_at": now,
                "model": "fire-smoke-yolov8n" if rule in {"fire", "smoke"} else "coco-motion-v1",
                "model_sha256": getattr(self.worker, "digest", None) if rule in {"fire", "smoke"} else None,
            }
            if row:
                c.execute("UPDATE safety_events SET data=? WHERE id=?", (json.dumps(data), event))
            else:
                event = c.execute(
                    "INSERT INTO safety_events(camera_id,zone_id,rule,severity,status,condition,created_at,"
                    "last_seen_at,data) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        config.camera_id,
                        zone["zone_id"],
                        rule,
                        "danger" if rule in {"fire", "smoke", "person_lane"} else "warning",
                        "new",
                        "active",
                        now,
                        now,
                        json.dumps(data),
                    ),
                ).lastrowid
            scale = min(1, 1280 / max(frame.shape[:2]))
            image = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))))
            outline = CameraRegion(zone["zone_id"], polygon=tuple(tuple(p) for p in zone["polygon"]))
            cv2.polylines(
                image, [outline.points(image.shape[1], image.shape[0]).astype("int32")], True, (0, 80, 255), 2
            )
            for obj in objects:
                a, b, d, e = obj["bbox"]
                sx, sy = image.shape[1] / snapshot["image_width"], image.shape[0] / snapshot["image_height"]
                cv2.rectangle(image, (round(a * sx), round(b * sy)), (round(d * sx), round(e * sy)), (0, 200, 255), 2)
            cv2.putText(image, rule, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
            ok, payload = cv2.imencode(".jpg", image)
            if ok:
                digest = hashlib.sha256(payload.tobytes()).hexdigest()
                name = f"safety/{event}-{digest}.jpg"
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload.tobytes())
                c.execute(
                    "INSERT OR REPLACE INTO safety_images(event_id,path,sha256,captured_at) VALUES(?,?,?,?)",
                    (event, name, digest, now),
                )

    def events(self, camera=None, limit=50, offset=0):
        with self.store._connect() as c:
            rows = c.execute(
                "SELECT * FROM safety_events WHERE (? IS NULL OR camera_id=?) "
                "ORDER BY CASE severity WHEN 'danger' THEN 0 ELSE 1 END,id DESC LIMIT ? OFFSET ?",
                (camera, camera, limit, offset),
            )
            return [dict(r) | {"data": json.loads(r["data"])} for r in rows]

    def action(self, event, action, reviewer, note):
        if (
            action not in {"acknowledged", "resolved", "false_positive"}
            or not reviewer.strip()
            or (action == "false_positive" and not note.strip())
        ):
            raise ValueError("Action, reviewer and false-positive reason are required")
        with self.store._connect() as c:
            if not c.execute("SELECT 1 FROM safety_events WHERE id=?", (event,)).fetchone():
                raise ValueError("Event not found")
            c.execute("UPDATE safety_events SET status=? WHERE id=?", (action, event))
            c.execute(
                "INSERT INTO safety_actions(event_id,action,reviewer,note,created_at) VALUES(?,?,?,?,?)",
                (event, action, reviewer, note, datetime.now(UTC).isoformat()),
            )

    def cleanup(self):
        cutoff = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        with self.store._connect() as c:
            rows = c.execute("SELECT path FROM safety_images WHERE captured_at<?", (cutoff,)).fetchall()
            c.execute(
                "DELETE FROM safety_images WHERE captured_at<?",
                (cutoff,),
            )
        with self.store._connect() as c:
            referenced = {r[0] for r in c.execute("SELECT path FROM safety_images")}
        folder = self.root / "safety"
        if folder.exists():
            for old in folder.glob("*.jpg"):
                if old.relative_to(self.root).as_posix() not in referenced:
                    old.unlink(missing_ok=True)
        for row in rows:
            path = (self.root / row[0]).resolve()
            if path.is_relative_to(self.root.resolve()):
                path.unlink(missing_ok=True)

        if hasattr(self, "layout_cleanup"):
            self.layout_cleanup()

    def status(self):
        result = self.worker.status() if self.worker else {"ready": False, "error": "Fire model not configured"}
        with self.condition:
            return {
                **result,
                "behavior_queued": len(self.pending),
                "behavior_dropped": self.dropped,
                "behavior_error": self.behavior_error,
            }
