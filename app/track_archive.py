"""Bounded background persistence of camera-local trajectories and representative images."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class TrackArchive:
    def __init__(self, store, media_root):
        self.store = store
        self.root = Path(media_root)
        self.queue = queue.Queue(maxsize=64)
        self.lock = threading.Lock()
        self.gaps = set()
        self.errors = 0
        self.thread = None
        self._ended = {}
        self._writes = 0
        with store._connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS tracking_runs (
              session_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, name TEXT NOT NULL,
              source_type TEXT NOT NULL, source TEXT, source_sha TEXT,
              started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL, gaps INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS tracking_tracks (
              session_id TEXT NOT NULL REFERENCES tracking_runs ON DELETE CASCADE, track_id INTEGER NOT NULL,
              data TEXT NOT NULL, PRIMARY KEY(session_id,track_id));
            CREATE TABLE IF NOT EXISTS tracking_points (
              session_id TEXT NOT NULL, track_id INTEGER NOT NULL, time REAL NOT NULL, data TEXT NOT NULL,
              PRIMARY KEY(session_id,track_id,time),
              FOREIGN KEY(session_id,track_id) REFERENCES tracking_tracks ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS tracking_images (
              session_id TEXT NOT NULL, track_id INTEGER NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
              PRIMARY KEY(session_id,track_id),
              FOREIGN KEY(session_id,track_id) REFERENCES tracking_tracks ON DELETE CASCADE);
            CREATE INDEX IF NOT EXISTS tracking_runs_camera ON tracking_runs(camera_id,started_at);
            """)

        with store._connect() as c:
            columns = {r[1] for r in c.execute("PRAGMA table_info(tracking_runs)")}
            for name, kind in (("source_fps", "REAL"), ("last_frame_index", "INTEGER")):
                if name not in columns:
                    c.execute(f"ALTER TABLE tracking_runs ADD COLUMN {name} {kind}")

    def startup(self):
        with self.store._connect() as c:
            c.execute(
                "UPDATE tracking_runs SET status='interrupted',ended_at=? WHERE status='running'",
                (datetime.now(UTC).isoformat(),),
            )
        self.cleanup()

    def start_run(self, config, session, path=None):
        with self.store._connect() as c:
            c.execute(
                "INSERT INTO tracking_runs(session_id,camera_id,name,source_type,source,source_sha,"
                "started_at,ended_at,status,gaps) "
                "VALUES(?,?,?,?,?,?,?,?,?,0)",
                (
                    session,
                    config.camera_id,
                    config.name,
                    config.source_type,
                    config.source if path else None,
                    fingerprint(path) if path else None,
                    datetime.now(UTC).isoformat(),
                    None,
                    "running",
                ),
            )
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name="track-archive", daemon=True)
                self.thread.start()

    def submit(self, snapshot, images=None, end=None):
        try:
            self.queue.put_nowait((snapshot, images or {}, end))
        except queue.Full:
            with self.lock:
                self.gaps.add(snapshot["session_id"])
                self.errors += 1

    def _run(self):
        while True:
            batch = [self.queue.get()]
            deadline = time.monotonic() + 1
            while batch[-1] is not None and not batch[-1][2] and len(batch) < 64:
                try:
                    batch.append(self.queue.get(timeout=max(0.001, deadline - time.monotonic())))
                except queue.Empty:
                    break
                if time.monotonic() >= deadline:
                    break
            try:
                with self.store._connect():
                    for item in batch:
                        if item is not None:
                            self._write(*item)
                if self._writes % 60 == 0 or any(item and item[2] for item in batch):
                    self.cleanup()
            except Exception:
                logger.exception("Tracking archive write failed")
                with self.lock:
                    self.gaps.update(item[0]["session_id"] for item in batch if item is not None)
                    self.errors += 1
            finally:
                for _ in batch:
                    self.queue.task_done()
            if any(item is None for item in batch):
                return

    def _write(self, snapshot, images, end):
        session = snapshot["session_id"]
        with self.store._connect() as c:
            previous = self._ended.get(session, set())
            ended = {t["track_id"] for t in snapshot["recent_tracks"]}
            self._ended[session] = ended
            for track in snapshot["tracks"] + [t for t in snapshot["recent_tracks"] if t["track_id"] not in previous]:
                key = session, track["track_id"]
                data = {k: v for k, v in track.items() if k != "trajectory"}
                data.update(image_width=snapshot["image_width"], image_height=snapshot["image_height"])
                c.execute(
                    "INSERT INTO tracking_tracks VALUES(?,?,?) ON CONFLICT(session_id,track_id) "
                    "DO UPDATE SET data=json_patch(tracking_tracks.data,excluded.data)",
                    (*key, json.dumps(data)),
                )
                for point in track["trajectory"][-1:] if track["observed"] else []:
                    c.execute(
                        "INSERT OR IGNORE INTO tracking_points VALUES(?,?,?,?)",
                        (*key, point["time_seconds"], json.dumps({**point, "bbox": track["bbox"]})),
                    )
                if track["track_id"] in images:
                    ok, payload = cv2.imencode(".jpg", images[track["track_id"]])
                    if ok:
                        digest = hashlib.sha256(payload.tobytes()).hexdigest()
                        relative = f"tracking/{session}/{track['track_id']}-{digest}.jpg"
                        path = self.root / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(payload.tobytes())
                        c.execute("INSERT OR REPLACE INTO tracking_images VALUES(?,?,?,?)", (*key, relative, digest))
            if "source_fps" in snapshot:
                c.execute(
                    "UPDATE tracking_runs SET source_fps=?,last_frame_index=? WHERE session_id=?",
                    (snapshot["source_fps"], snapshot["frame_index"], session),
                )
            with self.lock:
                gap = session in self.gaps
            c.execute("UPDATE tracking_runs SET gaps=MAX(gaps,?) WHERE session_id=?", (int(gap), session))
            if end:
                c.execute(
                    "UPDATE tracking_runs SET status=?,ended_at=? WHERE session_id=?",
                    (end, datetime.now(UTC).isoformat(), session),
                )
        self._writes += 1
        if end:
            self._ended.pop(session, None)

    def shutdown(self):
        if self.thread and self.thread.is_alive():
            self.queue.put(None)
            self.thread.join()
            self.thread = None
        with self.store._connect() as c:
            for session in self.gaps:
                c.execute("UPDATE tracking_runs SET gaps=1 WHERE session_id=?", (session,))

    def cleanup(self):
        cutoff = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        with self.store._connect() as c:
            c.execute("DELETE FROM tracking_runs WHERE ended_at IS NOT NULL AND started_at<?", (cutoff,))
            while c.execute("SELECT COUNT(*) FROM tracking_points").fetchone()[0] > 500000:
                row = c.execute(
                    "SELECT session_id FROM tracking_runs WHERE ended_at IS NOT NULL ORDER BY started_at LIMIT 1"
                ).fetchone()
                if not row:
                    c.execute("UPDATE tracking_runs SET gaps=1 WHERE status='running'")
                    c.execute(
                        "DELETE FROM tracking_points WHERE rowid IN "
                        "(SELECT rowid FROM tracking_points ORDER BY time LIMIT 10000)"
                    )
                    continue
                c.execute("DELETE FROM tracking_runs WHERE session_id=?", (row[0],))
            referenced = {r[0] for r in c.execute("SELECT path FROM tracking_images")}
        folder = self.root / "tracking"
        files = list(folder.rglob("*.jpg")) if folder.exists() else []
        for path in files:
            if path.relative_to(self.root).as_posix() not in referenced:
                path.unlink(missing_ok=True)
        # Evict closed runs until representative media fits the budget.
        total = sum(p.stat().st_size for p in files if p.exists())
        if total > 1024**3:
            with self.store._connect() as c:
                row = c.execute(
                    "SELECT session_id FROM tracking_runs WHERE ended_at IS NOT NULL ORDER BY started_at LIMIT 1"
                ).fetchone()
                if row:
                    c.execute("DELETE FROM tracking_runs WHERE session_id=?", (row[0],))
                else:
                    return
            self.cleanup()

    def runs(self, camera_id=None, limit=50, offset=0, since=None, until=None, plate=None):
        with self.store._connect() as c:
            rows = c.execute(
                "SELECT session_id,camera_id,name,source_type,started_at,ended_at,status,gaps "
                "FROM tracking_runs WHERE (? IS NULL OR camera_id=?) "
                "AND (? IS NULL OR started_at>=?) AND (? IS NULL OR started_at<=?) "
                "AND (? IS NULL OR EXISTS(SELECT 1 FROM tracking_tracks t "
                "WHERE t.session_id=tracking_runs.session_id AND json_extract(t.data,'$.plate') LIKE ?)) "
                "ORDER BY started_at DESC LIMIT ? OFFSET ?",
                (camera_id, camera_id, since, since, until, until, plate, f"%{plate}%", limit, offset),
            )
            return [dict(r) for r in rows]

    def run(self, session):
        with self.store._connect() as c:
            row = c.execute("SELECT * FROM tracking_runs WHERE session_id=?", (session,)).fetchone()
        if row is None:
            raise ValueError("Tracking session not found")
        return dict(row)

    def tracks(self, session, limit=100, offset=0):
        self.run(session)
        with self.store._connect() as c:
            return [
                json.loads(r[0])
                for r in c.execute(
                    "SELECT data FROM tracking_tracks WHERE session_id=? ORDER BY track_id LIMIT ? OFFSET ?",
                    (session, limit, offset),
                )
            ]

    def points(self, session, track, offset=0, limit=1000):
        self.run(session)
        with self.store._connect() as c:
            return [
                json.loads(r[0])
                for r in c.execute(
                    "SELECT data FROM tracking_points WHERE session_id=? AND track_id=? ORDER BY time LIMIT ? OFFSET ?",
                    (session, track, limit, offset),
                )
            ]

    def image(self, session, track):
        with self.store._connect() as c:
            row = c.execute(
                "SELECT path,sha256 FROM tracking_images WHERE session_id=? AND track_id=?", (session, track)
            ).fetchone()
        if not row:
            raise ValueError("Representative image not found")
        path = (self.root / row[0]).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file() or fingerprint(path) != row[1]:
            raise ValueError("Representative image missing or changed")
        return path
