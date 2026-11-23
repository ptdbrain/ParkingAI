"""Latest-frame fire/smoke inference, independent of ANPR and VLM queues."""

import hashlib
import threading
import time
from pathlib import Path

import cv2


class SafetyWorker:
    def __init__(self, safety, weights):
        self.safety, self.weights = safety, Path(weights)
        self.lock = threading.Condition()
        self.pending = {}
        self.last = {}
        self.model = None
        self.error = None
        self.processed = self.dropped = 0
        self.closed = False
        self.thread = None

    def load(self):
        with self.lock:
            if self.model is None:
                if not self.weights.is_file():
                    raise ValueError("Install the fire/smoke checkpoint first")
                from ultralytics import YOLO

                model = YOLO(str(self.weights))
                if model.names != {0: "smoke", 1: "fire"}:
                    raise ValueError("Expected smoke=0 and fire=1 model classes")
                self.digest = hashlib.sha256(self.weights.read_bytes()).hexdigest()
                self.model = model
                self.error = None
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True, name="safety-inference")
                self.thread.start()

    def submit(self, config, snapshot, frame):
        if not any(
            z.get("enabled", True) and {"fire", "smoke"}.intersection(z["rules"])
            for z in self.safety.zones(config.camera_id)
        ):
            return
        with self.lock:
            key = config.camera_id
            t = snapshot["timestamp_seconds"]
            old = self.last.get(key)
            if old and old[0] == snapshot["session_id"] and t - old[1] < 1:
                return
            self.last[key] = (snapshot["session_id"], t)
            if key in self.pending:
                self.dropped += 1
            if len(self.pending) >= 8 and key not in self.pending:
                self.dropped += 1
                return
            scale = min(1, 1280 / max(frame.shape[:2]))
            image = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
            snapshot = {**snapshot, "image_width": image.shape[1], "image_height": image.shape[0], "tracks": []}
            self.pending[key] = (config, snapshot, image, time.monotonic())
            self.lock.notify()

    def _run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.closed or self.pending)
                if self.closed:
                    return
                key = next(iter(self.pending))
                config, snapshot, frame, stamp = self.pending.pop(key)
            try:
                if self.model is None:
                    raise RuntimeError("Fire model unavailable")
                result = self.model.predict(frame, imgsz=640, conf=0.5, device="cpu", verbose=False)[0]
                boxes = result.boxes
                hazards = [
                    {"bbox": box, "confidence": score, "kind": self.model.names[int(kind)]}
                    for box, score, kind in zip(
                        boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist(), strict=True
                    )
                ]
                # Late results after a source stop/restart must not reopen an event.
                with self.safety.lock:
                    if self.safety.sources.get(config.camera_id) != snapshot["session_id"]:
                        self.dropped += 1
                        continue
                    self.safety.evaluate(config, snapshot, frame, hazards=hazards)
                self.processed += 1
                self.error = None
                self.latency_ms = round((time.monotonic() - stamp) * 1000, 2)
            except Exception as exc:
                self.error = type(exc).__name__
                self.safety.unavailable(config.camera_id, {"smoke", "fire"})

    def status(self):
        with self.lock:
            return {
                "ready": self.model is not None and self.error is None,
                "error": self.error,
                "queued": len(self.pending),
                "processed": self.processed,
                "dropped": self.dropped,
                "latency_ms": getattr(self, "latency_ms", None),
            }

    def shutdown(self):
        with self.lock:
            self.closed = True
            self.pending.clear()
            self.lock.notify_all()
        if self.thread:
            self.thread.join(timeout=15)
