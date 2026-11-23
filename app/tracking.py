"""Camera-local vehicle IDs using motion prediction and global geometric assignment."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from uuid import uuid4

from app.domain import VehicleDetection


def _assignment(costs: list[list[float]]) -> list[int]:
    """Minimum-cost Hungarian assignment; requires at least as many columns as rows."""
    rows = len(costs)
    if not rows:
        return []
    columns = len(costs[0])
    u, v = [0.0] * (rows + 1), [0.0] * (columns + 1)
    p, way = [0] * (columns + 1), [0] * (columns + 1)
    for row in range(1, rows + 1):
        p[0], column = row, 0
        minimum, used = [math.inf] * (columns + 1), [False] * (columns + 1)
        while True:
            used[column] = True
            current, delta, next_column = p[column], math.inf, 0
            for candidate in range(1, columns + 1):
                if not used[candidate]:
                    value = costs[current - 1][candidate - 1] - u[current] - v[candidate]
                    if value < minimum[candidate]:
                        minimum[candidate], way[candidate] = value, column
                    if minimum[candidate] < delta:
                        delta, next_column = minimum[candidate], candidate
            for candidate in range(columns + 1):
                if used[candidate]:
                    u[p[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if p[column] == 0:
                break
        while column:
            previous = way[column]
            p[column] = p[previous]
            column = previous
    result = [-1] * rows
    for column in range(1, columns + 1):
        if p[column]:
            result[p[column] - 1] = column - 1
    return result


def _center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass
class _Track:
    track_id: int
    detection: VehicleDetection
    first_seen: float
    last_seen: float
    hits: int = 1
    velocity: tuple[float, float] = (0.0, 0.0)
    observed: bool = True
    trajectory: deque = field(default_factory=deque)
    end_reason: str | None = None
    embedding: object = None
    plate: str | None = None

    def cost(self, detection: VehicleDetection, timestamp: float) -> float:
        old, new = self.detection.bbox, detection.bbox
        if (self.detection.kind == "motorcycle") != (detection.kind == "motorcycle"):
            return 1000.0
        dt = timestamp - self.last_seen
        dx, dy = self.velocity[0] * dt, self.velocity[1] * dt
        a, b, c, d = old[0] + dx, old[1] + dy, old[2] + dx, old[3] + dy
        x, y = _center(new)
        distance = math.hypot(x - (a + c) / 2, y - (b + d) / 2) / max(1, math.hypot(c - a, d - b))
        old_area, new_area = (c - a) * (d - b), (new[2] - new[0]) * (new[3] - new[1])
        if distance > 1 or max(old_area, new_area) / min(old_area, new_area) > 4:
            return 1000.0
        overlap = max(0, min(c, new[2]) - max(a, new[0])) * max(0, min(d, new[3]) - max(b, new[1]))
        iou = overlap / (old_area + new_area - overlap)
        if iou < 0.1 and distance > 0.35:
            return 1000.0
        return 0.6 * (1 - iou) + 0.35 * distance + 0.08 * (self.detection.kind != detection.kind)

    def update(self, detection: VehicleDetection, timestamp: float) -> None:
        x, y = _center(detection.bbox)
        old_x, old_y = _center(self.detection.bbox)
        dt = timestamp - self.last_seen
        measured = ((x - old_x) / dt, (y - old_y) / dt)
        weight = 1.0 if self.hits == 1 else 0.7
        self.velocity = tuple(weight * m + (1 - weight) * v for m, v in zip(measured, self.velocity, strict=True))
        self.detection, self.last_seen, self.observed = detection, timestamp, True
        self.hits += 1
        self.trajectory.append((timestamp, x, y))

    def public(self, min_hits: int) -> dict:
        return {
            "track_id": self.track_id,
            "kind": self.detection.kind,
            "plate": self.plate,
            "bbox": list(self.detection.bbox),
            "confidence": round(self.detection.confidence, 6),
            "state": "ended"
            if self.end_reason
            else "lost"
            if not self.observed
            else ("tracked" if self.hits >= min_hits else "tentative"),
            "confirmed": self.hits >= min_hits,
            "observed": self.observed,
            "hits": self.hits,
            "first_seen_seconds": round(self.first_seen, 6),
            "last_seen_seconds": round(self.last_seen, 6),
            "trajectory": [
                {"time_seconds": round(t, 6), "x": round(x, 3), "y": round(y, 3)} for t, x, y in self.trajectory
            ],
            "end_reason": self.end_reason,
        }


class VehicleTracker:
    """Bounded, independent tracker per source. IDs never determine billing or occupancy."""

    def __init__(
        self,
        *,
        max_age: float = 3.0,
        trail_points: int = 64,
        min_hits: int = 2,
        max_tracks: int = 128,
        history_size: int = 128,
    ) -> None:
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("max_age must be positive and finite")
        if any(
            not isinstance(n, int) or not 1 <= n <= 1000
            for n in (
                trail_points,
                min_hits,
                max_tracks,
                history_size,
            )
        ):
            raise ValueError("Tracking limits must be integers between 1 and 1000")
        self.max_age, self.trail_points, self.min_hits = max_age, trail_points, min_hits
        self.max_tracks = max_tracks
        self.session_id = uuid4().hex
        self._tracks: dict[int, _Track] = {}
        self._history: deque[_Track] = deque(maxlen=history_size)
        self._next_id = 1
        self._timestamp: float | None = None
        self._size: tuple[int, int] | None = None
        self._available = False
        self._dropped = 0

    def update(
        self,
        detections: list[VehicleDetection] | None,
        *,
        timestamp: float,
        width: int,
        height: int,
        embeddings: dict | None = None,
    ) -> dict:
        """Consume one processed frame; timestamps must increase in the source time base."""
        if (
            not math.isfinite(timestamp)
            or timestamp < 0
            or (self._timestamp is not None and timestamp <= self._timestamp)
        ):
            raise ValueError("Tracking timestamps must be finite, non-negative and strictly increasing")
        if width <= 0 or height <= 0:
            raise ValueError("Tracking image dimensions must be positive")
        for detection in detections or []:
            box = detection.bbox
            if (
                len(box) != 4
                or not all(math.isfinite(v) for v in box)
                or not 0 <= box[0] < box[2] <= width
                or not 0 <= box[1] < box[3] <= height
                or not math.isfinite(detection.confidence)
                or not 0 <= detection.confidence <= 1
                or detection.kind not in {"car", "bus", "truck", "motorcycle"}
            ):
                raise ValueError("Invalid vehicle detection for tracking")
        if self._size is not None and self._size != (width, height):
            self.finish("resolution_changed")
        self._size, self._timestamp, self._available = (width, height), timestamp, detections is not None
        for track_id, track in list(self._tracks.items()):
            if timestamp - track.last_seen > self.max_age:
                self._end(track_id, "lost_timeout")
        embeddings = embeddings or {}
        incoming = sorted(detections or [], key=lambda d: d.confidence, reverse=True)[: self.max_tracks]
        self._dropped += max(0, len(detections or []) - len(incoming))
        tracks = list(self._tracks.values())
        costs = [[t.cost(d, timestamp) for d in incoming] + [0.85] * len(tracks) for t in tracks]
        for row, track in enumerate(tracks):
            for column, detection in enumerate(incoming):
                vector = embeddings.get(id(detection))
                if costs[row][column] < 0.85 and vector is not None and track.embedding is not None:
                    similarity = float(vector @ track.embedding)
                    costs[row][column] = (
                        0.7 * costs[row][column] + 0.3 * (1 - similarity) if similarity >= 0.8 else 1000.0
                    )
        used = set()
        for row, (track, column) in enumerate(zip(tracks, _assignment(costs), strict=True)):
            track.observed = False
            if 0 <= column < len(incoming) and costs[row][column] < 0.85:
                track.update(incoming[column], timestamp)
                if id(incoming[column]) in embeddings:
                    track.embedding = embeddings[id(incoming[column])]
                used.add(column)
        for column, detection in enumerate(incoming):
            if column in used:
                continue
            if len(self._tracks) >= self.max_tracks:
                self._dropped += 1
                continue
            track = _Track(self._next_id, detection, timestamp, timestamp)
            track.embedding = embeddings.get(id(detection))
            track.trajectory = deque([(timestamp, *_center(detection.bbox))], maxlen=self.trail_points)
            self._tracks[track.track_id] = track
            self._next_id += 1
        return self.snapshot()

    def _end(self, track_id: int, reason: str) -> None:
        track = self._tracks.pop(track_id)
        track.observed, track.end_reason = False, reason
        self._history.append(track)

    def finish(self, reason: str) -> None:
        """End tracks at a source discontinuity; retain bounded history without reusing IDs."""
        for track_id in list(self._tracks):
            self._end(track_id, reason)
        self._available = False

    def snapshot(self) -> dict:
        """Return detached JSON data; trajectory points are observations, never interpolations."""
        active = [track.public(self.min_hits) for track in self._tracks.values()]
        return {
            "session_id": self.session_id,
            "timestamp_seconds": self._timestamp,
            "image_width": self._size[0] if self._size else None,
            "image_height": self._size[1] if self._size else None,
            "detector_available": self._available,
            "total_created": self._next_id - 1,
            "visible_count": sum(track["observed"] for track in active),
            "active_count": len(active),
            "dropped_detections": self._dropped,
            "tracks": active,
            "recent_tracks": [track.public(self.min_hits) for track in self._history],
        }


def draw_tracks(image, snapshot: dict) -> None:
    """Draw current IDs and observed center trajectories in-place on a BGR image."""
    import cv2
    import numpy as np

    for track in snapshot["tracks"]:
        if not track["observed"]:
            continue
        track_id = track["track_id"]
        color = (60 + track_id * 67 % 196, 60 + track_id * 113 % 196, 60 + track_id * 157 % 196)
        x1, y1, x2, y2 = [round(v) for v in track["bbox"]]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"ID {track_id} {track['kind']}" + (" ?" if not track["confirmed"] else "")
        cv2.putText(image, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        points = np.array([(round(p["x"]), round(p["y"])) for p in track["trajectory"]], dtype=np.int32)
        if len(points) > 1:
            cv2.polylines(image, [points], False, color, 2)
        cv2.circle(image, tuple(points[-1]), 4, color, -1)
