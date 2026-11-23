"""Bounded best-view selection and optional appearance measurements per camera."""

import math

import cv2


class TrackEnrichment:
    def __init__(self, reidentifier=None):
        self.reidentifier = reidentifier
        self.best = {}
        self.plates = {}
        self.errors = 0
        self.retry_after = 0
        self.persisted = {}

    @staticmethod
    def crop(frame, box, confidence):
        a, b, c, d = [round(v) for v in box]
        crop = frame[b:d, a:c]
        if crop.shape[0] < 64 or crop.shape[1] < 64:
            return None
        gray = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2GRAY)
        score = confidence * math.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())
        score *= math.sqrt(crop.shape[0] * crop.shape[1] / (frame.shape[0] * frame.shape[1]))
        if a <= 0 or b <= 0 or c >= frame.shape[1] or d >= frame.shape[0]:
            score *= 0.5
        return crop, score

    def embeddings(self, tracker, detections, frame, timestamp):
        if self.reidentifier is None or timestamp < self.retry_after:
            return {}
        candidates = []
        for detection in detections or []:
            if detection.kind == "motorcycle":
                continue
            matches = [t for t in tracker._tracks.values() if t.cost(detection, timestamp) < 0.85]
            ambiguous = len(matches) > 1
            if ambiguous or not matches or any(t.embedding is None for t in matches):
                candidates.append((ambiguous, detection.confidence, detection))
        result = {}
        for _, _, detection in sorted(candidates, key=lambda item: item[:2], reverse=True)[:4]:
            item = self.crop(frame, detection.bbox, detection.confidence)
            if item is None:
                continue
            try:
                result[id(detection)] = self.reidentifier.embed(item[0])
            except Exception:
                self.errors += 1
                self.retry_after = timestamp + 30
                break
        return result

    def update(self, snapshot, frame, plates, readable):
        alive = {t["track_id"] for t in snapshot["tracks"]}
        self.best = {k: v for k, v in self.best.items() if k in alive}
        self.plates = {k: v for k, v in self.plates.items() if k in alive}
        self.persisted = {k: v for k, v in self.persisted.items() if k in alive}
        images = {}
        visible = [t for t in snapshot["tracks"] if t["observed"]]
        assignments = {}
        for plate in plates:
            if not readable(plate):
                continue
            x, y = (plate.bbox[0] + plate.bbox[2]) / 2, (plate.bbox[1] + plate.bbox[3]) / 2
            eligible = [t for t in visible if t["bbox"][0] <= x <= t["bbox"][2] and t["bbox"][1] <= y <= t["bbox"][3]]
            if eligible:
                owner = min(eligible, key=lambda t: (t["bbox"][2] - t["bbox"][0]) * (t["bbox"][3] - t["bbox"][1]))
                assignments[owner["track_id"]] = plate.text
        for track in visible:
            key, now = track["track_id"], snapshot["timestamp_seconds"]
            text = assignments.get(key)
            previous, count = self.plates.get(key, (None, 0))
            count = count + 1 if text and text == previous else 1 if text else 0
            self.plates[key] = text, count
            track["plate"] = text if count >= 2 else track.get("plate")
            old = self.best.get(key)
            if old and now - old[0] < 1:
                continue
            item = self.crop(frame, track["bbox"], track["confidence"])
            if item is None:
                continue
            crop, score = item
            if old and score <= old[1]:
                self.best[key] = (now, old[1], old[2])
                continue
            scale = min(1, 512 / max(crop.shape[:2]))
            crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)))
            self.best[key] = now, score, crop

        candidates = [
            t
            for t in visible
            if t["confirmed"]
            and t["track_id"] in self.best
            and (t["track_id"] not in self.persisted or self.best[t["track_id"]][1] > self.persisted[t["track_id"]])
        ]
        for track in sorted(candidates, key=lambda t: self.best[t["track_id"]][1], reverse=True)[:4]:
            key = track["track_id"]
            images[key] = self.best[key][2]
            self.persisted[key] = self.best[key][1]
        return images
