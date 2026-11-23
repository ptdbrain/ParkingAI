import itertools
import json
import random

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.domain import VehicleDetection
from app.tracking import VehicleTracker, _assignment, draw_tracks
from scripts.track_video import track_video


def vehicle(x, y=50, *, kind="car", confidence=0.9):
    return VehicleDetection([x, y, x + 40, y + 30], confidence, kind)


def update(tracker, vehicles, t):
    return tracker.update(vehicles, timestamp=t, width=640, height=480)


def test_ids_follow_motion_through_crossing_and_detection_reordering():
    tracker = VehicleTracker()
    for step in range(7):
        detections = [vehicle(40 + step * 20), vehicle(240 - step * 20, 55)]
        if step % 2:
            detections.reverse()
        snapshot = update(tracker, detections, step * 0.5)
        by_id = {t["track_id"]: t for t in snapshot["tracks"]}
        assert len(by_id) == 2
        assert by_id[1]["bbox"][0] == 40 + step * 20
        assert by_id[2]["bbox"][0] == 240 - step * 20
    assert snapshot["total_created"] == 2
    assert all(t["confirmed"] and len(t["trajectory"]) == 7 for t in snapshot["tracks"])


def test_short_occlusion_and_detector_failure_keep_id_without_fabricated_points():
    tracker = VehicleTracker(max_age=3)
    update(tracker, [vehicle(40)], 0)
    update(tracker, [vehicle(60)], 0.5)
    missing = update(tracker, None, 1)
    assert not missing["detector_available"]
    assert missing["visible_count"] == 0
    assert missing["tracks"][0]["state"] == "lost"
    assert len(missing["tracks"][0]["trajectory"]) == 2
    empty = update(tracker, [], 1.5)
    assert empty["detector_available"]
    restored = update(tracker, [vehicle(120)], 2)
    assert restored["tracks"][0]["track_id"] == 1
    assert len(restored["tracks"][0]["trajectory"]) == 3


def test_long_gap_does_not_reuse_id_even_if_box_is_identical():
    tracker = VehicleTracker(max_age=1)
    update(tracker, [vehicle(40)], 0)
    snapshot = update(tracker, [vehicle(40)], 2)
    assert snapshot["tracks"][0]["track_id"] == 2
    assert snapshot["recent_tracks"][0]["end_reason"] == "lost_timeout"


def test_camera_sessions_are_independent_and_discontinuities_end_tracks():
    a, b = VehicleTracker(), VehicleTracker()
    assert a.session_id != b.session_id
    update(a, [vehicle(10)], 0)
    update(b, [vehicle(10)], 0)
    a.finish("source_disconnected")
    assert not a.snapshot()["tracks"]
    assert b.snapshot()["visible_count"] == 1
    assert update(a, [vehicle(10)], 1)["tracks"][0]["track_id"] == 2
    resized = a.update([vehicle(10)], timestamp=2, width=1280, height=720)
    assert resized["tracks"][0]["track_id"] == 3
    assert resized["recent_tracks"][-1]["end_reason"] == "resolution_changed"


def test_distant_or_incompatible_vehicle_does_not_inherit_id():
    tracker = VehicleTracker()
    update(tracker, [vehicle(10)], 0)
    snapshot = update(tracker, [vehicle(500), vehicle(10, kind="motorcycle")], 0.5)
    assert snapshot["total_created"] == 3
    assert snapshot["tracks"][0]["state"] == "lost"


def test_tracker_memory_and_serialization_are_bounded():
    tracker = VehicleTracker(trail_points=3, max_tracks=2, history_size=2, max_age=1)
    for i in range(20):
        snapshot = update(tracker, [vehicle(10 + i), vehicle(200 + i), vehicle(400)], i * 0.1)
        assert snapshot["active_count"] <= 2
        assert all(len(t["trajectory"]) <= 3 for t in snapshot["tracks"])
    assert snapshot["dropped_detections"] > 0
    for i in range(3):
        update(tracker, [vehicle(10)], 10 + i * 2)
    assert len(tracker.snapshot()["recent_tracks"]) == 2
    detached = tracker.snapshot()
    detached["tracks"][0]["trajectory"].clear()
    assert tracker.snapshot()["tracks"][0]["trajectory"]
    json.dumps(tracker.snapshot(), allow_nan=False)


@pytest.mark.parametrize("timestamp", [-1, 0, float("nan"), float("inf")])
def test_invalid_time_cannot_mutate_tracker(timestamp):
    tracker = VehicleTracker()
    before = update(tracker, [vehicle(10)], 0)
    with pytest.raises(ValueError, match="timestamps"):
        update(tracker, [], timestamp)
    assert tracker.snapshot() == before


def test_invalid_detection_cannot_mutate_tracker_and_drawing_uses_observations():
    tracker = VehicleTracker()
    before = update(tracker, [vehicle(10)], 0)
    with pytest.raises(ValueError, match="detection"):
        update(tracker, [vehicle(-1)], 1)
    assert tracker.snapshot() == before
    image = np.zeros((480, 640, 3), np.uint8)
    draw_tracks(image, before)
    assert np.count_nonzero(image) > 0
    missing = update(tracker, [], 1)
    blank = np.zeros_like(image)
    draw_tracks(blank, missing)
    assert not np.any(blank)


def test_global_assignment_matches_exhaustive_minimum_instead_of_greedy():
    rng = random.Random(7)
    for rows in range(1, 5):
        costs = [[rng.random() for _ in range(rows + 1)] for _ in range(rows)]
        assignment = _assignment(costs)
        actual = sum(costs[row][column] for row, column in enumerate(assignment))
        expected = min(sum(costs[row][column] for row, column in enumerate(columns))
                       for columns in itertools.permutations(range(rows + 1), rows))
        assert actual == pytest.approx(expected)


def test_video_export_uses_source_time_and_preserves_existing_output(tmp_path):
    source = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 100))
    assert writer.isOpened()
    for i in range(8):
        frame = np.zeros((100, 160, 3), np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 40), (50 + i * 5, 70), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    class FixtureDetector:
        def detect(self, frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            points = cv2.findNonZero((gray > 180).astype(np.uint8))
            x, y, w, h = cv2.boundingRect(points)
            return [VehicleDetection([x, y, x + w, y + h], 1.0, "car")]

    output = tmp_path / "export"
    summary = track_video(source, output, FixtureDetector(), Settings(), every_nth=2)
    assert summary["processed_frames"] == 4 and summary["tracker"]["total_created"] == 1
    records = [json.loads(line) for line in (output / "tracks.jsonl").read_text().splitlines()]
    assert [r["timestamp_seconds"] for r in records] == pytest.approx([0, 0.2, 0.4, 0.6])
    assert len(records[-1]["tracks"][0]["trajectory"]) == 4
    capture = cv2.VideoCapture(str(output / "tracked.mp4"))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5)
    finally:
        capture.release()
    original = (output / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        track_video(source, output, FixtureDetector(), Settings())
    assert (output / "summary.json").read_bytes() == original
