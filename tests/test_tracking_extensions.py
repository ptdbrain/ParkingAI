from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cameras import CameraConfig, CameraService
from app.config import Settings
from app.domain import ANPRResult, PlateRecognition, VehicleDetection
from app.main import PipelineProvider, create_app
from app.parking import ParkingStore
from app.regions import CameraRegion, plate_region
from app.track_archive import TrackArchive
from app.track_enrichment import TrackEnrichment
from app.tracking import VehicleTracker
from app.workspace_backup import create_backup, restore_backup


@pytest.mark.parametrize(
    "points",
    [
        ((0, 0), (1, 1), (0, 1), (1, 0)),
        ((0, 0), (0, 0), (1, 1)),
        ((0, 0), (1, 0), (0.2, 0.2), (0, 1)),
        ((0, 0), (float("nan"), 0), (1, 1)),
    ],
)
def test_invalid_polygon(points):
    with pytest.raises(ValueError):
        CameraRegion("A", polygon=points).validate()


def test_polygon_uses_actual_shape_and_boundary_has_one_owner():
    a = CameraRegion("A", polygon=((0, 0), (1, 0), (0, 1)))
    b = CameraRegion("B", polygon=((1, 0), (1, 1), (0, 1)))
    a.validate()
    b.validate()
    assert not a.overlaps(b)
    assert not a.contains(0.9, 0.9) and b.contains(0.9, 0.9)
    plate = PlateRecognition([45, 45, 55, 55], 0.9, "30A12345", 0.9, "fake", "fake")
    assert plate_region([b, a], plate, 100, 100) == "A"
    assert not a.vehicle_overlap([80, 80, 95, 95], 100, 100)


def fixture(tmp_path):
    settings = replace(
        Settings(),
        parking_database_path=tmp_path / "db.sqlite3",
        camera_media_root=tmp_path,
        ocr_review_root=tmp_path / "media",
        enrichment_enabled=False,
        api_key="unit-key",
    )
    store = ParkingStore(settings.parking_database_path)
    return settings, store


def test_polygon_roundtrip_and_upload(tmp_path):
    settings, store = fixture(tmp_path)
    store.create_spot("A", "A", (0, 0, 100, 100))
    service = CameraService(store, PipelineProvider(settings), settings)
    region = CameraRegion("A", polygon=((0, 0), (1, 0), (0, 1)))
    config = CameraConfig("c", "c", "webcam", "0", (region,))
    service.save(config)
    assert service.registry.get("c").regions == (region,)
    result = ANPRResult(100, 100, 1, [], [VehicleDetection([80, 80, 95, 95], 0.9, "car")])
    service.observe_upload(config, result)
    assert store.dashboard_spots()[0]["status"] == "empty"
    service.shutdown()


def test_archive_preserves_points_and_images_and_backup(tmp_path):
    settings, store = fixture(tmp_path)
    archive = TrackArchive(store, settings.ocr_review_root)
    tracker = VehicleTracker()
    archive.start_run(CameraConfig("c", "c", "webcam", "0", ()), tracker.session_id)
    try:
        for i in range(4):
            snapshot = tracker.update(
                [VehicleDetection([10 + i, 10, 90 + i, 90], 0.9, "car")], timestamp=i, width=200, height=200
            )
            archive.submit(snapshot, {1: np.full((80, 80, 3), i, np.uint8)})
        tracker.finish("stopped")
        archive.submit(tracker.snapshot(), end="stopped")
        archive.queue.join()
        assert len(archive.points(tracker.session_id, 1)) == 4
        assert archive.image(tracker.session_id, 1).is_file()
        assert archive.runs()[0]["status"] == "stopped"
        backup = tmp_path / "backup.zip"
        create_backup(settings.parking_database_path, settings.ocr_review_root, backup)
        restore_backup(backup, tmp_path / "restore")
        assert list((tmp_path / "restore" / "media" / "tracking").rglob("*.jpg"))
    finally:
        archive.shutdown()


def test_archive_startup_marks_interrupted_and_retention(tmp_path):
    settings, store = fixture(tmp_path)
    archive = TrackArchive(store, settings.ocr_review_root)
    archive.start_run(CameraConfig("c", "c", "webcam", "0", ()), "old")
    archive.shutdown()
    archive.startup()
    assert archive.run("old")["status"] == "interrupted"
    with store._connect() as c:
        c.execute("UPDATE tracking_runs SET started_at='2000-01-01'")
    archive.cleanup()
    assert archive.runs() == []


def test_archive_api_auth_range_changed_source_and_filters(tmp_path):
    settings, store = fixture(tmp_path)
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"0123456789")
    app = create_app(PipelineProvider(settings), store)
    headers = {"X-API-Key": "unit-key"}
    with TestClient(app) as client:
        archive = app.state.cameras.archive
        archive.start_run(CameraConfig("c", "c", "file", "clip.mp4", ()), "session", source)
        assert client.get("/tracking/runs").status_code == 401
        assert len(client.get("/tracking/runs?camera_id=c", headers=headers).json()) == 1
        assert client.get("/tracking/runs?camera_id=other", headers=headers).json() == []
        assert client.get("/tracking/runs?since=2099", headers=headers).json() == []
        assert client.get("/tracking/runs?plate=UNKNOWN", headers=headers).json() == []
        response = client.get("/tracking/runs/session/video", headers={**headers, "Range": "bytes=2-5"})
        assert response.status_code == 206 and response.content == b"2345"
        source.write_bytes(b"changed")
        assert client.get("/tracking/runs/session/video", headers=headers).status_code == 409
        assert "source" not in client.get("/tracking/runs/session", headers=headers).json()
        assert client.get("/tracking/runs/missing/tracks", headers=headers).status_code == 404


def test_reid_mismatch_cannot_inherit_id_and_failure_falls_back():
    tracker = VehicleTracker()
    first = VehicleDetection([10, 10, 90, 90], 0.9, "car")
    tracker.update([first], timestamp=0, width=200, height=200, embeddings={id(first): np.array([1.0, 0.0])})
    other = VehicleDetection([12, 10, 92, 90], 0.9, "car")
    snapshot = tracker.update([other], timestamp=1, width=200, height=200, embeddings={id(other): np.array([0.0, 1.0])})
    assert snapshot["total_created"] == 2
    assert tracker.update([other], timestamp=2, width=200, height=200)["total_created"] == 2


def test_best_crop_is_saved_when_confirmed_and_reid_calls_are_bounded():
    class Model:
        def __init__(self):
            self.calls = 0

        def embed(self, image):
            self.calls += 1
            return np.array([1.0, 0.0])

    model = Model()
    enricher = TrackEnrichment(model)
    frame = np.zeros((300, 600, 3), np.uint8)
    detections = [VehicleDetection([i * 80, 10, i * 80 + 70, 100], 0.9, "car") for i in range(6)]
    tracker = VehicleTracker()
    embeddings = enricher.embeddings(tracker, detections, frame, 0)
    assert model.calls == 4
    first = tracker.update(detections, timestamp=0, width=600, height=300, embeddings=embeddings)
    assert enricher.update(first, frame, [], lambda p: False) == {}
    second = tracker.update(detections, timestamp=0.5, width=600, height=300)
    assert len(enricher.update(second, frame, [], lambda p: False)) == 4
    assert len(enricher.update(second, frame, [], lambda p: False)) == 2


def test_archive_backpressure_is_reported_without_blocking(tmp_path):
    settings, store = fixture(tmp_path)
    archive = TrackArchive(store, settings.ocr_review_root)
    snapshot = {"session_id": "gap-fixture"}
    for _ in range(65):
        archive.submit(snapshot)
    assert archive.queue.qsize() == 64
    assert archive.errors == 1 and "gap-fixture" in archive.gaps


def test_polygon_rejects_star_with_consistent_turn_sign():
    import math

    points = [(0.5 + 0.4 * math.cos(i * 2 * math.pi / 5), 0.5 + 0.4 * math.sin(i * 2 * math.pi / 5)) for i in range(5)]
    with pytest.raises(ValueError):
        CameraRegion("A", polygon=tuple(points[i] for i in [0, 2, 4, 1, 3])).validate()
