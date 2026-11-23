import time
from dataclasses import replace

import numpy as np
import pytest

from app.cameras import CameraConfig, CameraRegion, CameraService
from app.config import Settings
from app.domain import ANPRResult, PlateRecognition, VehicleDetection
from app.main import PipelineProvider
from app.parking import ParkingStore


def result(text="30A12345", score=0.95):
    return ANPRResult(640, 480, 1, [PlateRecognition([200, 200, 240, 240], score, text, score, "test", "test")])


class FakePipeline:
    def recognize(self, image):
        return result()


@pytest.fixture
def setup(tmp_path):
    store = ParkingStore(tmp_path / "test.db")
    store.create_spot("A", "A", (0, 0, 100, 100))
    store.assign_vehicle("A", "30A12345", "Toyota")
    store.create_spot("B", "B", (100, 0, 200, 100))
    store.assign_vehicle("B", "51B99999", "Honda")
    settings = Settings(camera_media_root=tmp_path, camera_interval=0.001, enrichment_enabled=False)
    provider = PipelineProvider(settings)
    provider._pipeline = FakePipeline()
    service = CameraService(store, provider, settings)
    config = CameraConfig("north", "North", "webcam", "0", (CameraRegion("A", (0, 0, 1, 1)),))
    return store, service, config


def test_configuration_survives_restart_and_excludes_credentials(setup):
    store, service, config = setup
    config = replace(config, source_type="stream", source="rtsp://user:secret@localhost:554/live?token=hidden")
    service.save(config)
    public = CameraService(store, service.provider, service.settings).list()[0]
    assert public["source"] == "rtsp://localhost:554/live"
    assert service.registry.get("north").source == config.source
    assert "secret" not in str(public)
    assert "hidden" not in str(public)


def test_spot_cannot_be_observed_by_two_cameras(setup):
    _, service, config = setup
    service.save(config)
    with pytest.raises(ValueError, match="another camera"):
        service.save(replace(config, camera_id="south"))
    assert len(service.list()) == 1


@pytest.mark.parametrize("bbox", [(0, 0, 0, 1), (-0.1, 0, 1, 1), (0, 0, 1.1, 1), (0, 0, float("nan"), 1)])
def test_region_validation(setup, bbox):
    _, service, config = setup
    with pytest.raises(ValueError):
        service.save(replace(config, regions=(CameraRegion("A", bbox),)))


def test_region_overlap_rejected_but_touching_regions_allowed(setup):
    _, service, config = setup
    with pytest.raises(ValueError, match="overlap"):
        service.save(replace(config, regions=(CameraRegion("A", (0, 0, 0.6, 1)), CameraRegion("B", (0.5, 0, 1, 1)))))
    service.save(replace(config, regions=(CameraRegion("A", (0, 0, 0.5, 1)), CameraRegion("B", (0.5, 0, 1, 1)))))


def test_video_path_cannot_escape_media_root(setup, tmp_path):
    _, service, config = setup
    with pytest.raises(ValueError, match="CAMERA_MEDIA_ROOT"):
        service.save(replace(config, source_type="file", source="../private.mp4"))
    with pytest.raises(ValueError, match="CAMERA_MEDIA_ROOT"):
        service.save(replace(config, source_type="file", source="missing.mp4"))
    (tmp_path / "clip.mp4").write_bytes(b"fake")
    service.save(replace(config, source_type="file", source="clip.mp4"))


def test_temporal_confirmation_and_camera_scoping(setup):
    store, service, config = setup
    store.simulate_observation("B")
    streaks = {}
    service._observe(config, result(), streaks)
    service._observe(config, result(), streaks)
    assert store.active_session("A") is None
    assert store.dashboard_spots()[1]["status"] == "occupied"
    confirmed = service._observe(config, result(), streaks)
    assert confirmed[0][1] == "30A12345"
    assert store.active_session("A") is not None
    assert store.observation_history(plate="30A12345")[0]["source_id"] == "north"


def test_unstable_reads_reset_confirmation(setup):
    store, service, config = setup
    streaks = {}
    for text in ("30A12345", "51B99999", "30A12345", "51B99999"):
        service._observe(config, result(text), streaks)
    assert store.active_session("A") is None
    assert not store.list_alerts()


def test_single_frame_upload_uses_regions_without_clearing_other_camera(setup):
    store, service, config = setup
    store.simulate_observation("B")
    service.observe_upload(config, result())
    assert [s["status"] for s in store.dashboard_spots()] == ["occupied", "occupied"]


class FakeCapture:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 25

    def read(self):
        time.sleep(0.005)
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


def test_worker_start_snapshot_stop_and_session_survival(setup):
    store, service, config = setup
    capture = FakeCapture()
    service.capture_factory = lambda config: capture
    service.save(config)
    try:
        service.start("north")
        deadline = time.monotonic() + 3
        while store.active_session("A") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert store.active_session("A") is not None
        deadline = time.monotonic() + 3
        while service.snapshot("north") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.snapshot("north").startswith(b"\xff\xd8")
        with pytest.raises(ValueError, match="Stop"):
            service.save(config)
        with pytest.raises(ValueError, match="Stop"):
            service.observe_upload(config, result())
    finally:
        service.stop("north")
    assert capture.released
    assert service.status("north")["state"] == "stopped"
    assert store.dashboard_spots()[0]["status"] == "unknown"
    assert store.active_session("A") is not None
    service.delete("north")
    assert not service.list()


def test_real_video_decoder_reaches_eof_without_closing_session(setup, tmp_path):
    import cv2

    store, service, config = setup
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 480))
    assert writer.isOpened()
    try:
        for _ in range(5):
            writer.write(np.full((480, 640, 3), 128, np.uint8))
    finally:
        writer.release()
    config = replace(config, source_type="file", source="video.avi")
    service.save(config)
    try:
        service.start(config.camera_id)
        runtime = service._runtimes[config.camera_id]
        runtime.thread.join(timeout=5)
        assert not runtime.thread.is_alive()
        assert service.status(config.camera_id)["state"] == "ended"
        assert service.status(config.camera_id)["processed_frames"] == 5
        assert store.active_session("A") is not None
        assert store.dashboard_spots()[0]["status"] == "unknown"
    finally:
        service.stop(config.camera_id)


def test_disconnected_stream_reconnects_without_touching_other_spots(setup):
    store, service, config = setup
    store.simulate_observation("B")
    captures = []

    class UnavailableCapture(FakeCapture):
        def isOpened(self):
            return False

    def factory(config):
        capture = UnavailableCapture() if not captures else FakeCapture()
        captures.append(capture)
        return capture

    service.capture_factory = factory
    service.save(config)
    try:
        service.start(config.camera_id)
        deadline = time.monotonic() + 5
        while store.active_session("A") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(captures) >= 2
        assert captures[0].released
        assert store.active_session("A") is not None
        assert store.dashboard_spots()[1]["status"] == "occupied"
    finally:
        service.stop(config.camera_id)


def test_vehicle_without_plate_never_becomes_empty_or_starts_billing(setup):
    store, service, config = setup
    frame = ANPRResult(640, 480, 1, [], [VehicleDetection([100, 100, 400, 400], 0.9, "car")])
    streaks = {}
    for _ in range(10):
        service._observe(config, frame, streaks)
        assert store.dashboard_spots()[0]["status"] != "empty"
    assert store.dashboard_spots()[0]["status"] == "vehicle_present"
    assert not store.list_sessions() and not store.list_alerts()


def test_absence_requires_consecutive_vehicle_checks_and_preserves_session(setup):
    store, service, config = setup
    store.simulate_observation("A")
    session = store.active_session("A")
    empty = ANPRResult(640, 480, 1, [], [])
    vehicle = replace(empty, vehicles=[VehicleDetection([100, 100, 400, 400], 0.9, "car")])
    streaks = {}
    for _ in range(service.settings.camera_empty_confirmations - 1):
        service._observe(config, empty, streaks)
        assert store.dashboard_spots()[0]["status"] != "empty"
    service._observe(config, vehicle, streaks)
    for _ in range(service.settings.camera_empty_confirmations - 1):
        service._observe(config, empty, streaks)
        assert store.dashboard_spots()[0]["status"] != "empty"
    service._observe(config, empty, streaks)
    assert store.dashboard_spots()[0]["status"] == "empty"
    assert store.active_session("A")["id"] == session["id"]
    service._observe(config, vehicle, streaks)
    assert store.dashboard_spots()[0]["status"] == "unknown"
    assert store.revenue_report()["paid_amount"] == 0


def test_unknown_occupancy_is_not_absence_and_upload_maps_only_its_camera(setup):
    store, service, config = setup
    store.simulate_observation("B")
    streaks = {}
    for _ in range(10):
        service._observe(config, ANPRResult(640, 480, 1, [], None), streaks)
    assert store.dashboard_spots()[0]["status"] == "unknown"
    frame = ANPRResult(640, 480, 1, [], [VehicleDetection([100, 100, 400, 400], 0.9, "car")])
    service.observe_upload(config, frame)
    assert [s["status"] for s in store.dashboard_spots()] == ["vehicle_present", "occupied"]


def test_vehicle_outside_roi_does_not_occupy_adjacent_spot(setup):
    store, service, config = setup
    config = replace(config, regions=(CameraRegion("A", (0, 0, 0.4, 1)),))
    frame = ANPRResult(640, 480, 1, [], [VehicleDetection([400, 100, 600, 400], 0.9, "car")])
    service.observe_upload(config, frame)
    assert store.dashboard_spots()[0]["status"] == "empty"


def test_restarted_callers_share_one_model_thread_and_provider_can_reopen(setup):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    _, service, _ = setup
    calls = []

    class RecordingPipeline:
        def recognize(self, image):
            calls.append(threading.current_thread().name)
            return result()

    provider = service.provider
    provider._pipeline = RecordingPipeline()
    try:
        with ThreadPoolExecutor(max_workers=4) as callers:
            list(callers.map(provider.recognize, [np.zeros((20, 20, 3), np.uint8)] * 8))
        assert len(set(calls)) == 1 and calls[0].startswith("parking-inference")
        provider.close()
        assert provider.recognize(np.zeros((20, 20, 3), np.uint8)).plates
    finally:
        provider.close()


def test_tracking_without_rois_has_no_parking_side_effects_and_restart_gets_new_session(setup):
    store, service, config = setup
    store.simulate_observation("A")
    session = store.active_session("A")
    config = replace(config, regions=())
    service.save(config)

    class MovingPipeline:
        def __init__(self):
            self.frames = 0

        def recognize(self, image):
            self.frames += 1
            x = 50 + self.frames % 100
            return ANPRResult(640, 480, 1, [], [VehicleDetection([x, 100, x + 80, 180], 0.9, "car")])

    service.provider._pipeline = MovingPipeline()
    service.capture_factory = lambda config: FakeCapture()
    try:
        service.start("north")
        deadline = time.monotonic() + 3
        while service.status("north")["processed_frames"] < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        tracks = service.tracks("north")
        assert tracks["tracks"][0]["hits"] >= 4
        assert tracks["tracks"][0]["confirmed"]
        assert len(tracks["tracks"][0]["trajectory"]) >= 4
        assert "tracks" not in service.status("north")["tracking"]
        assert service.snapshot("north").startswith(b"\xff\xd8")
        service.stop("north")
        stopped = service.tracks("north")
        assert not stopped["tracks"] and stopped["recent_tracks"][0]["end_reason"] == "stopped"
        service.start("north")
        deadline = time.monotonic() + 3
        while not service.tracks("north").get("tracks") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.tracks("north")["session_id"] != tracks["session_id"]
        assert store.active_session("A")["id"] == session["id"]
        assert store.dashboard_spots()[0]["status"] == "occupied"
        assert store.revenue_report()["paid_amount"] == 0
    finally:
        service.stop("north")
        service.provider.close()


def test_tracking_api_is_authenticated_scoped_and_accepts_no_regions(setup):
    from fastapi.testclient import TestClient

    from app.main import create_app

    store, service, _ = setup
    settings = replace(service.settings, api_key="tracking-unit-test")
    provider = PipelineProvider(settings)
    with TestClient(create_app(provider, store)) as client:
        headers = {"X-API-Key": settings.api_key}
        assert client.get("/cameras/north/tracks").status_code == 401
        assert client.get("/cameras/missing/tracks", headers=headers).status_code == 404
        response = client.post("/cameras", headers=headers, json={
            "camera_id": "north", "name": "Tracking only", "source_type": "webcam", "source": "0",
        })
        assert response.status_code == 201
        assert response.json()["regions"] == []
        tracks = client.get("/cameras/north/tracks", headers=headers).json()
        assert tracks["session_id"] is None and tracks["tracks"] == []


def test_file_tracking_timestamps_follow_video_frames_even_when_processing_is_slow(setup):
    _, service, config = setup
    config = replace(config, regions=())

    class FiniteCapture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.frames = 0

        def read(self):
            self.frames += 1
            return (True, np.zeros((480, 640, 3), np.uint8)) if self.frames <= 4 else (False, None)

    class SlowPipeline:
        def recognize(self, frame):
            time.sleep(0.03)
            return ANPRResult(640, 480, 1, [], [VehicleDetection([50, 100, 130, 180], 0.9, "car")])

    (service.settings.camera_media_root / "clock.mp4").write_bytes(b"fixture")
    config = replace(config, source_type="file", source="clock.mp4")
    service.provider._pipeline = SlowPipeline()
    service.capture_factory = lambda config: FiniteCapture()
    service.save(config)
    try:
        service.start("north")
        service._runtimes["north"].thread.join(timeout=3)
        tracks = service.tracks("north")
        assert tracks["camera_state"] == "ended"
        assert tracks["recent_tracks"][0]["end_reason"] == "end_of_video"
        assert [p["time_seconds"] for p in tracks["recent_tracks"][0]["trajectory"]] == [0, 0.04, 0.08, 0.12]
    finally:
        service.stop("north")
        service.provider.close()
