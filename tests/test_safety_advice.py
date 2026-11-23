import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cameras import CameraConfig
from app.config import Settings
from app.domain import ANPRResult, PersonDetection
from app.main import PipelineProvider, create_app
from app.parking import ParkingStore
from app.regions import CameraRegion
from app.workspace_backup import create_backup, restore_backup


@pytest.fixture
def application(tmp_path):
    settings = replace(
        Settings(),
        parking_database_path=tmp_path / "db.sqlite3",
        ocr_review_root=tmp_path / "media",
        camera_media_root=tmp_path,
        api_key="safety-test",
        enrichment_enabled=False,
    )
    app = create_app(PipelineProvider(settings), ParkingStore(settings.parking_database_path))
    return app, settings


def zone(rule="restricted"):
    return {
        "zone_id": "Z",
        "camera_id": "cam",
        "name": "Zone",
        "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "rules": [rule],
        "enabled": True,
        "durations": {},
        "direction": [[0, 0], [1, 0]],
    }


def snapshot(t, track_id=1):
    return {
        "session_id": "run",
        "timestamp_seconds": t,
        "image_width": 200,
        "image_height": 200,
        "tracks": [
            {
                "track_id": track_id,
                "observed": True,
                "confirmed": True,
                "bbox": [50, 50, 130, 150],
                "trajectory": [
                    {"time_seconds": max(0, t - 2), "x": 90, "y": 100},
                    {"time_seconds": t, "x": 90, "y": 100},
                ],
            }
        ],
    }


def test_event_confirmation_dedup_ack_and_unavailable(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone())
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    frame = np.zeros((200, 200, 3), np.uint8)
    result = ANPRResult(200, 200, 1, [], [], [])
    for t in range(3):
        safety.evaluate(config, snapshot(t, t + 1), frame, result)
    events = safety.events()
    assert len(events) == 1 and events[0]["condition"] == "active"
    safety.action(events[0]["id"], "acknowledged", "Operator", "Reviewed")
    safety.evaluate(config, snapshot(3, 4), frame, result)
    assert len(safety.events()) == 1 and safety.events()[0]["status"] == "acknowledged"
    safety.unavailable("cam")
    assert safety.events()[0]["condition"] == "unknown"
    for t in range(4, 16):
        s = snapshot(t)
        s["tracks"] = []
        safety.evaluate(config, s, frame, result)
    assert safety.events()[0]["condition"] == "inactive"
    for t in range(16, 19):
        safety.evaluate(config, snapshot(t), frame, result)
    assert len(safety.events()) == 2
    assert not app.state.parking_store.list_sessions()
    assert app.state.parking_store.revenue_report()["paid_amount"] == 0


def test_missing_vehicle_evaluation_never_clears_incident(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone())
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    frame = np.zeros((200, 200, 3), np.uint8)
    for t in range(3):
        safety.evaluate(config, snapshot(t), frame, ANPRResult(200, 200, 1, [], []))
    safety.evaluate(config, snapshot(20), frame, ANPRResult(200, 200, 1, [], None))
    assert safety.events()[0]["condition"] == "unknown"


@pytest.mark.parametrize("rule", ["person_lane", "smoke", "fire"])
def test_danger_rules_require_repeated_observations(application, rule):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone(rule))
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    frame = np.zeros((200, 200, 3), np.uint8)
    for t in range(3):
        if rule == "person_lane":
            safety.evaluate(
                config, snapshot(t), frame, ANPRResult(200, 200, 1, [], [], [PersonDetection([50, 50, 100, 150], 0.9)])
            )
        else:
            safety.evaluate(
                config, snapshot(t), frame, hazards=[{"bbox": [50, 50, 100, 150], "confidence": 0.9, "kind": rule}]
            )
        assert len(safety.events()) == (1 if t == 2 else 0)
    assert safety.events()[0]["severity"] == "danger"


def test_wrong_way_and_blocking_use_source_time(application):
    app, _ = application
    safety = app.state.safety
    z = zone("blocking")
    z["durations"] = {"blocking": 2}
    safety.save_zone(z)
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    frame = np.zeros((200, 200, 3), np.uint8)
    for t in range(2, 5):
        safety.evaluate(config, snapshot(t), frame, ANPRResult(200, 200, 1, [], []))
    assert safety.events()[0]["rule"] == "blocking"
    z = zone("wrong_way")
    z["zone_id"] = "W"
    z["durations"] = {"wrong_way": 1}
    safety.save_zone(z)
    for t in range(5, 8):
        s = snapshot(t)
        s["tracks"][0]["trajectory"] = [
            {"time_seconds": t - 2 + i * 0.5, "x": 150 - i * 20, "y": 100} for i in range(5)
        ]
        safety.evaluate(config, s, frame, ANPRResult(200, 200, 1, [], []))
    assert any(e["rule"] == "wrong_way" for e in safety.events())


def test_recommendations_enforce_rights_freshness_and_lock(application):
    app, _ = application
    store = app.state.parking_store
    advice = app.state.advice
    for i in range(3):
        store.create_spot(str(i), str(i), (i * 110, 0, i * 110 + 100, 100))
    store.assign_vehicle("0", "30A12345", "Test")
    store.observe(ANPRResult(1000, 1000, 1, [], []))
    advice.save_preferences("1", {"access": "public", "locked": False, "vehicle_types": ["car"]})
    assert [s["spot_id"] for s in advice.recommendations("", "car", (0, 0))["choices"]] == ["1"]
    assert [s["spot_id"] for s in advice.recommendations("30A12345", "car", (0, 0))["choices"]] == ["0", "1"]
    assert not advice.recommendations("", "motorcycle", (0, 0))["choices"]
    advice.save_preferences("1", {"access": "public", "locked": True, "vehicle_types": ["car"]})
    assert not advice.recommendations("", "car", (0, 0))["choices"]
    store.observe(ANPRResult(1000, 1000, 1, [], []), observed_at=datetime.now(UTC) + timedelta(seconds=1))
    assert not advice.recommendations("30A12345", "car", (0, 0))["choices"]


def test_safety_api_auth_evidence_and_backup(application, tmp_path):
    app, settings = application
    h = {"X-API-Key": "safety-test"}
    with TestClient(app) as c:
        assert c.get("/parking/safety/events").status_code == 401
        assert (
            c.post(
                "/cameras", headers=h, json={"camera_id": "cam", "name": "cam", "source_type": "webcam", "source": "0"}
            ).status_code
            == 201
        )
        assert c.post("/parking/safety/zones", headers=h, json=zone()).status_code == 200
        safety = app.state.safety
        config = app.state.cameras.registry.get("cam")
        for t in range(3):
            safety.evaluate(config, snapshot(t), np.zeros((200, 200, 3), np.uint8), ANPRResult(200, 200, 1, [], []))
        event = c.get("/parking/safety/events", headers=h).json()[0]
        assert c.get(f"/parking/safety/events/{event['id']}/image", headers=h).status_code == 200
        assert (
            c.post(
                f"/parking/safety/events/{event['id']}/action",
                headers=h,
                json={"action": "false_positive", "reviewer": "Me", "note": ""},
            ).status_code
            == 400
        )
        assert (
            c.post(
                f"/parking/safety/events/{event['id']}/action",
                headers=h,
                json={"action": "false_positive", "reviewer": "Me", "note": "Shadow"},
            ).status_code
            == 200
        )
        backup = tmp_path / "backup.zip"
        create_backup(settings.parking_database_path, settings.ocr_review_root, backup)
        restore_backup(backup, tmp_path / "restored")
        assert list((tmp_path / "restored" / "media" / "safety").glob("*.jpg"))


def test_layout_blank_and_reviewed_acceptance(application):
    app, _ = application
    advice = app.state.advice
    store = app.state.parking_store
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    app.state.cameras.save(config)
    blank = np.zeros((400, 600, 3), np.uint8)
    job = advice.propose("cam", blank)["id"]
    deadline = time.monotonic() + 3
    while advice.proposal(job)["status"] not in {"ready", "error"} and time.monotonic() < deadline:
        time.sleep(0.01)
    assert advice.proposal(job)["data"]["candidates"] == []
    assert app.state.cameras.registry.get("cam").regions == ()
    image = blank.copy()
    cv2.rectangle(image, (60, 60), (180, 240), (255, 255, 255), 3)
    job = advice.propose("cam", image)["id"]
    deadline = time.monotonic() + 3
    while advice.proposal(job)["status"] not in {"ready", "error"} and time.monotonic() < deadline:
        time.sleep(0.01)
    proposal = advice.proposal(job)
    assert proposal["status"] == "ready" and proposal["data"]["candidates"]
    candidate = proposal["data"]["candidates"][0]
    store.create_spot("A", "A", (0, 0, 100, 100))
    advice.accept(job, candidate["candidate_id"], "A", candidate["polygon"])
    assert app.state.cameras.registry.get("cam").regions[0].polygon
    with pytest.raises(ValueError):
        advice.accept(job, candidate["candidate_id"], "A", candidate["polygon"])
    advice.pool.shutdown()


def test_invalid_zone_and_danger_blocks_recommendation(application):
    app, _ = application
    safety = app.state.safety
    store = app.state.parking_store
    bad = zone("wrong_way")
    bad["direction"] = None
    with pytest.raises(ValueError):
        safety.save_zone(bad)
    invalid = zone()
    invalid["direction"] = [[float("nan"), 0], [1, 0]]
    with pytest.raises(ValueError):
        safety.save_zone(invalid)
    duplicate = zone()
    duplicate["rules"] = ["restricted", "restricted"]
    safety.save_zone(duplicate)
    assert safety.zones()[0]["rules"] == ["restricted"]
    store.create_spot("A", "A", (0, 0, 100, 100))
    app.state.cameras.save(CameraConfig("cam", "cam", "webcam", "0", (CameraRegion("A", (0, 0, 1, 1)),)))
    app.state.advice.save_preferences("A", {"access": "public", "vehicle_types": ["car"], "locked": False})
    store.observe(ANPRResult(1000, 1000, 1, [], []))
    assert app.state.advice.recommendations("", "car", (0, 0))["choices"]
    safety.save_zone(zone("person_lane"))
    config = app.state.cameras.registry.get("cam")
    for t in range(3):
        safety.evaluate(
            config,
            snapshot(t),
            np.zeros((200, 200, 3), np.uint8),
            ANPRResult(200, 200, 1, [], [], [PersonDetection([50, 50, 100, 150], 0.9)]),
        )
    assert not app.state.advice.recommendations("", "car", (0, 0))["choices"]


def test_selection_rechecks_eligibility_and_requires_review(application):
    app, _ = application
    store = app.state.parking_store
    h = {"X-API-Key": "safety-test"}
    store.create_spot("A", "A", (0, 0, 100, 100))
    store.observe(ANPRResult(100, 100, 1, [], []))
    with TestClient(app) as c:
        c.put("/parking/recommendations/preferences/A", headers=h, json={"access": "public"})
        request = {"plate": "", "kind": "car", "entry": [0, 0], "spot_id": "A"}
        assert c.post("/parking/recommendations/confirm", headers=h, json=request).status_code == 200
        c.put("/parking/recommendations/preferences/A", headers=h, json={"access": "public", "locked": True})
        assert c.post("/parking/recommendations/confirm", headers=h, json=request).status_code == 409
        assert (
            c.post(
                "/parking/layout-proposals/missing/accept",
                headers=h,
                json={
                    "candidate_id": 1,
                    "spot_id": "A",
                    "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
                    "confirmed": False,
                },
            ).status_code
            == 400
        )
        assert not store.list_sessions()


def test_evidence_expiry_keeps_audit_and_missing_image_is_explicit(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone())
    for t in range(3):
        safety.evaluate(
            CameraConfig("cam", "cam", "webcam", "0", ()),
            snapshot(t),
            np.zeros((200, 200, 3), np.uint8),
            ANPRResult(200, 200, 1, [], []),
        )
    event = safety.events()[0]
    safety.action(event["id"], "acknowledged", "Me", "Checked")
    with safety.store._connect() as c:
        c.execute("UPDATE safety_images SET captured_at='2000-01-01'")
    safety.cleanup()
    with safety.store._connect() as c:
        assert c.execute("SELECT COUNT(*) FROM safety_images").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM safety_actions").fetchone()[0] == 1
    assert safety.events()[0]["status"] == "acknowledged"


def test_safety_queue_drops_latest_replacements_and_rejects_unloaded_model(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone("fire"))
    frame = np.zeros((200, 200, 3), np.uint8)
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    worker = safety.worker
    worker.submit(config, snapshot(0), frame)
    worker.submit(config, snapshot(0.5), frame)
    assert len(worker.pending) == 1
    worker.submit(config, snapshot(1), frame)
    assert len(worker.pending) == 1 and worker.dropped == 1


def test_straddling_is_advisory_and_needs_stationary_history(application):
    app, _ = application
    safety = app.state.safety
    z = zone("straddling")
    z["durations"] = {"straddling": 1}
    safety.save_zone(z)
    config = CameraConfig(
        "cam", "cam", "webcam", "0", (CameraRegion("A", (0, 0, 0.45, 1)), CameraRegion("B", (0.45, 0, 1, 1)))
    )
    for t in [2, 3]:
        safety.evaluate(config, snapshot(t), np.zeros((200, 200, 3), np.uint8), ANPRResult(200, 200, 1, [], []))
    assert safety.events()[0]["rule"] == "straddling"
    assert safety.events()[0]["severity"] == "warning"
    assert not app.state.parking_store.list_sessions()


def test_low_confidence_people_do_not_create_danger(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone("person_lane"))
    for t in range(8):
        safety.evaluate(
            CameraConfig("cam", "cam", "webcam", "0", ()),
            snapshot(t),
            np.zeros((200, 200, 3), np.uint8),
            ANPRResult(200, 200, 1, [], [], [PersonDetection([10, 10, 40, 80], 0.3)]),
        )
    assert not safety.events()


def test_pending_behavior_cannot_reopen_after_disconnect(application):
    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone())
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    frame = np.zeros((200, 200, 3), np.uint8)
    with safety.lock:
        for t in range(3):
            safety.submit(config, snapshot(t), frame, ANPRResult(200, 200, 1, [], []))
        safety.disconnect("cam")
    safety.shutdown()
    assert not safety.events()


def test_late_fire_result_after_disconnect_is_discarded(application):
    import threading
    from types import SimpleNamespace

    app, _ = application
    safety = app.state.safety
    safety.save_zone(zone("fire"))
    worker = safety.worker
    started = threading.Event()
    release = threading.Event()

    class Empty:
        def cpu(self):
            return self

        def tolist(self):
            return []

    class Model:
        names = {0: "smoke", 1: "fire"}

        def predict(self, *args, **kwargs):
            started.set()
            release.wait(2)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Empty(), conf=Empty(), cls=Empty()))]

    worker.model = Model()
    worker.thread = threading.Thread(target=worker._run, daemon=True)
    worker.thread.start()
    safety.sources["cam"] = "run"
    try:
        worker.submit(CameraConfig("cam", "cam", "webcam", "0", ()), snapshot(0), np.zeros((200, 200, 3), np.uint8))
        assert started.wait(1)
        safety.disconnect("cam")
        release.set()
        deadline = time.monotonic() + 2
        while not worker.dropped and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.dropped and not safety.events()
    finally:
        release.set()
        worker.shutdown()


def test_layout_source_change_requires_new_proposal(application):
    app, _ = application
    advice = app.state.advice
    config = CameraConfig("cam", "cam", "webcam", "0", ())
    app.state.cameras.save(config)
    image = np.zeros((400, 600, 3), np.uint8)
    cv2.rectangle(image, (60, 60), (180, 240), (255, 255, 255), 3)
    job = advice.propose("cam", image)["id"]
    deadline = time.monotonic() + 3
    while advice.proposal(job)["status"] not in {"ready", "error"} and time.monotonic() < deadline:
        time.sleep(0.01)
    candidate = advice.proposal(job)["data"]["candidates"][0]
    app.state.parking_store.create_spot("A", "A", (0, 0, 100, 100))
    app.state.cameras.save(replace(config, source="1"))
    with pytest.raises(ValueError, match="source changed"):
        advice.accept(job, candidate["candidate_id"], "A", candidate["polygon"])
    assert not app.state.cameras.registry.get("cam").regions
    advice.pool.shutdown()
