from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain import ANPRResult, VehicleDetection
from app.main import PipelineProvider, create_app
from app.parking import ParkingStore


@pytest.fixture
def departure(tmp_path):
    store = ParkingStore(tmp_path / "test.sqlite3")
    store.create_spot("A", "A", (0, 0, 100, 100), hourly_rate=10000)
    store.assign_vehicle("A", "30A12345", "Toyota")
    start = datetime.now(UTC) - timedelta(hours=2)
    store.simulate_observation("A", observed_at=start)
    observed = start + timedelta(minutes=30)
    empty = ANPRResult(100, 100, 1, [], [])
    store.observe(empty, observed_at=observed, source_id="camera-test")
    return store, empty, observed


def test_empty_observation_requests_review_without_closing_and_confirmation_is_audited(departure):
    store, empty, observed = departure
    first = store.departure_reviews()[0]
    store.observe(empty, observed_at=observed + timedelta(minutes=20))
    assert len(store.departure_reviews()) == 1 and store.active_session("A")
    latest = store.dashboard_spots()[0]["observed_at"]
    result = store.resolve_departure(first["id"], action="confirm", reviewed_by="Operator", note="Checked video")
    assert result["status"] == "confirmed" and result["reviewed_by"] == "Operator"
    assert store.active_session("A") is None
    session = store.list_sessions()[0]
    assert session["ended_at"] == observed.isoformat() and session["amount"] == 10000
    assert store.dashboard_spots()[0]["observed_at"] == latest  # Do not rewind camera history.
    assert store.revenue_report()["paid_amount"] == 0
    with pytest.raises(ValueError, match="no longer pending"):
        store.resolve_departure(first["id"], action="confirm", reviewed_by="Operator")


@pytest.mark.parametrize("event", ["unknown", "vehicle", "plate"])
def test_lost_coverage_or_returning_vehicle_cancels_old_departure(departure, event):
    store, _, observed = departure
    review = store.departure_reviews()[0]
    if event == "unknown":
        store.mark_unknown({"A"})
    elif event == "plate":
        store.simulate_observation("A", observed_at=observed + timedelta(seconds=10))
    else:
        store.observe(
            ANPRResult(100, 100, 0, [], [VehicleDetection([0, 0, 90, 90], 0.9, "car")]),
            observed_at=observed + timedelta(seconds=10),
        )
    assert not store.departure_reviews() and store.active_session("A")
    with pytest.raises(ValueError, match="no longer pending"):
        store.resolve_departure(review["id"], action="confirm", reviewed_by="Operator")


def test_dismissal_preserves_session_and_time_adjustment_needs_reason(departure):
    store, empty, observed = departure
    review = store.departure_reviews()[0]
    with pytest.raises(ValueError, match="reason"):
        store.resolve_departure(
            review["id"], action="confirm", reviewed_by="Operator", ended_at=observed + timedelta(minutes=10)
        )
    with pytest.raises(ValueError, match="between"):
        store.resolve_departure(
            review["id"],
            action="confirm",
            reviewed_by="Operator",
            ended_at=observed - timedelta(seconds=1),
            note="Too early",
        )
    store.resolve_departure(review["id"], action="dismiss", reviewed_by="Operator", note="Keep open")
    store.observe(empty, observed_at=observed + timedelta(minutes=20))
    assert not store.departure_reviews() and store.active_session("A")


def test_unknown_without_vehicle_evaluation_does_not_suggest_departure(tmp_path):
    store = ParkingStore(tmp_path / "test.sqlite3")
    store.create_spot("A", "A", (0, 0, 100, 100))
    store.assign_vehicle("A", "30A12345", "Toyota")
    store.simulate_observation("A")
    store.observe(ANPRResult(100, 100, 0, [], None))
    assert not store.departure_reviews() and store.active_session("A")


def test_departure_api_requires_explicit_confirmation_and_rejects_repeat(departure):
    store, _, _ = departure
    provider = PipelineProvider(replace(Settings(), api_key="departure-key", enrichment_enabled=False))
    with TestClient(create_app(provider, store)) as client:
        assert client.get("/parking/departures").status_code == 401
        client.headers["X-API-Key"] = "departure-key"
        review = client.get("/parking/departures").json()[0]
        payload = {"action": "confirm", "reviewed_by": "Operator", "note": "Checked the replay"}
        url = f"/parking/departures/{review['id']}/resolve"
        assert client.post(url, json=payload).status_code == 400
        payload["confirmed"] = True
        assert client.post(url, json=payload).status_code == 200
        assert client.post(url, json=payload).status_code == 409
        assert store.active_session("A") is None
