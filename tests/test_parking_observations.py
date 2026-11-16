from datetime import UTC, datetime

import pytest

from app.domain import ANPRResult, PlateRecognition
from app.parking import ParkingStore


def recognition(text="30A12345", bbox=None, score=0.95):
    return PlateRecognition(bbox or [10, 10, 30, 30], score, text, score, "test", "test")


def result(*plates):
    return ANPRResult(400, 200, 1, list(plates))


@pytest.fixture
def store(tmp_path):
    store = ParkingStore(tmp_path / "parking.db")
    store.create_spot("A", "A", (0, 0, 100, 100), hourly_rate=10000)
    store.assign_vehicle("A", "30A12345", "Toyota")
    return store


@pytest.mark.parametrize(
    "text,score",
    [
        ("", 0.99),
        ("30A12345", 0.001),
        ("30A", 0.99),
        ("30A12345", float("nan")),
        ("30A12345", float("inf")),
        ("30A12345", 1.01),
        ("ĐĐĐ12345", 0.99),
    ],
)
def test_unreliable_reads_never_open_sessions_or_alerts(store, text, score):
    observation = store.observe(result(recognition(text, score=score)))
    assert observation["spots"][0]["status"] == "unknown"
    assert store.active_session("A") is None
    assert store.list_alerts() == []


def test_unknown_and_missing_reads_preserve_open_invoice(store):
    store.observe(result(recognition()))
    session_id = store.active_session("A")["id"]
    store.observe(result(recognition(score=0.01)))
    assert store.dashboard_spots()[0]["status"] == "unknown"
    store.observe(result())
    assert store.active_session("A")["id"] == session_id
    assert store.active_session("A")["amount"] == 0


def test_shared_border_assigns_a_plate_to_exactly_one_spot(store):
    store.create_spot("B", "B", (100, 0, 200, 100))
    store.assign_vehicle("B", "30A12345", "Toyota")
    store.observe(result(recognition(bbox=[90, 20, 110, 40])))
    assert store.active_session("A") is None
    assert store.active_session("B") is not None


def test_same_plate_cannot_start_a_second_active_session(store):
    store.create_spot("B", "B", (100, 0, 200, 100))
    store.assign_vehicle("B", "30A12345", "Toyota")
    store.observe(result(recognition()))
    observation = store.observe(result(recognition(bbox=[120, 20, 140, 40])))
    assert store.active_session("B") is None
    assert observation["alerts"][0]["type"] == "active_elsewhere"


@pytest.mark.parametrize(
    "start,end,alert",
    [("2025-01-01", "2025-12-31", "contract_expired"), ("2027-01-01", "2027-12-31", "contract_not_started")],
)
def test_correct_plate_reports_contract_reason(store, start, end, alert):
    store.create_contract(
        "A",
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date=start,
        end_date=end,
    )
    observed = store.observe(result(recognition()), observed_at=datetime(2026, 6, 1, tzinfo=UTC))
    assert observed["alerts"][0]["type"] == alert
    assert store.active_session("A") is None


def test_history_deduplicates_steady_state_and_filters_plate(store):
    store.observe(result(recognition()), source_id="north")
    store.observe(result(recognition()), source_id="north")
    assert len(store.observation_history(plate="30a-12345")) == 1
    assert store.observation_history()[0]["source_id"] == "north"
    assert store.observation_history(plate="51B99999") == []
    with pytest.raises(ValueError):
        store.observation_history(limit=501)


def test_checkout_and_camera_loss_are_recorded_as_state_transitions(store):
    store.observe(result(recognition()))
    store.mark_unknown({"A"}, source_id="north")
    store.mark_unknown({"A"}, source_id="north")
    history = store.observation_history()
    assert [entry["status"] for entry in history] == ["unknown", "occupied"]
    assert history[0]["source_id"] == "north"
    store.checkout("A")
    assert store.observation_history()[0]["status"] == "empty"
