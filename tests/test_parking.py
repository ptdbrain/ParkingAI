from datetime import UTC, datetime

import pytest

from app.domain import ANPRResult, PlateRecognition
from app.parking import ParkingStore


def recognition(text: str, bbox: list[int]) -> PlateRecognition:
    return PlateRecognition(
        bbox=bbox,
        detection_confidence=0.9,
        text=text,
        ocr_confidence=0.95,
        detector_backend="test",
        ocr_backend="test",
    )


def result(*plates: PlateRecognition) -> ANPRResult:
    return ANPRResult(image_width=1000, image_height=1000, processing_ms=1, plates=list(plates))


def test_assigned_vehicle_is_recognized_and_session_can_be_charged(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)
    store.assign_vehicle("A-01", "30A12345", "Toyota")
    started = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    store.observe(result(recognition("30A12345", [50, 50, 150, 150])), observed_at=started)

    session = store.checkout("A-01", ended_at=datetime(2026, 1, 1, 9, 30, tzinfo=UTC))

    assert session["plate"] == "30A12345"
    assert session["amount"] == 20000
    assert session["duration_seconds"] == 5400


def test_wrong_vehicle_creates_alert_and_does_not_start_valid_session(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)
    store.assign_vehicle("A-01", "30A12345", "Toyota")

    observation = store.observe(result(recognition("51B99999", [50, 50, 150, 150])))

    assert observation["spots"][0]["status"] == "wrong_parking"
    assert observation["alerts"][0]["expected_plate"] == "30A12345"
    assert store.active_session("A-01") is None


def test_unassigned_spot_is_flagged_when_plate_is_detected(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)

    observation = store.observe(result(recognition("30A12345", [50, 50, 150, 150])))

    assert observation["spots"][0]["status"] == "unauthorized"
    assert observation["alerts"][0]["type"] == "unauthorized_vehicle"


def test_invalid_spot_geometry_is_rejected(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    with pytest.raises(ValueError, match="bbox"):
        store.create_spot("A-01", "A01", (10, 10, 10, 20), hourly_rate=10000)


def test_contract_assigns_vehicle_and_payment_is_reported(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)
    contract = store.create_contract(
        "A-01",
        contract_type="rental",
        customer_name="Nguyen Van A",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2026-01-01",
        end_date="2026-12-31",
        monthly_rate=1500000,
    )
    assert contract["vehicle_make"] == "Toyota"
    assert store.get_spot("A-01")["assigned_plate"] == "30A12345"

    started = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    store.observe(result(recognition("30A12345", [50, 50, 150, 150])), observed_at=started)
    session = store.checkout("A-01", ended_at=datetime(2026, 1, 1, 9, 0, tzinfo=UTC))
    payment = store.record_payment(int(session["id"]), payment_method="cash")

    assert payment["status"] == "paid"
    assert store.revenue_report()["paid_amount"] == 10000


def test_dashboard_summary_counts_spots_and_unresolved_alerts(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)
    store.create_spot("A-02", "A02", (200, 0, 400, 200), hourly_rate=10000)
    store.assign_vehicle("A-01", "30A12345", "Toyota")

    summary = store.dashboard_summary()

    assert summary["total_spots"] == 2
    assert summary["available_spots"] == 1
    assert summary["assigned_spots"] == 1
    assert summary["unresolved_alerts"] == 0


def test_dashboard_spots_reflect_active_session_and_wrong_vehicle(tmp_path) -> None:
    store = ParkingStore(tmp_path / "parking.sqlite3")
    store.create_spot("A-01", "A01", (0, 0, 200, 200), hourly_rate=10000)
    store.assign_vehicle("A-01", "30A12345", "Toyota")
    store.observe(result(recognition("30A12345", [50, 50, 150, 150])))
    assert store.dashboard_spots()[0]["status"] == "occupied"

    store.observe(result(recognition("51B99999", [50, 50, 150, 150])))
    assert store.dashboard_spots()[0]["status"] == "wrong_parking"
