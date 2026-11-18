from datetime import UTC, datetime, timedelta

import pytest

from app.parking import ParkingStore


@pytest.fixture
def store(tmp_path):
    value = ParkingStore(tmp_path / "test.db")
    value.create_spot("A", "A", (0, 0, 100, 100), hourly_rate=10000)
    value.assign_vehicle("A", "30A12345", "Toyota")
    return value


def test_alerts_deduplicated_and_acknowledgement_does_not_hide_vehicle(store):
    store.simulate_observation("A", plate="51B99999")
    store.simulate_observation("A", plate="51B99999")
    assert len(store.list_alerts()) == 1
    store.resolve_alert(store.list_alerts()[0]["id"])
    assert store.dashboard_spots()[0]["status"] == "wrong_parking"
    store.simulate_observation("A", plate="51B99999")
    assert len(store.list_alerts()) == 1


def test_checkout_rejects_reversed_time_and_payment_uses_collection_time(store):
    now = datetime.now(UTC)
    store.simulate_observation("A", observed_at=now - timedelta(days=2))
    with pytest.raises(ValueError):
        store.checkout("A", ended_at=now - timedelta(days=3))
    session = store.checkout("A", ended_at=now - timedelta(days=1))
    with pytest.raises(ValueError):
        store.record_payment(session["id"], amount=1)
    payment = store.record_payment(session["id"])
    assert payment["paid_at"][:10] == now.date().isoformat()
    with pytest.raises(ValueError):
        store.record_payment(session["id"])
    assert store.invoice(session["id"])["payment_status"] == "paid"


def test_contract_validation_renewal_and_cancellation(store):
    args = dict(
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2026-01-01",
        end_date="2026-12-31",
        monthly_rate=1000000,
    )
    with pytest.raises(ValueError):
        store.create_contract("A", **{**args, "end_date": "2025-01-01"})
    contract = store.create_contract("A", **args)
    with pytest.raises(ValueError):
        store.create_contract("A", **args)
    assert store.renew_contract(contract["id"], "2027-12-31")["end_date"] == "2027-12-31"
    store.cancel_contract(contract["id"])
    assert store.get_spot("A")["assigned_plate"] is None


def test_layout_rejects_overlap_and_persists(store):
    store.update_spot("A", name="New", bbox=(10, 10, 110, 110), hourly_rate=20000)
    assert store.get_spot("A")["x1"] == 10
    with pytest.raises(ValueError):
        store.create_spot("B", "B", (20, 20, 120, 120))


def test_contract_invoice_and_monthly_report(store):
    contract = store.create_contract(
        "A",
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2026-01-01",
        end_date="2026-12-31",
        monthly_rate=1000000,
    )
    invoice = store.bill_contract(contract["id"], period="2026-10")
    with pytest.raises(ValueError):
        store.bill_contract(contract["id"], period="2026-10")
    store.pay_contract_invoice(invoice["id"], payment_method="bank_transfer")
    assert store.revenue_report()["paid_amount"] == 1000000
    assert len(store.revenue_report()["monthly"]) == 1


def test_rate_is_snapshotted_at_entry(store):
    now = datetime.now(UTC)
    store.simulate_observation("A", observed_at=now)
    store.update_spot("A", name="A", bbox=(0, 0, 100, 100), hourly_rate=90000)
    session = store.checkout("A", ended_at=now + timedelta(minutes=10))
    assert session["amount"] == 10000


def test_expired_contract_cannot_start_session(store):
    store.create_contract(
        "A",
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2025-01-01",
        end_date="2025-12-31",
    )
    observation = store.simulate_observation("A", observed_at=datetime(2026, 1, 1, tzinfo=UTC))
    assert observation["alerts"]
    assert store.active_session("A") is None


def test_simulation_does_not_clear_other_spots(store):
    store.create_spot("B", "B", (110, 0, 210, 100))
    store.assign_vehicle("B", "51B99999", "Honda")
    store.simulate_observation("A")
    store.simulate_observation("B")
    assert all(s["status"] == "occupied" for s in store.dashboard_spots())


def test_blank_observation_does_not_charge_or_checkout_automatically(store):
    from app.domain import ANPRResult

    store.simulate_observation("A")
    store.observe(ANPRResult(image_width=200, image_height=200, processing_ms=0, plates=[]))
    assert store.dashboard_spots()[0]["status"] == "unknown"
    assert store.active_session("A") is not None


def test_active_contract_vehicle_cannot_be_changed_outside_contract(store):
    store.create_contract(
        "A",
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2026-01-01",
        end_date="2026-12-31",
    )
    with pytest.raises(ValueError):
        store.assign_vehicle("A", "51B99999", "Honda")


def test_renewal_does_not_hide_current_physical_state(store):
    store.simulate_observation("A", plate="51B99999")
    store.resolve_alert(store.list_alerts()[0]["id"])
    assert store.dashboard_spots()[0]["detected_plate"] == "51B99999"


def test_amount_rounding_accounts_for_fractional_seconds(store):
    now = datetime.now(UTC)
    store.simulate_observation("A", observed_at=now)
    session = store.checkout("A", ended_at=now + timedelta(seconds=3600.1))
    assert session["amount"] == 20000


def test_rejected_global_observation_does_not_start_partial_sessions(store):
    from app.domain import ANPRResult, PlateRecognition

    store.create_spot("B", "B", (110, 0, 210, 100))
    store.assign_vehicle("B", "51B99999", "Honda")
    store.simulate_observation("B", observed_at=datetime(2026, 1, 2, tzinfo=UTC))
    observation = ANPRResult(
        image_width=300,
        image_height=100,
        processing_ms=0,
        plates=[
            PlateRecognition(
                bbox=[10, 10, 30, 30],
                text="30A12345",
                detection_confidence=1,
                ocr_confidence=1,
                detector_backend="test",
                ocr_backend="test",
            )
        ],
    )
    with pytest.raises(ValueError):
        store.observe(observation, observed_at=datetime(2026, 1, 1, tzinfo=UTC))
    assert store.active_session("A") is None


def test_checkout_cannot_rewind_last_observed_time(store):
    store.simulate_observation("A", observed_at=datetime(2026, 1, 1, tzinfo=UTC))
    store.simulate_observation("A", observed_at=datetime(2026, 1, 3, tzinfo=UTC))
    with pytest.raises(ValueError):
        store.checkout("A", ended_at=datetime(2026, 1, 2, tzinfo=UTC))
    assert store.active_session("A") is not None
