from datetime import UTC, datetime, timedelta

import pytest

from app.parking import ParkingStore
from scripts.backup_db import backup


def test_backup_preserves_sessions_and_payments_and_refuses_overwrite(tmp_path):
    store = ParkingStore(tmp_path / "source.db")
    store.create_spot("A", "A", (0, 0, 100, 100), hourly_rate=10000)
    store.assign_vehicle("A", "30A12345", "Toyota")
    started = datetime.now(UTC)
    store.simulate_observation("A", observed_at=started)
    session = store.checkout("A", ended_at=started + timedelta(minutes=90))
    store.record_payment(session["id"])
    output = tmp_path / "backups" / "saved.db"
    backup(store.database_path, output)
    restored = ParkingStore(output)
    assert restored.invoice(session["id"])["payment_status"] == "paid"
    assert restored.revenue_report()["paid_amount"] == 20000
    with pytest.raises(ValueError, match="already exists"):
        backup(store.database_path, output)
