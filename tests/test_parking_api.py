from fastapi.testclient import TestClient

from app.main import create_app
from app.parking import ParkingStore


def test_dashboard_contract_checkout_payment_and_reporting(tmp_path):
    client = TestClient(create_app(parking_store=ParkingStore(tmp_path / "test.db")))
    assert client.get("/dashboard/").status_code == 200
    assert client.get("/dashboard/app.js").status_code == 200
    assert client.post("/parking/demo/seed").status_code == 200
    assert len(client.get("/parking/spots").json()) == 6
    assert client.post("/parking/demo/observe", json={"spot_id": "A-01"}).status_code == 200
    assert client.post("/parking/spots/A-01/checkout").status_code == 200
    invoice = client.get("/parking/invoices").json()[0]
    assert invoice["payment_status"] == "unpaid"
    assert client.post("/parking/payments", json={"session_id": invoice["id"]}).status_code == 201
    assert client.post("/parking/payments", json={"session_id": invoice["id"]}).status_code == 400
    assert client.get("/parking/invoices/1").json()["payment_status"] == "paid"
    assert client.get("/parking/reports/revenue").json()["paid_amount"] == 10000
    assert client.get("/parking/reports/revenue?start_date=wrong").status_code == 400
    assert client.post("/parking/spots/A-01/checkout").status_code == 400
    assert client.get("/health").json()["models_loaded"] is False
    assert client.post(
        "/recognize", content=b"x", headers={"Content-Type": "application/octet-stream"}
    ).status_code in (400, 503)


def test_contract_lifecycle_api(tmp_path):
    client = TestClient(create_app(parking_store=ParkingStore(tmp_path / "test.db")))
    assert (
        client.post(
            "/parking/spots", json={"spot_id": "C", "name": "C", "bbox": [0, 0, 100, 100], "hourly_rate": 2000}
        ).status_code
        == 201
    )
    payload = dict(
        spot_id="C",
        contract_type="rental",
        customer_name="Test",
        plate="30A12345",
        vehicle_make="Toyota",
        start_date="2026-01-01",
        end_date="2026-12-31",
        monthly_rate=1000000,
    )
    contract = client.post("/parking/contracts", json=payload)
    assert contract.status_code == 201
    identifier = contract.json()["id"]
    assert client.post(f"/parking/contracts/{identifier}/renew", json={"end_date": "2027-12-31"}).status_code == 200
    invoice = client.post(f"/parking/contracts/{identifier}/invoice", json={"period": "2026-10"})
    assert invoice.status_code == 201
    assert client.post(f"/parking/contract-invoices/{invoice.json()['id']}/pay", json={}).status_code == 200
    assert client.get("/parking/reports/revenue").json()["paid_amount"] == 1000000
    assert client.post(f"/parking/contracts/{identifier}/cancel").status_code == 200
    assert client.get("/parking/contracts").json()[0]["status"] == "cancelled"
