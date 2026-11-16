from dataclasses import replace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import PipelineProvider, create_app


def client_for(tmp_path, **options):
    settings = Settings(parking_database_path=tmp_path / "api.db", enrichment_enabled=False, **options)
    return TestClient(create_app(PipelineProvider(settings)))


def test_authentication_demo_switch_and_liveness(tmp_path):
    with client_for(tmp_path, api_key="test-key", enable_demo=False) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/dashboard/").status_code == 200
        assert client.get("/parking/spots").status_code == 401
        assert client.post("/cameras/north/start").status_code == 401
        client.headers["X-API-Key"] = "test-key"
        assert client.get("/parking/spots").status_code == 200
        assert client.get("/parking/spots").headers["cache-control"] == "no-store"
        assert client.post("/parking/demo/seed").status_code == 403
        assert client.post("/parking/demo/observe", json={"spot_id": "A"}).status_code == 403
        assert client.get("/ready").status_code == 503


def test_upload_limit_with_content_length_and_chunked_body(tmp_path):
    with client_for(tmp_path, max_request_bytes=16) as client:
        assert client.post("/recognize", content=b"a" * 17).status_code == 413
        assert client.post("/recognize", content=iter([b"a" * 9, b"b" * 9])).status_code == 413
        assert client.post("/recognize", content=b"invalid").status_code == 400


def test_image_pixel_limit_checked_before_model_load(tmp_path):
    ok, encoded = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
    assert ok
    with client_for(tmp_path, max_image_pixels=100) as client:
        response = client.post(
            "/recognize", content=encoded.tobytes(), headers={"Content-Type": "application/octet-stream"}
        )
        assert response.status_code == 400
        assert "pixel limit" in response.json()["detail"]
        assert client.get("/health").json()["models_loaded"] is False


@pytest.mark.parametrize(
    "path,body",
    [
        ("/parking/contracts/1/renew", {}),
        ("/parking/contracts/1/renew", {"end_date": []}),
        ("/parking/contracts/1/invoice", {"period": {}}),
        ("/parking/contract-invoices/1/pay", {"payment_method": []}),
    ],
)
def test_malformed_typed_requests_return_validation_errors(tmp_path, path, body):
    with client_for(tmp_path) as client:
        assert client.post(path, json=body).status_code == 422


def test_camera_api_validation_and_persistence(tmp_path):
    settings = Settings(parking_database_path=tmp_path / "api.db", enrichment_enabled=False)
    with TestClient(create_app(PipelineProvider(settings))) as client:
        assert (
            client.post("/parking/spots", json={"spot_id": "A", "name": "A", "bbox": [0, 0, 100, 100]}).status_code
            == 201
        )
        config = {
            "camera_id": "north",
            "name": "North",
            "source_type": "webcam",
            "source": "0",
            "regions": [{"spot_id": "A", "bbox": [0, 0, 1, 1]}],
        }
        assert client.post("/cameras", json=config).status_code == 201
        assert client.get("/cameras").json()[0]["state"] == "stopped"
        assert client.get("/cameras/north/snapshot").status_code == 404
        assert client.post("/cameras/north/start").status_code == 503
        config["name"], config["source"] = "Updated", None
        assert client.post("/cameras", json=config).status_code == 201
    with TestClient(create_app(PipelineProvider(settings))) as client:
        assert client.get("/cameras").json()[0]["name"] == "Updated"
        assert client.post("/cameras/north/stop").status_code == 200
        assert client.delete("/cameras/north").status_code == 204
        assert not client.get("/cameras").json()


def test_settings_reject_nonfinite_and_out_of_range_values():
    for values in (
        {"ocr_confidence": float("nan")},
        {"detection_confidence": 2},
        {"camera_confirmations": 0},
        {"camera_interval": float("inf")},
        {"max_request_bytes": 0},
        {"vlm_timeout": -1},
    ):
        with pytest.raises(ValueError):
            replace(Settings(), **values)
