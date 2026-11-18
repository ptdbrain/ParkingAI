from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import PipelineProvider, create_app
from app.parking import ParkingStore
from app.system_status import SystemMonitor


def test_health_reports_stale_camera_queue_pressure_without_stream_credentials(tmp_path):
    provider = PipelineProvider(replace(Settings(), vehicle_weights=tmp_path / "missing.pt"))
    camera = {
        "camera_id": "north",
        "name": "North",
        "state": "running",
        "processed_frames": 10,
        "last_error": None,
        "last_frame_at": (datetime.now(UTC) - timedelta(seconds=60)).isoformat(),
        "source": "rtsp://user:private-password@localhost/live?secret=value",
    }
    cameras = SimpleNamespace(list=lambda: [camera])
    intelligence = SimpleNamespace(status=lambda: {"queued": 16, "pending": 16}, list=lambda limit: [])
    result = SystemMonitor().snapshot(provider, cameras, intelligence, ParkingStore(tmp_path / "health.db"))
    assert result["status"] == "degraded" and result["database_ready"]
    assert result["cameras"][0]["stale"] is True
    assert result["process"]["rss_mib"] > 0
    assert len(result["warnings"]) == 3
    assert "private-password" not in str(result) and "secret=value" not in str(result)


def test_health_survives_unavailable_database_without_leaking_exception_text(tmp_path):
    class BrokenStore:
        @contextmanager
        def _connect(self):
            raise OSError("private credentials")
            yield  # pragma: no cover

    result = SystemMonitor().snapshot(
        PipelineProvider(),
        SimpleNamespace(list=lambda: []),
        SimpleNamespace(status=lambda: {"queued": 0}, list=lambda limit: []),
        BrokenStore(),
    )
    assert result["database_ready"] is False and result["status"] == "degraded"
    assert "credentials" not in str(result)


def test_system_health_requires_the_operational_api_key(tmp_path):
    provider = PipelineProvider(replace(Settings(), api_key="health-test", enrichment_enabled=False))
    with TestClient(create_app(provider, ParkingStore(tmp_path / "health.db"))) as client:
        assert client.get("/parking/system/health").status_code == 401
        response = client.get("/parking/system/health", headers={"X-API-Key": "health-test"})
        assert response.status_code == 200
        assert response.json()["database_ready"] and "enrichment" in response.json()
