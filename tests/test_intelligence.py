import io
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.intelligence import OllamaVehicleDescriber, VehicleIntelligence, VehicleReIdentifier
from app.parking import ParkingStore


class FakeReIdentifier:
    def embed(self, image):
        vector = np.zeros(512, np.float32)
        vector[int(image[0, 0, 0]) % 512] = 1
        return vector


class FakeDescriber:
    def describe(self, image):
        return {
            "attributes": {
                "vehicle_type": "car",
                "make": None,
                "model": None,
                "color": "white",
                "description": "A white car",
                "confidence": 0.8,
            },
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }


def test_appearance_matches_persist_and_do_not_modify_billing(tmp_path):
    store = ParkingStore(tmp_path / "test.db")
    service = VehicleIntelligence(store, Settings(), FakeReIdentifier(), FakeDescriber())
    image = np.zeros((20, 30, 3), np.uint8)
    first = service.analyze(image, plate="30A12345", camera_id="north", spot_id="A")
    second = service.analyze(image, camera_id="south", spot_id="B")
    assert first["matches"] == []
    assert second["matches"][0]["plate"] == "30A12345"
    assert second["matches"][0]["similarity"] == 1
    assert second["plate"] is None  # Similarity never silently becomes an authoritative plate.
    assert second["status"] == "complete"
    assert "embedding" not in second
    assert second["usage"]["input_tokens"] == 10
    image[0, 0, 0] = 1
    assert service.analyze(image)["matches"] == []
    restored = VehicleIntelligence(store, Settings(), FakeReIdentifier(), FakeDescriber())
    assert len(restored.list(plate="30a-12345")) == 1
    assert store.list_sessions() == []
    assert store.revenue_report()["paid_amount"] == 0


def test_vlm_failure_preserves_reid_results(tmp_path):
    class FailedDescriber:
        def describe(self, image):
            raise TimeoutError("private endpoint credentials must not appear in API results")

    service = VehicleIntelligence(ParkingStore(tmp_path / "test.db"), Settings(), FakeReIdentifier(), FailedDescriber())
    result = service.analyze(np.zeros((20, 20, 3), np.uint8))
    assert result["status"] == "partial"
    assert result["errors"] == {"vlm": "TimeoutError"}
    assert "credentials" not in str(result)


def test_ollama_request_schema_image_and_usage_are_verified():
    calls = []
    content = {
        "vehicle_type": "car",
        "make": None,
        "model": None,
        "color": "white",
        "description": "A parked vehicle",
        "confidence": 0.8,
    }

    def opener(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(
            json.dumps(
                {"message": {"content": json.dumps(content)}, "prompt_eval_count": 12, "eval_count": 24}
            ).encode()
        )

    service = OllamaVehicleDescriber(Settings(), opener)
    result = service.describe(np.zeros((40, 60, 3), np.uint8))
    request, timeout = calls[0]
    payload = json.loads(request.data)
    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert payload["stream"] is False
    assert payload["messages"][0]["images"]
    assert payload["format"]["additionalProperties"] is False
    assert timeout == 30
    assert result["usage"] == {"input_tokens": 12, "output_tokens": 24}
    assert result["attributes"]["make"] is None


@pytest.mark.parametrize(
    "response",
    [
        {"message": {"content": "not-json"}},
        {"message": {"content": '{"vehicle_type":"car","confidence":2}'}},
        {"message": {"content": "{}"}},
    ],
)
def test_ollama_rejects_unstructured_or_invalid_output(response):
    service = OllamaVehicleDescriber(Settings(), lambda *args, **kwargs: io.BytesIO(json.dumps(response).encode()))
    with pytest.raises(ValueError):
        service.describe(np.zeros((20, 20, 3), np.uint8))


def test_reid_requires_valid_embedding_and_uses_rgb_raw_input(tmp_path):
    class Net:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, outputs, inputs):
            self.blob = inputs["input"]
            return [np.ones((1, 512), np.float32)]

    net = Net()
    model = VehicleReIdentifier(tmp_path / "unused.onnx", net)
    image = np.full((20, 30, 3), (10, 20, 30), np.uint8)
    vector = model.embed(image)
    assert vector.shape == (512,)
    assert np.linalg.norm(vector) == pytest.approx(1)
    assert net.blob.shape == (1, 3, 208, 208)
    assert net.blob[0, :, 0, 0].tolist() == [30, 20, 10]
    with pytest.raises(ValueError):
        model.embed(np.zeros((0, 0, 3), np.uint8))


def test_disabled_enrichment_cannot_queue_or_analyze(tmp_path):
    service = VehicleIntelligence(ParkingStore(tmp_path / "test.db"), replace(Settings(), enrichment_enabled=False))
    image = np.zeros((20, 20, 3), np.uint8)
    assert not service.submit(image, camera_id="north", spot_id="A", plate=None)
    with pytest.raises(ValueError, match="disabled"):
        service.analyze(image)


def test_ollama_round_trip_over_real_http(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            content = {
                "vehicle_type": "car",
                "make": None,
                "model": None,
                "color": "white",
                "description": "A parked car",
                "confidence": 0.8,
            }
            response = json.dumps(
                {"message": {"content": json.dumps(content)}, "prompt_eval_count": 5, "eval_count": 10}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = replace(Settings(), vlm_url=f"http://127.0.0.1:{server.server_port}")
        service = VehicleIntelligence(ParkingStore(tmp_path / "http.db"), settings, FakeReIdentifier())
        insight = service.analyze(np.zeros((20, 30, 3), np.uint8))
        assert insight["status"] == "complete"
        assert insight["usage"] == {"input_tokens": 5, "output_tokens": 10}
        assert calls[0][0] == "/api/chat"
        assert calls[0][1]["messages"][0]["images"]
        assert service.list()[0]["attributes"]["color"] == "white"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def wait_for_processed(service, count):
    deadline = time.monotonic() + 2
    while service.status()["processed"] < count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert service.status()["processed"] == count


def test_enrichment_suppresses_repeats_but_allows_changed_plate_and_returning_vehicle(tmp_path):
    service = VehicleIntelligence(ParkingStore(tmp_path / "dedup.db"), Settings(), FakeReIdentifier(), FakeDescriber())
    image = np.zeros((100, 80, 3), np.uint8)
    service.start()
    try:
        assert service.submit(image, camera_id="north", spot_id="A", plate="30a-12345")
        wait_for_processed(service, 1)
        for _ in range(20):
            assert not service.submit(image, camera_id="north", spot_id="A", plate="30A12345")
        assert service.submit(image, camera_id="north", spot_id="A", plate="30A99999")
        wait_for_processed(service, 2)
        service.forget_region("north", "A")
        assert service.submit(image, camera_id="north", spot_id="A", plate="30A99999")
        wait_for_processed(service, 3)
        assert service.status()["suppressed"] >= 20
        assert len(service.list()) == 3
    finally:
        service.shutdown()


def test_unknown_plate_appearance_change_can_trigger_fresh_analysis(tmp_path):
    service = VehicleIntelligence(
        ParkingStore(tmp_path / "unknown.db"), Settings(), FakeReIdentifier(), FakeDescriber()
    )
    service.start()
    try:
        image = np.zeros((30, 20, 3), np.uint8)
        assert service.submit(image, camera_id="north", spot_id="A", plate=None)
        wait_for_processed(service, 1)
        assert not service.submit(image, camera_id="north", spot_id="A", plate=None)
        assert service.submit(np.full_like(image, 255), camera_id="north", spot_id="A", plate=None)
        wait_for_processed(service, 2)
    finally:
        service.shutdown()


def test_enrichment_queue_is_bounded_and_shutdown_releases_discarded_work(tmp_path):
    service = VehicleIntelligence(ParkingStore(tmp_path / "queue.db"), Settings(), FakeReIdentifier(), FakeDescriber())
    image = np.zeros((1000, 20, 3), np.uint8)
    for i in range(16):
        assert service.submit(image, camera_id="north", spot_id=str(i), plate=None)
    assert not service.submit(image, camera_id="north", spot_id="overflow", plate=None)
    assert service.status()["queued"] == 16
    assert service.status()["queue_full"] == 1
    queued_image = service._queue.queue[0][0]
    assert max(queued_image.shape[:2]) == service.settings.vlm_max_image_size
    service.shutdown()
    assert service.status()["queued"] == service.status()["pending"] == 0
    assert service.submit(image, camera_id="north", spot_id="0", plate=None)
