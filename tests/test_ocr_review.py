import hashlib
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.domain import OCRResult
from app.main import PipelineProvider, create_app
from app.ocr_review import OCRReviewStore, ReviewConflict
from app.parking import ParkingStore
from scripts.evaluate_ocr import compare_reports, evaluate_snapshot
from scripts.prepare_ocr_review import prepare_samples


@pytest.fixture
def review(tmp_path):
    Image.new("RGB", (100, 80), "white").save(tmp_path / "source.jpg")
    annotations = {
        "images": [{"id": 1, "file_name": "source.jpg"}],
        "categories": [{"id": 1, "name": "license_plate"}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": box} for box in ([10, 20, 40, 20], [55, 20, 40, 20])],
    }
    path = tmp_path / "coco.json"
    path.write_text(json.dumps(annotations))
    media = tmp_path / "media"
    samples = prepare_samples(path, media, dataset="unit-fixture", split="test")
    store = OCRReviewStore(ParkingStore(tmp_path / "review.sqlite3"), media)
    store.import_samples(samples)
    return store, samples, path


def label(store, sample, text="30A12345", **kwargs):
    return store.label(
        sample["sample_id"],
        status="reviewed",
        text=text,
        reviewed_by="Unit-test reviewer",
        note="Synthetic unit-test label",
        revision=0,
        **kwargs,
    )


def test_import_is_idempotent_and_predictions_never_create_labels(review):
    store, samples, _ = review
    first = samples[0]["sample_id"]
    assert store.import_samples(samples) == {"inserted": 0, "unchanged": 2}
    store.predict(first, model="fake-unit-model", text="30A12345", confidence=0.99)
    row = store.get(first)
    assert row["text"] is None and row["status"] == "pending" and row["revision"] == 0
    assert row["prediction"]["text"] == "30A12345"
    assert "original_path" not in row and "crop_path" not in row
    before = store.export("test")["fingerprint"]
    store.predict(first, model="different-model", text="51B99999", confidence=0.95)
    assert store.export("test")["fingerprint"] == before
    assert store.image_path(first, "crop").is_file()


def test_review_history_revision_conflict_and_unreadable_labels(review):
    store, samples, _ = review
    before = store.export("test")["fingerprint"]
    row = label(store, samples[0], text="30a-123.45")
    assert row["text"] == "30A12345" and row["revision"] == 1
    with pytest.raises(ReviewConflict):
        label(store, samples[0])
    store.label(
        row["sample_id"], status="unreadable", text=None, reviewed_by="Second reviewer", note="Blur", revision=1
    )
    assert store.get(row["sample_id"])["text"] is None
    assert [entry["status"] for entry in store.history(row["sample_id"])] == ["reviewed", "unreadable"]
    assert store.export("test")["fingerprint"] != before
    store.import_samples(samples)
    assert store.get(row["sample_id"])["revision"] == 2


def test_source_images_cannot_leak_across_splits_and_paths_cannot_escape(review, tmp_path):
    store, samples, _ = review
    with pytest.raises(ValueError, match="different dataset splits"):
        store.import_samples([{**samples[0], "split": "validation"}])
    with pytest.raises(ValueError, match="inside"):
        store.import_samples([{**samples[0], "sample_id": "new", "crop_path": "../source.jpg"}])
    assert store.summary()["total"] == 2


@pytest.mark.parametrize("text", ["<script>", "12", "30Á12345", "=30A12345"])
def test_invalid_review_text_is_rejected(review, text):
    store, samples, _ = review
    with pytest.raises(ValueError, match="reviewed label"):
        label(store, samples[0], text=text)
    assert store.get(samples[0]["sample_id"])["revision"] == 0


@pytest.mark.parametrize("view", ["crop", "original"])
def test_changed_review_image_cannot_be_served_or_used_to_approve_a_label(review, view):
    store, samples, _ = review
    sample_id = samples[0]["sample_id"]
    store.image_path(sample_id, view).write_bytes(b"changed since import")
    with pytest.raises(ValueError, match="checksum changed"):
        store.image_path(sample_id, view)
    with pytest.raises(ValueError, match="checksum changed"):
        label(store, samples[0])
    assert store.get(sample_id)["revision"] == 0 and store.history(sample_id) == []
    settings = replace(Settings(), enrichment_enabled=False, ocr_review_root=store.media_root)
    with TestClient(create_app(PipelineProvider(settings), store.store)) as client:
        assert client.get(f"/parking/ocr/samples/{sample_id}/image?view={view}").status_code == 404
        response = client.put(
            f"/parking/ocr/samples/{sample_id}/label",
            json={
                "status": "reviewed",
                "text": "30A12345",
                "reviewed_by": "Unit fixture",
                "revision": 0,
                "confirmed": True,
            },
        )
        assert response.status_code == 400 and "checksum" in response.json()["detail"]


class NeverRecognize:
    def recognize(self, image):
        raise AssertionError("Unreviewed ground truth must not reach inference")


def test_evaluation_refuses_unreviewed_labels_and_does_not_reuse_predictions(review):
    store, samples, _ = review
    store.predict(samples[0]["sample_id"], model="fake", text="30A12345", confidence=1)
    with pytest.raises(ValueError, match="human review"):
        evaluate_snapshot(store.export("test"), store.media_root, NeverRecognize())
    with pytest.raises(ValueError, match="No reviewed"):
        evaluate_snapshot(store.export("test"), store.media_root, NeverRecognize(), allow_partial=True)


def test_evaluation_metrics_comparison_and_corruption_checks(review):
    store, samples, _ = review
    for sample, text in zip(samples, ("30A12345", "51B67890"), strict=True):
        label(store, sample, text=text)
    snapshot = store.export("test")
    targets = [row["text"] for row in snapshot["samples"]]

    class FakeOCR:
        def __init__(self, texts):
            self.texts = iter(texts)

        def recognize(self, image):
            return OCRResult(next(self.texts), 0.95)

    baseline = evaluate_snapshot(snapshot, store.media_root, FakeOCR(["WRONG123", targets[1]]))
    current = evaluate_snapshot(snapshot, store.media_root, FakeOCR([targets[0], "WRONG123"]))
    assert baseline["exact_match_accuracy"] == current["exact_match_accuracy"] == 0.5
    assert baseline["false_accepts"] == 1 and baseline["acceptance_precision"] == 0.5
    delta = compare_reports(current, baseline)
    assert delta["exact_match_delta"] == 0 and len(delta["fixed"]) == len(delta["regressed"]) == 1
    with pytest.raises(ValueError, match="same dataset"):
        compare_reports({**current, "dataset_fingerprint": "different"}, baseline)
    changed = json.loads(json.dumps(snapshot))
    changed["samples"][0]["text"] = "30A99999"
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate_snapshot(changed, store.media_root, NeverRecognize())
    store.image_path(snapshot["samples"][0]["sample_id"], "crop").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        evaluate_snapshot(snapshot, store.media_root, NeverRecognize())


def test_review_api_auth_confirmation_revision_and_export(review):
    store, samples, _ = review
    settings = replace(
        Settings(), api_key="review-test-key", ocr_review_root=store.media_root, enrichment_enabled=False
    )
    app = create_app(PipelineProvider(settings), store.store)
    sample_id = samples[0]["sample_id"]
    with TestClient(app) as client:
        assert client.get(f"/parking/ocr/samples/{sample_id}/image").status_code == 401
        assert client.get("/parking/ocr/export").status_code == 401
        client.headers["X-API-Key"] = "review-test-key"
        assert client.get("/parking/ocr/samples").json()["total"] == 2
        assert client.get(f"/parking/ocr/samples/{sample_id}/image").content.startswith(b"\x89PNG")
        payload = {"status": "reviewed", "text": "30A12345", "reviewed_by": "Operator", "revision": 0}
        route = f"/parking/ocr/samples/{sample_id}/label"
        assert client.put(route, json=payload).status_code == 400
        payload["confirmed"] = True
        assert client.put(route, json=payload).status_code == 200
        assert client.put(route, json=payload).status_code == 409
        snapshot = client.get("/parking/ocr/export").json()
        assert len(snapshot["samples"]) == 2 and len(snapshot["fingerprint"]) == 64
        assert "prediction" not in snapshot["samples"][0]
        assert client.get("/parking/ocr/export?format=csv").headers["content-type"].startswith("text/csv")
        assert client.get("/parking/ocr/samples/unknown").status_code == 404
        assert client.get("/parking/ocr/samples?split=invalid").status_code == 400
        assert (
            hashlib.sha256(client.get(f"/parking/ocr/samples/{sample_id}/image").content).hexdigest()
            == samples[0]["crop_sha256"]
        )
