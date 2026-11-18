import json
import sqlite3
import stat
import warnings
import zipfile
from datetime import UTC, datetime, timedelta

import pytest
from PIL import Image

from app.ocr_review import OCRReviewStore
from app.parking import ParkingStore
from app.workspace_backup import create_backup, restore_backup, verify_backup
from scripts.prepare_ocr_review import prepare_samples


@pytest.fixture
def workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (80, 40), "white").save(source / "fixture.png")
    annotations = source / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "fixture.png"}],
                "categories": [{"id": 1, "name": "license_plate"}],
                "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 70, 30]}],
            }
        )
    )
    store = ParkingStore(source / "parking.db")
    review = OCRReviewStore(store, source / "media")
    sample = prepare_samples(annotations, review.media_root, dataset="synthetic-backup-fixture", split="test")[0]
    review.import_samples([sample])
    review.predict(sample["sample_id"], model="unit-model", text="30A99999", confidence=0.8)
    review.label(
        sample["sample_id"],
        status="reviewed",
        text="30A12345",
        reviewed_by="Unit fixture",
        note="Synthetic test label",
        revision=0,
    )
    store.create_spot("A", "A", (0, 0, 100, 100), hourly_rate=10000)
    store.assign_vehicle("A", "30A12345", "Toyota")
    start = datetime.now(UTC) - timedelta(hours=2)
    store.simulate_observation("A", observed_at=start)
    session = store.checkout("A", ended_at=start + timedelta(minutes=90))
    store.record_payment(session["id"])
    return store, review, sample


def test_complete_round_trip_preserves_images_labels_history_predictions_and_revenue(workspace, tmp_path):
    store, review, sample = workspace
    original = review.export("test")
    archive = tmp_path / "backup.zip"
    created = create_backup(store.database_path, review.media_root, archive)
    assert created["verified"] and created["files"] == 3 and created["ocr_samples"] == 1
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600
    assert verify_backup(archive) == created
    output = tmp_path / "restored"
    result = restore_backup(archive, output)
    restored_store = ParkingStore(output / "database.sqlite3")
    restored = OCRReviewStore(restored_store, output / "media")
    assert result["restored"] and restored_store.revenue_report()["paid_amount"] == 20000
    assert restored.export("test")["fingerprint"] == original["fingerprint"]
    assert restored.get(sample["sample_id"])["prediction"]["text"] == "30A99999"
    assert restored.history(sample["sample_id"])[0]["text"] == "30A12345"
    for view in ("crop", "original"):
        assert (
            restored.image_path(sample["sample_id"], view).read_bytes()
            == review.image_path(sample["sample_id"], view).read_bytes()
        )


def test_backup_and_restore_never_overwrite_existing_destinations(workspace, tmp_path):
    store, review, _ = workspace
    archive = tmp_path / "existing.zip"
    archive.write_bytes(b"keep this file")
    with pytest.raises(ValueError, match="already exists"):
        create_backup(store.database_path, review.media_root, archive)
    assert archive.read_bytes() == b"keep this file"
    directory = tmp_path / "existing"
    directory.mkdir()
    marker = directory / "keep.txt"
    marker.write_text("operator data")
    with pytest.raises(ValueError, match="already exists"):
        restore_backup(archive, directory)
    assert marker.read_text() == "operator data"


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_missing_or_modified_media_prevents_publication(workspace, tmp_path, damage):
    store, review, sample = workspace
    crop = review.image_path(sample["sample_id"], "crop")
    if damage == "missing":
        crop.unlink()
    else:
        crop.write_bytes(b"damaged image")
    archive = tmp_path / "invalid.zip"
    with pytest.raises(ValueError, match="missing|checksum"):
        create_backup(store.database_path, review.media_root, archive)
    assert not archive.exists()
    assert store.revenue_report()["paid_amount"] == 20000


def rewrite_archive(source, target, change):
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w") as output:
        for info in original.infolist():
            output.writestr(info.filename, change(info.filename, original.read(info.filename)))


def test_modified_archive_payload_is_rejected_before_restoration(workspace, tmp_path):
    store, review, _ = workspace
    archive = tmp_path / "good.zip"
    create_backup(store.database_path, review.media_root, archive)
    bad = tmp_path / "changed.zip"

    def corrupt(name, content):
        if name.startswith("media/crops/"):
            return b"x" * len(content)
        return content

    rewrite_archive(archive, bad, corrupt)
    with pytest.raises(ValueError, match="checksum"):
        verify_backup(bad)
    output = tmp_path / "never-published"
    with pytest.raises(ValueError, match="checksum"):
        restore_backup(bad, output)
    assert not output.exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute", "media/../escape", "C:\\outside", "."])
def test_unsafe_archive_members_cannot_escape_restore_root(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("manifest.json", "{}")
        bundle.writestr(name, "untrusted")
    with pytest.raises(ValueError, match="unsafe"):
        restore_backup(archive, tmp_path / "restored")
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "restored").exists()


def test_duplicate_archive_members_and_size_limit_are_rejected(workspace, tmp_path):
    store, review, _ = workspace
    archive = tmp_path / "good.zip"
    create_backup(store.database_path, review.media_root, archive)
    with pytest.raises(ValueError, match="size limit"):
        verify_backup(archive, max_bytes=10)
    duplicate = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(duplicate, "w") as bundle, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bundle.writestr("manifest.json", "{}")
        bundle.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="duplicate"):
        verify_backup(duplicate)


def test_databases_without_review_images_can_be_backed_up_and_restored(tmp_path):
    source = tmp_path / "old.db"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE original_data(value TEXT)")
        connection.execute("INSERT INTO original_data VALUES ('preserved')")
    archive = tmp_path / "old.zip"
    assert create_backup(source, tmp_path / "missing-media-root", archive)["ocr_samples"] == 0
    result = restore_backup(archive, tmp_path / "restored")
    with sqlite3.connect(result["database"]) as connection:
        assert connection.execute("SELECT value FROM original_data").fetchone()[0] == "preserved"


def test_verify_rejects_an_archive_that_omits_an_image_referenced_by_its_database(workspace, tmp_path):
    store, review, _ = workspace
    archive, bad = tmp_path / "good.zip", tmp_path / "incomplete.zip"
    create_backup(store.database_path, review.media_root, archive)
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(bad, "w") as output:
        manifest = json.loads(original.read("manifest.json"))
        omitted = next(row["path"] for row in manifest["files"] if row["path"].startswith("media/crops/"))
        manifest["files"] = [row for row in manifest["files"] if row["path"] != omitted]
        for info in original.infolist():
            if info.filename not in {"manifest.json", omitted}:
                output.writestr(info.filename, original.read(info.filename))
        output.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="references images absent"):
        verify_backup(bad)
    with pytest.raises(ValueError, match="references images absent"):
        restore_backup(bad, tmp_path / "not-restored")
    assert not (tmp_path / "not-restored").exists()


def test_backup_of_a_live_wal_database_is_a_self_contained_snapshot(tmp_path):
    source = tmp_path / "wal.sqlite3"
    with sqlite3.connect(source) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        connection.execute("CREATE TABLE important_data(value TEXT)")
        connection.execute("INSERT INTO important_data VALUES ('committed-in-wal')")
        connection.commit()
        archive = tmp_path / "wal.zip"
        create_backup(source, tmp_path / "no-images", archive)
        result = restore_backup(archive, tmp_path / "restored-wal")
    with sqlite3.connect(result["database"]) as restored:
        assert restored.execute("SELECT value FROM important_data").fetchone()[0] == "committed-in-wal"
        assert restored.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
