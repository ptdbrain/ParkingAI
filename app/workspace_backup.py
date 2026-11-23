"""Verified local backups of SQLite and the immutable OCR images referenced by its snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import zipfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

CHUNK = 1024 * 1024
DEFAULT_MAX_BYTES = 4 * 1024**3
DATABASE_NAME = "database.sqlite3"


def _safe_name(name: str) -> bool:
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        return False
    path = PurePosixPath(name)
    return bool(
        path.parts
        and not path.is_absolute()
        and path.as_posix() == name
        and ".." not in path.parts
        and ":" not in path.parts[0]
    )


def _check_database(path: Path) -> None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA trusted_schema=OFF")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("SQLite foreign key check failed")


def _media_references(database: Path) -> tuple[dict[str, str], int]:
    references: dict[str, str] = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA trusted_schema=OFF")
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ocr_samples'").fetchone()
        rows = (
            connection.execute("SELECT original_path,original_sha256,crop_path,crop_sha256 FROM ocr_samples")
            if exists
            else []
        )
        count = 0
        for original, original_sha, crop, crop_sha in rows:
            count += 1
            for name, digest in ((original, original_sha), (crop, crop_sha)):
                if not _safe_name(name) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("Invalid OCR image reference in the snapshot")
                if name in references and references[name] != digest:
                    raise ValueError("Conflicting checksums for an OCR image")
                references[name] = digest
        has_tracking = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tracking_images'"
        ).fetchone()
        if has_tracking:
            for name, digest in connection.execute("SELECT path,sha256 FROM tracking_images"):
                if not _safe_name(name) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("Invalid tracking image reference")
                if name in references and references[name] != digest:
                    raise ValueError("Conflicting image checksums")
                references[name] = digest
        for table in ("safety_images", "layout_images"):
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if exists:
                for name, digest in connection.execute(f"SELECT path,sha256 FROM {table}"):
                    if not _safe_name(name) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError("Invalid safety/layout media reference")
                    if name in references and references[name] != digest:
                        raise ValueError("Conflicting media checksums")
                    references[name] = digest
    return references, count


def _write_member(bundle: zipfile.ZipFile, source: Path, name: str, expected: str | None = None) -> dict:
    digest, size = hashlib.sha256(), 0
    with source.open("rb") as content, bundle.open(name, "w", force_zip64=True) as destination:
        while chunk := content.read(CHUNK):
            digest.update(chunk)
            size += len(chunk)
            destination.write(chunk)
    checksum = digest.hexdigest()
    if expected is not None and checksum != expected:
        raise ValueError(f"OCR image checksum mismatch: {name}")
    return {"path": name, "size": size, "sha256": checksum}


def create_backup(database: Path, media_root: Path, output: Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> dict:
    """Publish a private archive only after SQLite, image hashes and archive verification pass."""
    if not database.is_file():
        raise ValueError("Source database does not exist")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Backup size limit must be a positive integer")
    if output.exists() or output.is_symlink():
        raise ValueError("Backup destination already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    media_root = media_root.resolve()
    with tempfile.TemporaryDirectory(prefix=".parking-backup-", dir=output.parent) as directory:
        staging = Path(directory)
        snapshot = staging / DATABASE_NAME
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(snapshot)) as destination:
                source.backup(destination)
                destination.execute("PRAGMA journal_mode=DELETE")
        _check_database(snapshot)
        references, count = _media_references(snapshot)
        if snapshot.stat().st_size > max_bytes:
            raise ValueError("Backup exceeds the configured uncompressed size limit")
        archive = staging / "backup.zip"
        files = []
        total_size = 0
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            files.append(_write_member(bundle, snapshot, DATABASE_NAME))
            total_size = files[0]["size"]
            for relative, expected in sorted(references.items()):
                image = (media_root / relative).resolve()
                if not image.is_relative_to(media_root) or not image.is_file():
                    raise ValueError(f"OCR image missing or outside its media root: {relative}")
                if total_size + image.stat().st_size > max_bytes:
                    raise ValueError("Backup exceeds the configured uncompressed size limit")
                files.append(_write_member(bundle, image, "media/" + relative, expected))
                total_size += files[-1]["size"]
            manifest = {
                "schema_version": 1,
                "created_at": datetime.now(UTC).isoformat(),
                "database": DATABASE_NAME,
                "media_root": "media",
                "ocr_samples": count,
                "files": files,
            }
            bundle.writestr("manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
        archive.chmod(0o600)
        verified = verify_backup(archive, max_bytes=max_bytes)
        # Hard-link publication refuses an existing destination even if a competing backup just created it.
        os.link(archive, output)
    return verified


def _validated_manifest(bundle: zipfile.ZipFile, max_bytes: int) -> dict:
    if not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("Backup size limit must be a positive integer")
    infos = bundle.infolist()
    names = [info.filename for info in infos]
    members = set(names)
    if len(infos) > 100_000 or len(members) != len(names) or "manifest.json" not in members:
        raise ValueError("Archive has duplicate, missing or excessive members")
    total = 0
    for info in infos:
        if (
            not _safe_name(info.filename)
            or info.is_dir()
            or stat.S_ISLNK(info.external_attr >> 16)
            or info.flag_bits & 1
            or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
        ):
            raise ValueError("Archive contains an unsafe or unsupported member")
        total += info.file_size
        if total > max_bytes:
            raise ValueError("Archive exceeds the configured uncompressed size limit")
    if bundle.getinfo("manifest.json").file_size > 8 * CHUNK:
        raise ValueError("Backup manifest is too large")
    manifest = json.loads(bundle.read("manifest.json"))
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("database") != DATABASE_NAME
        or manifest.get("media_root") != "media"
        or not isinstance(manifest.get("files"), list)
        or type(manifest.get("ocr_samples")) is not int
        or manifest["ocr_samples"] < 0
    ):
        raise ValueError("Unsupported backup manifest")
    expected = set()
    for record in manifest["files"]:
        if not isinstance(record, dict):
            raise ValueError("Invalid backup file descriptor")
        name = record.get("path")
        if (
            not _safe_name(name)
            or name in expected
            or (name != DATABASE_NAME and not name.startswith("media/"))
            or type(record.get("size")) is not int
            or record["size"] < 0
            or not isinstance(record.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
        ):
            raise ValueError("Invalid backup file descriptor")
        if name not in members or bundle.getinfo(name).file_size != record["size"]:
            raise ValueError("Backup file is missing or has an unexpected size")
        expected.add(name)
    if DATABASE_NAME not in expected or members != expected | {"manifest.json"}:
        raise ValueError("Archive members do not match the manifest")
    return manifest


def _read_member(bundle: zipfile.ZipFile, record: dict, destination=None) -> None:
    digest, size = hashlib.sha256(), 0
    with bundle.open(record["path"]) as content:
        while chunk := content.read(CHUNK):
            size += len(chunk)
            if size > record["size"]:
                raise ValueError("Backup member exceeded its declared size")
            digest.update(chunk)
            if destination is not None:
                destination.write(chunk)
    if size != record["size"] or digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Backup checksum mismatch: {record['path']}")


def _check_inventory(database: Path, manifest: dict) -> int:
    references, count = _media_references(database)
    archived = {record["path"]: record["sha256"] for record in manifest["files"]}
    if any(archived.get("media/" + name) != digest for name, digest in references.items()):
        raise ValueError("Restored database references images absent from this backup")
    if set(archived) != {DATABASE_NAME} | {"media/" + name for name in references} or count != manifest["ocr_samples"]:
        raise ValueError("Restored image inventory does not match the database snapshot")
    return count


def verify_backup(archive: Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> dict:
    """Check hashes, SQLite and image references using a disposable database, without restoring a workspace."""
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory(prefix=".parking-verify-") as directory:
        manifest = _validated_manifest(bundle, max_bytes)
        database = Path(directory) / DATABASE_NAME
        for record in manifest["files"]:
            if record["path"] == DATABASE_NAME:
                with database.open("xb") as destination:
                    _read_member(bundle, record, destination)
            else:
                _read_member(bundle, record)
        _check_database(database)
        _check_inventory(database, manifest)
    return {
        "verified": True,
        "created_at": manifest.get("created_at"),
        "files": len(manifest["files"]),
        "ocr_samples": manifest.get("ocr_samples", 0),
        "uncompressed_bytes": sum(r["size"] for r in manifest["files"]),
    }


def restore_backup(archive: Path, output: Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> dict:
    """Restore into a fresh directory, verifying every byte again before publishing it."""
    if output.exists() or output.is_symlink():
        raise ValueError("Restore destination already exists; choose a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".parking-restore-", dir=output.parent) as directory:
        staging = Path(directory)
        with zipfile.ZipFile(archive) as bundle:
            manifest = _validated_manifest(bundle, max_bytes)
            for record in manifest["files"]:
                target = staging / record["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as destination:
                    _read_member(bundle, record, destination)
                target.chmod(0o600)
        _check_database(staging / DATABASE_NAME)
        count = _check_inventory(staging / DATABASE_NAME, manifest)
        (staging / "media").mkdir(exist_ok=True)
        (staging / "RESTORE_INFO.json").write_text(
            json.dumps(
                {
                    "database": DATABASE_NAME,
                    "ocr_review_root": "media",
                    "restored_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )
        # Reserve the name exclusively, then replace only the empty directory we just created.
        output.mkdir(mode=0o700)
        try:
            os.replace(staging, output)
        except Exception:
            try:
                output.rmdir()
            except OSError:
                pass
            raise
    return {
        "restored": True,
        "database": str(output / DATABASE_NAME),
        "ocr_review_root": str(output / "media"),
        "ocr_samples": count,
        "files": len(manifest["files"]),
    }
