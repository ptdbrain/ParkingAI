"""Local OCR annotation with separate predictions, reviewer history and reproducible exports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from app.parking import ParkingStore, transactional
from app.text import normalize_plate_text

SPLITS = {"train", "validation", "test"}
STATUSES = {"pending", "reviewed", "unreadable"}


class ReviewConflict(ValueError):
    """The reviewer edited an older revision of a sample."""


def dataset_fingerprint(samples: list[dict]) -> str:
    """Hash inputs and reviewed labels, excluding model predictions and export time."""
    payload = json.dumps(sorted(samples, key=lambda item: item["sample_id"]), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class OCRReviewStore:
    def __init__(self, store: ParkingStore, media_root: Path) -> None:
        self.store, self.media_root = store, media_root.resolve()
        with store._connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS ocr_samples (
                    sample_id TEXT PRIMARY KEY, dataset TEXT NOT NULL, group_id TEXT NOT NULL,
                    split TEXT NOT NULL, original_path TEXT NOT NULL, crop_path TEXT NOT NULL,
                    original_sha256 TEXT NOT NULL, crop_sha256 TEXT NOT NULL, bbox TEXT NOT NULL,
                    source TEXT NOT NULL, imported_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', text TEXT, reviewed_by TEXT,
                    note TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0, reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS ocr_samples_split ON ocr_samples(split, status);
                CREATE TABLE IF NOT EXISTS ocr_predictions (
                    id INTEGER PRIMARY KEY, sample_id TEXT NOT NULL REFERENCES ocr_samples(sample_id),
                    model TEXT NOT NULL, text TEXT NOT NULL, confidence REAL NOT NULL, predicted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ocr_predictions_sample ON ocr_predictions(sample_id, id);
                CREATE TABLE IF NOT EXISTS ocr_label_history (
                    sample_id TEXT NOT NULL REFERENCES ocr_samples(sample_id), revision INTEGER NOT NULL,
                    label TEXT NOT NULL, PRIMARY KEY(sample_id, revision)
                );
            """)

    @property
    def database_path(self) -> Path:
        return self.store.database_path

    def _connect(self):
        return self.store._connect()

    @transactional
    def import_samples(self, samples: list[dict]) -> dict:
        """Insert idempotently; copies of an image cannot enter different splits."""
        inserted = 0
        with self._connect() as connection:
            for sample in samples:
                if sample["split"] not in SPLITS:
                    raise ValueError("split must be train, validation or test")
                for field in ("original_path", "crop_path"):
                    self._asset_path(sample[field])
                collision = connection.execute(
                    "SELECT split FROM ocr_samples WHERE group_id=? AND split!=?",
                    (sample["group_id"], sample["split"]),
                ).fetchone()
                if collision:
                    raise ValueError("The same source image cannot occur in different dataset splits")
                old = connection.execute(
                    "SELECT * FROM ocr_samples WHERE sample_id=?", (sample["sample_id"],)
                ).fetchone()
                if old:
                    if old["crop_sha256"] != sample["crop_sha256"] or old["split"] != sample["split"]:
                        raise ValueError("Existing sample content or split changed")
                    continue
                connection.execute(
                    """INSERT INTO ocr_samples(sample_id,dataset,group_id,split,original_path,crop_path,
                    original_sha256,crop_sha256,bbox,source,imported_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        sample["sample_id"],
                        sample["dataset"],
                        sample["group_id"],
                        sample["split"],
                        sample["original_path"],
                        sample["crop_path"],
                        sample["original_sha256"],
                        sample["crop_sha256"],
                        json.dumps(sample["bbox"]),
                        sample["source"],
                        datetime.now(UTC).isoformat(),
                    ),
                )
                inserted += 1
        return {"inserted": inserted, "unchanged": len(samples) - inserted}

    def _asset_path(self, relative: str) -> Path:
        path = (self.media_root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(self.media_root) or not path.is_file():
            raise ValueError("OCR image must be an existing file inside OCR_REVIEW_ROOT")
        return path

    def image_path(self, sample_id: str, view: str) -> Path:
        if view not in {"crop", "original"}:
            raise ValueError("view must be crop or original")
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM ocr_samples WHERE sample_id=?", (sample_id,)).fetchone()
        if row is None:
            raise ValueError("OCR sample not found")
        path = self._asset_path(row[view + "_path"])
        with path.open("rb") as content:
            checksum = hashlib.file_digest(content, "sha256").hexdigest()
        if checksum != row[view + "_sha256"]:
            raise ValueError("OCR image checksum changed; restore the original image before reviewing")
        return path

    def summary(self) -> dict:
        with self._connect() as connection:
            rows = connection.execute("SELECT split,status,COUNT(*) AS count FROM ocr_samples GROUP BY split,status")
            counts = {split: dict.fromkeys(sorted(STATUSES), 0) for split in sorted(SPLITS)}
            for row in rows:
                counts[row["split"]][row["status"]] = row["count"]
        return {"splits": counts, "total": sum(sum(group.values()) for group in counts.values())}

    def list(self, *, split: str = "test", status: str = "pending", limit: int = 50, offset: int = 0) -> dict:
        if split not in SPLITS or status not in STATUSES | {"all"} or not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid OCR review filter or pagination")
        condition = "split=?" + (" AND status=?" if status != "all" else "")
        values = [split] + ([status] if status != "all" else [])
        with self._connect() as connection:
            total = connection.execute(f"SELECT COUNT(*) FROM ocr_samples WHERE {condition}", values).fetchone()[0]
            rows = connection.execute(
                f"SELECT sample_id FROM ocr_samples WHERE {condition} ORDER BY sample_id LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return {"total": total, "items": [self.get(row["sample_id"]) for row in rows]}

    def get(self, sample_id: str) -> dict:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM ocr_samples WHERE sample_id=?", (sample_id,)).fetchone()
            if row is None:
                raise ValueError("OCR sample not found")
            prediction = connection.execute(
                "SELECT model,text,confidence,predicted_at FROM ocr_predictions "
                "WHERE sample_id=? ORDER BY id DESC LIMIT 1",
                (sample_id,),
            ).fetchone()
        result = dict(row)
        result.pop("original_path")
        result.pop("crop_path")
        result["bbox"] = json.loads(result["bbox"])
        result["prediction"] = dict(prediction) if prediction else None
        return result

    @transactional
    def predict(self, sample_id: str, *, model: str, text: str, confidence: float) -> None:
        import math

        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Invalid prediction confidence")
        self.get(sample_id)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO ocr_predictions(sample_id,model,text,confidence,predicted_at) VALUES (?,?,?,?,?)",
                (sample_id, model, text, confidence, datetime.now(UTC).isoformat()),
            )

    @transactional
    def label(
        self, sample_id: str, *, status: str, text: str | None, reviewed_by: str, note: str, revision: int
    ) -> dict:
        if status not in STATUSES or not 1 <= len(reviewed_by.strip()) <= 80 or len(note) > 500:
            raise ValueError("Choose a review status and enter a reviewer name (1..80 characters)")
        normalized = normalize_plate_text(text or "")
        if status == "reviewed":
            if not re.fullmatch(r"[A-Za-z0-9 .-]+", text or "") or not re.fullmatch(r"[A-Z0-9]{5,12}", normalized):
                raise ValueError(
                    "A reviewed label must contain 5..12 ASCII letters/digits; spaces, dots and hyphens allowed"
                )
        elif text:
            raise ValueError("Pending or unreadable samples must not carry a ground-truth plate")
        current = self.get(sample_id)
        if current["revision"] != revision:
            raise ReviewConflict("This sample was updated elsewhere; reload before saving")
        # A reviewer must see the same image bytes that evaluation and backup refer to.
        self.image_path(sample_id, "crop")
        self.image_path(sample_id, "original")
        now = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                """UPDATE ocr_samples SET status=?,text=?,reviewed_by=?,note=?,revision=revision+1,reviewed_at=?
                WHERE sample_id=?""",
                (status, normalized if status == "reviewed" else None, reviewed_by.strip(), note, now, sample_id),
            )
            result = self.get(sample_id)
            audit = {key: result[key] for key in ("status", "text", "reviewed_by", "note", "revision", "reviewed_at")}
            connection.execute(
                "INSERT INTO ocr_label_history VALUES (?,?,?)", (sample_id, revision + 1, json.dumps(audit))
            )
        return result

    def history(self, sample_id: str) -> list[dict]:
        self.get(sample_id)
        with self._connect() as connection:
            return [
                json.loads(row[0])
                for row in connection.execute(
                    "SELECT label FROM ocr_label_history WHERE sample_id=? ORDER BY revision",
                    (sample_id,),
                )
            ]

    def export(self, split: str) -> dict:
        if split not in SPLITS:
            raise ValueError("Invalid dataset split")
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM ocr_samples WHERE split=? ORDER BY sample_id", (split,)).fetchall()
        samples = [
            {
                "sample_id": row["sample_id"],
                "dataset": row["dataset"],
                "group_id": row["group_id"],
                "split": row["split"],
                "crop_path": row["crop_path"],
                "crop_sha256": row["crop_sha256"],
                "source": row["source"],
                "status": row["status"],
                "text": row["text"],
                "reviewed_by": row["reviewed_by"],
                "revision": row["revision"],
                "reviewed_at": row["reviewed_at"],
            }
            for row in rows
        ]
        return {
            "schema_version": 1,
            "media_root": str(self.media_root),
            "split": split,
            "exported_at": datetime.now(UTC).isoformat(),
            "fingerprint": dataset_fingerprint(samples),
            "samples": samples,
            "scope": "Human/upstream labels are separate from model predictions",
        }


def export_csv(snapshot: dict) -> str:
    output = io.StringIO(newline="")
    fields = ["sample_id", "dataset", "group_id", "split", "status", "text", "reviewed_by", "revision", "crop_path"]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for sample in snapshot["samples"]:
        # Spreadsheet exports must not turn reviewer-provided text into formulas.
        writer.writerow(
            {k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for k, v in sample.items()}
        )
    return "\ufeff" + output.getvalue()
