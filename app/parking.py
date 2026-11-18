from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, date, datetime
from functools import wraps
from pathlib import Path
from zoneinfo import ZoneInfo

from app.domain import ANPRResult, PlateRecognition
from app.geometry import vehicle_overlaps_region
from app.text import normalize_plate_text

LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def transactional(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._connect() as connection:
            if not connection.in_transaction:
                connection.execute("BEGIN IMMEDIATE")
            return method(self, *args, **kwargs)

    return wrapper


class ParkingStore:
    """SQLite-backed parking assignments, observations, alerts, and billing."""

    def __init__(
        self,
        database_path: str | Path = "parking.sqlite3",
        *,
        detection_confidence: float = 0.25,
        ocr_confidence: float = 0.7,
    ) -> None:
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (detection_confidence, ocr_confidence)):
            raise ValueError("Confidence thresholds must be between 0 and 1")
        self.detection_confidence = detection_confidence
        self.ocr_confidence = ocr_confidence
        self._local = threading.local()
        self.database_path = Path(database_path)
        if str(self.database_path) != ":memory:":
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
        if str(self.database_path) == ":memory:":
            raise ValueError("Use a file-backed SQLite database")
        new_database = not self.database_path.exists()
        self._initialize()
        if new_database:
            self.database_path.chmod(0o600)

    @contextmanager
    def _connect(self):
        existing = getattr(self._local, "connection", None)
        if existing is not None:
            yield existing
            return
        connection = sqlite3.connect(str(self.database_path), timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        self._local.connection = connection
        try:
            with connection:
                yield connection
        finally:
            self._local.connection = None
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS observation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, spot_id TEXT NOT NULL,
                    plate TEXT, status TEXT NOT NULL, observed_at TEXT NOT NULL, source_id TEXT,
                    detection_confidence REAL, ocr_confidence REAL
                );
                CREATE INDEX IF NOT EXISTS observation_history_plate ON observation_history(plate, id);
                CREATE TABLE IF NOT EXISTS spot_observations (
                    spot_id TEXT PRIMARY KEY, status TEXT NOT NULL, plate TEXT, observed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS contract_invoices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, contract_id INTEGER NOT NULL,
                    period TEXT NOT NULL, amount INTEGER NOT NULL, paid_at TEXT, payment_method TEXT,
                    UNIQUE(contract_id, period), FOREIGN KEY(contract_id) REFERENCES parking_contracts(id)
                );
                CREATE TABLE IF NOT EXISTS parking_spots (
                    spot_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    x1 INTEGER NOT NULL,
                    y1 INTEGER NOT NULL,
                    x2 INTEGER NOT NULL,
                    y2 INTEGER NOT NULL,
                    ownership_status TEXT NOT NULL DEFAULT 'available',
                    assigned_plate TEXT,
                    vehicle_make TEXT,
                    hourly_rate INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS parking_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    spot_id TEXT NOT NULL REFERENCES parking_spots(spot_id),
                    plate TEXT NOT NULL,
                    vehicle_make TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_seconds INTEGER,
                    amount INTEGER
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_session_per_spot
                    ON parking_sessions(spot_id) WHERE ended_at IS NULL;
                CREATE TABLE IF NOT EXISTS departure_reviews (
                    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES parking_sessions(id),
                    spot_id TEXT NOT NULL, source_id TEXT, detected_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', reviewed_by TEXT, reviewed_at TEXT,
                    note TEXT NOT NULL DEFAULT '', confirmed_ended_at TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_pending_departure
                    ON departure_reviews(session_id) WHERE status='pending';
                CREATE INDEX IF NOT EXISTS departure_spot_status ON departure_reviews(spot_id,status);
                CREATE TABLE IF NOT EXISTS parking_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    spot_id TEXT,
                    type TEXT NOT NULL,
                    plate TEXT NOT NULL,
                    expected_plate TEXT,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS parking_contracts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    spot_id TEXT NOT NULL REFERENCES parking_spots(spot_id),
                    contract_type TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    customer_phone TEXT,
                    plate TEXT NOT NULL,
                    vehicle_make TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT,
                    monthly_rate INTEGER NOT NULL DEFAULT 0,
                    deposit INTEGER NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS parking_payments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES parking_sessions(id),
                    spot_id TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    payment_method TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'paid',
                    paid_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_payment_per_session
                    ON parking_payments(session_id);
                """
            )

            columns = {row["name"] for row in connection.execute("PRAGMA table_info(parking_sessions)")}
            if "hourly_rate" not in columns:
                connection.execute("ALTER TABLE parking_sessions ADD COLUMN hourly_rate INTEGER")
                connection.execute(
                    "UPDATE parking_sessions SET hourly_rate = "
                    "(SELECT hourly_rate FROM parking_spots WHERE spot_id=parking_sessions.spot_id)"
                )

    @transactional
    def create_spot(
        self,
        spot_id: str,
        name: str,
        bbox: tuple[int, int, int, int],
        *,
        ownership_status: str = "available",
        hourly_rate: int = 0,
    ) -> dict[str, object]:
        self._validate_layout(spot_id, name, bbox, hourly_rate)
        x1, y1, x2, y2 = (int(value) for value in bbox)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have x2 > x1 and y2 > y1")
        if ownership_status not in {"available", "purchased", "rented"}:
            raise ValueError("ownership_status must be available, purchased, or rented")
        if hourly_rate < 0:
            raise ValueError("hourly_rate must be non-negative")
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO parking_spots
                (spot_id, name, x1, y1, x2, y2, ownership_status, hourly_rate, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (spot_id, name, x1, y1, x2, y2, ownership_status, hourly_rate, _now().isoformat()),
            )
        return self.get_spot(spot_id)

    def get_spot(self, spot_id: str) -> dict[str, object]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM parking_spots WHERE spot_id = ?", (spot_id,)).fetchone()
        if row is None:
            raise ValueError(f"parking spot not found: {spot_id}")
        return _spot_dict(row)

    def list_spots(self) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM parking_spots ORDER BY spot_id").fetchall()
        return [_spot_dict(row) for row in rows]

    def _validate_layout(self, spot_id, name, bbox, hourly_rate):
        if not spot_id.strip() or not name.strip() or len(bbox) != 4:
            raise ValueError("spot_id, name and four bbox coordinates are required")
        x1, y1, x2, y2 = bbox
        if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1 or x2 > 2000 or y2 > 1200:
            raise ValueError("bbox must fit within the 2000x1200 map")
        if hourly_rate < 0:
            raise ValueError("hourly_rate must be non-negative")
        for spot in self.list_spots():
            if spot["spot_id"] != spot_id and x1 < spot["x2"] and x2 > spot["x1"]:
                if y1 < spot["y2"] and y2 > spot["y1"]:
                    raise ValueError("bbox overlaps another spot")

    @transactional
    def update_spot(self, spot_id, *, name, bbox, hourly_rate):
        self.get_spot(spot_id)
        self._validate_layout(spot_id, name, bbox, hourly_rate)
        with self._connect() as connection:
            connection.execute(
                "UPDATE parking_spots SET name=?, x1=?, y1=?, x2=?, y2=?, hourly_rate=? WHERE spot_id=?",
                (name.strip(), *bbox, hourly_rate, spot_id),
            )
        return self.get_spot(spot_id)

    def dashboard_spots(self) -> list[dict[str, object]]:
        rendered = []
        for spot in self.list_spots():
            with self._connect() as connection:
                state = connection.execute(
                    "SELECT * FROM spot_observations WHERE spot_id=?", (spot["spot_id"],)
                ).fetchone()
            session = self.active_session(str(spot["spot_id"]))
            rendered.append(
                {
                    **spot,
                    "status": state["status"] if state else ("occupied" if session else "empty"),
                    "detected_plate": state["plate"] if state else None,
                    "observed_at": state["observed_at"] if state else None,
                    "session": session,
                }
            )
        return rendered

    @transactional
    def assign_vehicle(self, spot_id: str, plate: str, vehicle_make: str) -> dict[str, object]:
        normalized_plate = normalize_plate_text(plate)
        if not normalized_plate:
            raise ValueError("plate must contain at least one alphanumeric character")
        if not vehicle_make.strip():
            raise ValueError("vehicle_make is required")
        if any(c["active"] and c["spot_id"] == spot_id for c in self.list_contracts()):
            raise ValueError("Cancel existing contract before changing vehicle")
        if self.active_session(spot_id):
            raise ValueError("Checkout before changing vehicle assignment")
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE parking_spots
                SET assigned_plate = ?, vehicle_make = ?,
                    ownership_status = CASE WHEN ownership_status = 'available' THEN 'rented'
                                            ELSE ownership_status END
                WHERE spot_id = ?""",
                (normalized_plate, vehicle_make.strip(), spot_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"parking spot not found: {spot_id}")
        return self.get_spot(spot_id)

    @transactional
    def create_contract(
        self,
        spot_id: str,
        *,
        contract_type: str,
        customer_name: str,
        plate: str,
        vehicle_make: str,
        start_date: str,
        end_date: str | None = None,
        customer_phone: str | None = None,
        monthly_rate: int = 0,
        deposit: int = 0,
    ) -> dict[str, object]:
        if contract_type not in {"purchase", "rental"}:
            raise ValueError("contract_type must be purchase or rental")
        if not customer_name.strip() or not vehicle_make.strip():
            raise ValueError("customer_name and vehicle_make are required")
        normalized_plate = normalize_plate_text(plate)
        if not normalized_plate:
            raise ValueError("plate must contain at least one alphanumeric character")
        if monthly_rate < 0 or deposit < 0:
            raise ValueError("monthly_rate and deposit must be non-negative")
        start = date.fromisoformat(start_date)
        start_date = start.isoformat()
        end_date = date.fromisoformat(end_date).isoformat() if end_date else None
        if contract_type == "rental" and not end_date:
            raise ValueError("Rental requires end_date")
        if end_date and date.fromisoformat(end_date) < start:
            raise ValueError("end_date must not precede start_date")
        if any(c["active"] and c["spot_id"] == spot_id for c in self.list_contracts()):
            raise ValueError("Cancel the existing contract before creating another")
        self.get_spot(spot_id)
        if self.active_session(spot_id):
            raise ValueError("Checkout before creating contract")
        with self._connect() as connection:
            connection.execute(
                "UPDATE parking_spots SET ownership_status=?, assigned_plate=?, vehicle_make=? WHERE spot_id=?",
                ("purchased" if contract_type == "purchase" else "rented", normalized_plate, vehicle_make, spot_id),
            )
            cursor = connection.execute(
                """INSERT INTO parking_contracts
                (spot_id, contract_type, customer_name, customer_phone, plate, vehicle_make,
                 start_date, end_date, monthly_rate, deposit, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    spot_id,
                    contract_type,
                    customer_name.strip(),
                    customer_phone,
                    normalized_plate,
                    vehicle_make.strip(),
                    start_date,
                    end_date,
                    monthly_rate,
                    deposit,
                    _now().isoformat(),
                ),
            )
            row = connection.execute("SELECT * FROM parking_contracts WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def list_contracts(self, *, active_only: bool = False) -> list[dict[str, object]]:
        query = "SELECT * FROM parking_contracts"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY id DESC"
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        contracts = [dict(row) for row in rows]
        today = _now().astimezone(LOCAL_TZ).date().isoformat()
        for contract in contracts:
            contract["status"] = (
                "cancelled"
                if not contract["active"]
                else "scheduled"
                if contract["start_date"] > today
                else "expired"
                if contract["end_date"] and contract["end_date"] < today
                else "active"
            )
        return contracts

    @transactional
    def renew_contract(self, contract_id, end_date):
        end = date.fromisoformat(end_date)
        end_date = end.isoformat()
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM parking_contracts WHERE id=?", (contract_id,)).fetchone()
            if row is None or not row["active"] or row["contract_type"] != "rental":
                raise ValueError("Active rental contract not found")
            if end <= date.fromisoformat(row["end_date"]):
                raise ValueError("Renewal must extend end_date")
            connection.execute("UPDATE parking_contracts SET end_date=? WHERE id=?", (end_date, contract_id))
        return next(c for c in self.list_contracts() if c["id"] == contract_id)

    @transactional
    def cancel_contract(self, contract_id):
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM parking_contracts WHERE id=?", (contract_id,)).fetchone()
            if row is None or not row["active"]:
                raise ValueError("Active contract not found")
            if self.active_session(row["spot_id"]):
                raise ValueError("Checkout before cancelling contract")
            connection.execute("UPDATE parking_contracts SET active=0 WHERE id=?", (contract_id,))
            connection.execute(
                "UPDATE parking_spots SET ownership_status='available', assigned_plate=NULL, "
                "vehicle_make=NULL WHERE spot_id=?",
                (row["spot_id"],),
            )
        return {"id": contract_id, "status": "cancelled"}

    def active_session(self, spot_id: str) -> dict[str, object] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM parking_sessions WHERE spot_id = ? AND ended_at IS NULL", (spot_id,)
            ).fetchone()
        return _session_dict(row) if row else None

    def list_alerts(self, *, unresolved_only: bool = False) -> list[dict[str, object]]:
        query = "SELECT * FROM parking_alerts"
        if unresolved_only:
            query += " WHERE resolved = 0"
        query += " ORDER BY id DESC"
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        return [dict(row) for row in rows]

    def resolve_alert(self, alert_id: int) -> dict[str, object]:
        with self._connect() as connection:
            cursor = connection.execute("UPDATE parking_alerts SET resolved = 1 WHERE id = ?", (alert_id,))
            if cursor.rowcount != 1:
                raise ValueError(f"parking alert not found: {alert_id}")
            row = connection.execute("SELECT * FROM parking_alerts WHERE id = ?", (alert_id,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def readable_plate(self, plate: PlateRecognition) -> bool:
        """Require a complete ASCII plate and usable detector/OCR scores."""
        return (
            re.fullmatch(r"[A-Z0-9]{7,10}", normalize_plate_text(plate.text)) is not None
            and math.isfinite(plate.detection_confidence)
            and math.isfinite(plate.ocr_confidence)
            and self.detection_confidence <= plate.detection_confidence <= 1
            and self.ocr_confidence <= plate.ocr_confidence <= 1
        )

    @transactional
    def observe(
        self,
        result: ANPRResult,
        *,
        observed_at: datetime | None = None,
        spot_ids: set[str] | None = None,
        source_id: str | None = None,
    ) -> dict[str, object]:
        """Apply one scoped observation atomically; uncertain reads never start billing."""
        observed_at = _utc(observed_at or _now())
        alerts: list[dict[str, object]] = []
        spot_results: list[dict[str, object]] = []
        spots = self.list_spots()
        if spot_ids is not None and spot_ids - {s["spot_id"] for s in spots}:
            raise ValueError("Observation references an unknown parking spot")
        for spot in spots:
            if spot_ids is not None and spot["spot_id"] not in spot_ids:
                continue
            with self._connect() as connection:
                previous = connection.execute(
                    "SELECT * FROM spot_observations WHERE spot_id=?", (spot["spot_id"],)
                ).fetchone()
            if previous and datetime.fromisoformat(previous["observed_at"]) > observed_at:
                raise ValueError("Observation is older than the last observation")
            candidates = [p for p in result.plates if _plate_in_spot([p], spot) is not None]
            usable = [p for p in candidates if self.readable_plate(p)]
            match = max(usable, key=lambda p: (p.ocr_confidence, p.detection_confidence), default=None)
            vehicle_present = any(
                vehicle_overlaps_region(v.bbox, [spot[k] for k in ("x1", "y1", "x2", "y2")])
                for v in result.vehicles or []
            )
            status = "vehicle_present" if vehicle_present else (
                "unknown" if candidates or result.vehicles is None else "empty"
            )
            plate = normalize_plate_text(match.text) if match else None
            alert_type, message = None, None
            if match is not None:
                assigned_plate = spot["assigned_plate"]
                contracts = [c for c in self.list_contracts() if c["active"] and c["spot_id"] == spot["spot_id"]]
                observation_date = observed_at.astimezone(LOCAL_TZ).date().isoformat()
                authorized = not contracts or any(
                    c["start_date"] <= observation_date and (not c["end_date"] or c["end_date"] >= observation_date)
                    for c in contracts
                )
                if assigned_plate and plate == assigned_plate and authorized:
                    with self._connect() as connection:
                        elsewhere = connection.execute(
                            "SELECT spot_id FROM parking_sessions WHERE plate=? AND ended_at IS NULL AND spot_id!=?",
                            (plate, spot["spot_id"]),
                        ).fetchone()
                    if elsewhere:
                        status, alert_type = "wrong_parking", "active_elsewhere"
                        message = f"Vehicle {plate} still has an open session in {elsewhere['spot_id']}."
                    else:
                        status = "occupied"
                        if self.active_session(str(spot["spot_id"])) is None:
                            self._start_session(spot, str(plate), observed_at)
                elif assigned_plate and plate == assigned_plate:
                    status = "unauthorized"
                    scheduled = all(c["start_date"] > observation_date for c in contracts)
                    alert_type = "contract_not_started" if scheduled else "contract_expired"
                    message = f"Contract for {plate} is {'not yet valid' if scheduled else 'expired'}."
                elif assigned_plate:
                    status, alert_type = "wrong_parking", "wrong_vehicle"
                    message = f"Vehicle {plate} is in spot {spot['name']}; expected {assigned_plate}."
                else:
                    status, alert_type = "unauthorized", "unauthorized_vehicle"
                    message = f"Vehicle {plate} is in unassigned spot {spot['name']}."
            changed = previous is None or previous["status"] != status or previous["plate"] != plate
            if alert_type and changed:
                alerts.append(
                    self._alert(
                        spot_id=str(spot["spot_id"]),
                        type=alert_type,
                        plate=plate,
                        expected_plate=spot["assigned_plate"],
                        message=message,
                        created_at=observed_at.isoformat(),
                    )
                )
            self._save_observation(str(spot["spot_id"]), status, plate, observed_at, source_id=source_id, match=match)
            if status == "empty" and (previous is None or previous["status"] != "empty"):
                session = self.active_session(str(spot["spot_id"]))
                if session:
                    with self._connect() as connection:
                        connection.execute(
                            """INSERT OR IGNORE INTO departure_reviews(session_id,spot_id,source_id,detected_at)
                            VALUES (?,?,?,?)""",
                            (session["id"], spot["spot_id"], source_id, observed_at.isoformat()),
                        )
            spot_results.append({**spot, "status": status, "detected_plate": plate})
        for alert in alerts:
            self._insert_alert(alert)
        return {"observed_at": observed_at.isoformat(), "spots": spot_results, "alerts": alerts}

    def _save_observation(
        self,
        spot_id: str,
        status: str,
        plate: str | None,
        observed_at: datetime,
        *,
        source_id: str | None = None,
        match: PlateRecognition | None = None,
    ) -> None:
        """Save current state and its history together inside the caller's transaction."""
        with self._connect() as connection:
            if status != "empty":
                connection.execute(
                    """UPDATE departure_reviews SET status='cancelled',reviewed_at=?,
                    note='Coverage or presence changed before confirmation' WHERE spot_id=? AND status='pending'""",
                    (observed_at.isoformat(), spot_id),
                )
            previous = connection.execute("SELECT * FROM spot_observations WHERE spot_id=?", (spot_id,)).fetchone()
            connection.execute(
                "INSERT OR REPLACE INTO spot_observations VALUES (?, ?, ?, ?)",
                (spot_id, status, plate, observed_at.isoformat()),
            )
            if previous is None or previous["status"] != status or previous["plate"] != plate:
                connection.execute(
                    """INSERT INTO observation_history
                    (spot_id, plate, status, observed_at, source_id, detection_confidence, ocr_confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        spot_id,
                        plate,
                        status,
                        observed_at.isoformat(),
                        source_id,
                        match.detection_confidence if match else None,
                        match.ocr_confidence if match else None,
                    ),
                )

    @transactional
    def mark_unknown(self, spot_ids: set[str], *, source_id: str | None = None) -> None:
        """Record lost coverage without closing sessions, creating emptiness or rewinding time."""
        with self._connect() as connection:
            for spot_id in spot_ids:
                previous = connection.execute(
                    "SELECT observed_at FROM spot_observations WHERE spot_id=?",
                    (spot_id,),
                ).fetchone()
                timestamp = max(_now(), datetime.fromisoformat(previous["observed_at"])) if previous else _now()
                self._save_observation(spot_id, "unknown", None, timestamp, source_id=source_id)

    def observation_history(self, *, plate: str | None = None, limit: int = 100) -> list[dict[str, object]]:
        """Return recent state transitions, optionally following a plate between cameras."""
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        query, args = "SELECT * FROM observation_history", []
        if plate:
            query += " WHERE plate=?"
            args.append(normalize_plate_text(plate))
        query += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, args)]

    @transactional
    def checkout(self, spot_id: str, *, ended_at: datetime | None = None) -> dict[str, object]:
        ended_at = _utc(ended_at or _now())
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM parking_sessions WHERE spot_id = ? AND ended_at IS NULL", (spot_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no active session for parking spot: {spot_id}")
            latest = connection.execute(
                "SELECT observed_at FROM spot_observations WHERE spot_id=?", (spot_id,)
            ).fetchone()
            if latest and ended_at < datetime.fromisoformat(latest["observed_at"]):
                raise ValueError("Checkout cannot precede the last observation")
            updated = self._finish_session(row, ended_at)
            connection.execute(
                """UPDATE departure_reviews SET status='cancelled',reviewed_at=?,note='Session checked out manually'
                WHERE session_id=? AND status='pending'""", (ended_at.isoformat(), row["id"]),
            )
            self._save_observation(spot_id, "empty", None, ended_at, source_id="manual")
        return updated

    def _finish_session(self, row, ended_at: datetime) -> dict:
        started_at = datetime.fromisoformat(str(row["started_at"]))
        if ended_at < started_at:
            raise ValueError("ended_at must not precede started_at")
        duration = math.ceil((ended_at - started_at).total_seconds())
        amount = math.ceil(max(duration, 1) / 3600) * int(row["hourly_rate"])
        with self._connect() as connection:
            connection.execute(
                "UPDATE parking_sessions SET ended_at=?,duration_seconds=?,amount=? WHERE id=?",
                (ended_at.isoformat(), duration, amount, row["id"]),
            )
            updated = connection.execute("SELECT * FROM parking_sessions WHERE id=?", (row["id"],)).fetchone()
        return _session_dict(updated)

    def departure_reviews(self, *, pending_only: bool = True) -> list[dict]:
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(
                """SELECT d.*,s.plate,s.started_at FROM departure_reviews d
                JOIN parking_sessions s ON s.id=d.session_id"""
                + (" WHERE d.status='pending'" if pending_only else "") + " ORDER BY d.id DESC LIMIT 500"
            )]

    @transactional
    def resolve_departure(self, review_id: int, *, action: str, reviewed_by: str, note: str = "",
                          ended_at: datetime | None = None) -> dict:
        if action not in {"confirm", "dismiss"} or not 1 <= len(reviewed_by.strip()) <= 80 or len(note) > 500:
            raise ValueError("Choose an action and enter a reviewer name")
        with self._connect() as connection:
            review = connection.execute("SELECT * FROM departure_reviews WHERE id=?", (review_id,)).fetchone()
            if review is None or review["status"] != "pending":
                raise ValueError("Departure review is missing or no longer pending")
            session = connection.execute(
                "SELECT * FROM parking_sessions WHERE id=?", (review["session_id"],)
            ).fetchone()
            state = connection.execute(
                "SELECT * FROM spot_observations WHERE spot_id=?", (review["spot_id"],)
            ).fetchone()
            if session["ended_at"] or not state or state["status"] != "empty":
                raise ValueError("The session or spot changed; refresh before confirming a departure")
            now = _now()
            selected_time = _utc(ended_at or datetime.fromisoformat(review["detected_at"]))
            if action == "confirm":
                if selected_time < datetime.fromisoformat(review["detected_at"]) or selected_time > now:
                    raise ValueError("Confirmed exit must be between the observed absence and now")
                if selected_time != datetime.fromisoformat(review["detected_at"]) and not note.strip():
                    raise ValueError("Enter a reason when adjusting the exit time")
                self._finish_session(session, selected_time)
            connection.execute(
                """UPDATE departure_reviews SET status=?,reviewed_by=?,reviewed_at=?,note=?,confirmed_ended_at=?
                WHERE id=?""",
                ("confirmed" if action == "confirm" else "dismissed", reviewed_by.strip(), now.isoformat(), note,
                 selected_time.isoformat() if action == "confirm" else None, review_id),
            )
            return dict(connection.execute("SELECT * FROM departure_reviews WHERE id=?", (review_id,)).fetchone())

    def list_sessions(self, *, active_only: bool = False) -> list[dict[str, object]]:
        query = "SELECT * FROM parking_sessions"
        if active_only:
            query += " WHERE ended_at IS NULL"
        query += " ORDER BY id DESC"
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        return [_session_dict(row) for row in rows]

    @transactional
    def record_payment(
        self, session_id: int, *, payment_method: str = "cash", amount: int | None = None
    ) -> dict[str, object]:
        if payment_method not in {"cash", "bank_transfer", "card"}:
            raise ValueError("Unsupported payment_method")
        with self._connect() as connection:
            session = connection.execute("SELECT * FROM parking_sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                raise ValueError(f"parking session not found: {session_id}")
            if session["ended_at"] is None:
                raise ValueError("parking session must be checked out before payment")
            charge = int(session["amount"] if amount is None else amount)
            if charge != int(session["amount"]):
                raise ValueError("Payment must equal the invoice total")
            if connection.execute("SELECT id FROM parking_payments WHERE session_id=?", (session_id,)).fetchone():
                raise ValueError("Invoice is already paid")
            cursor = connection.execute(
                """INSERT INTO parking_payments (session_id, spot_id, amount, payment_method, paid_at)
                VALUES (?, ?, ?, ?, ?)""",
                (session_id, session["spot_id"], charge, payment_method.strip(), _now().isoformat()),
            )
            row = connection.execute("SELECT * FROM parking_payments WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def invoice(self, session_id):
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM parking_sessions WHERE id=?", (session_id,)).fetchone()
            if row is None or not row["ended_at"]:
                raise ValueError("Completed session not found")
            payment = connection.execute("SELECT * FROM parking_payments WHERE session_id=?", (session_id,)).fetchone()
        return {
            **dict(row),
            "invoice_number": f"PK-{session_id:06d}",
            "payment_status": "paid" if payment else "unpaid",
            "payment": dict(payment) if payment else None,
        }

    @transactional
    def bill_contract(self, contract_id, *, period):
        contract = next((c for c in self.list_contracts() if c["id"] == contract_id), None)
        if contract is None or not contract["active"] or contract["contract_type"] != "rental":
            raise ValueError("Active rental contract not found")
        period_date = date.fromisoformat(period + "-01")
        if period < contract["start_date"][:7] or (contract["end_date"] and period > contract["end_date"][:7]):
            raise ValueError("Period is outside the contract")
        with self._connect() as connection:
            if connection.execute(
                "SELECT id FROM contract_invoices WHERE contract_id=? AND period=?", (contract_id, period)
            ).fetchone():
                raise ValueError("Invoice already exists for this month")
            cursor = connection.execute(
                "INSERT INTO contract_invoices(contract_id, period, amount) VALUES(?, ?, ?)",
                (contract_id, period_date.strftime("%Y-%m"), contract["monthly_rate"]),
            )
            row = connection.execute("SELECT * FROM contract_invoices WHERE id=?", (cursor.lastrowid,)).fetchone()
        return dict(row)

    def list_contract_invoices(self):
        with self._connect() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT i.*, c.customer_name, c.spot_id FROM contract_invoices i "
                    "JOIN parking_contracts c ON c.id=i.contract_id ORDER BY i.id DESC"
                ).fetchall()
            ]

    @transactional
    def pay_contract_invoice(self, invoice_id, *, payment_method="cash"):
        if payment_method not in {"cash", "bank_transfer", "card"}:
            raise ValueError("Unsupported payment_method")
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM contract_invoices WHERE id=?", (invoice_id,)).fetchone()
            if row is None or row["paid_at"]:
                raise ValueError("Unpaid invoice not found")
            connection.execute(
                "UPDATE contract_invoices SET paid_at=?, payment_method=? WHERE id=?",
                (_now().isoformat(), payment_method, invoice_id),
            )
        return {"id": invoice_id, "status": "paid"}

    def revenue_report(self, *, start_date=None, end_date=None):
        if start_date:
            start_date = date.fromisoformat(start_date).isoformat()
        if end_date:
            end_date = date.fromisoformat(end_date).isoformat()
        if start_date and end_date and start_date > end_date:
            raise ValueError("Invalid date range")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT amount, paid_at FROM parking_payments WHERE status='paid' UNION ALL "
                "SELECT amount, paid_at FROM contract_invoices WHERE paid_at IS NOT NULL"
            ).fetchall()
        daily, monthly, total, count = {}, {}, 0, 0
        for row in rows:
            day = datetime.fromisoformat(row["paid_at"]).astimezone(LOCAL_TZ).date().isoformat()
            if (start_date and day < start_date) or (end_date and day > end_date):
                continue
            total += row["amount"]
            count += 1
            daily[day] = daily.get(day, 0) + row["amount"]
            monthly[day[:7]] = monthly.get(day[:7], 0) + row["amount"]
        return {
            "payments": count,
            "paid_amount": total,
            "start_date": start_date,
            "end_date": end_date,
            "daily": [{"date": k, "amount": v} for k, v in sorted(daily.items())],
            "monthly": [{"month": k, "amount": v} for k, v in sorted(monthly.items())],
        }

    def dashboard_summary(self) -> dict[str, object]:
        with self._connect() as connection:
            spots = connection.execute(
                """SELECT COUNT(*) AS total,
                    SUM(CASE WHEN ownership_status = 'available' THEN 1 ELSE 0 END) AS available,
                    SUM(CASE WHEN assigned_plate IS NOT NULL THEN 1 ELSE 0 END) AS assigned
                   FROM parking_spots"""
            ).fetchone()
            active_sessions = connection.execute(
                "SELECT COUNT(*) AS total FROM parking_sessions WHERE ended_at IS NULL"
            ).fetchone()["total"]
            alerts = connection.execute("SELECT COUNT(*) AS total FROM parking_alerts WHERE resolved = 0").fetchone()[
                "total"
            ]
        return {
            "total_spots": int(spots["total"] or 0),
            "available_spots": int(spots["available"] or 0),
            "assigned_spots": int(spots["assigned"] or 0),
            "active_sessions": int(active_sessions),
            "unresolved_alerts": int(alerts),
        }

    @transactional
    def seed_demo_data(self) -> list[dict[str, object]]:
        """Create a repeatable six-space map for local UI demonstrations."""

        if self.list_spots():
            return self.list_spots()
        spots = [
            ("A-01", "A01", (20, 20, 180, 140), "rental", "30A12345", "Toyota", 10000),
            ("A-02", "A02", (210, 20, 370, 140), "purchase", "51B67890", "Honda", 12000),
            ("A-03", "A03", (400, 20, 560, 140), None, None, None, 10000),
            ("B-01", "B01", (20, 180, 180, 300), "rental", "29A11111", "VinFast", 10000),
            ("B-02", "B02", (210, 180, 370, 300), None, None, None, 10000),
            ("B-03", "B03", (400, 180, 560, 300), None, None, None, 10000),
        ]
        year = _now().astimezone(LOCAL_TZ).year
        for spot_id, name, bbox, contract_type, plate, make, hourly_rate in spots:
            self.create_spot(spot_id, name, bbox, hourly_rate=hourly_rate)
            if contract_type:
                self.create_contract(
                    spot_id,
                    contract_type=contract_type,
                    customer_name=f"Demo customer {name}",
                    plate=str(plate),
                    vehicle_make=str(make),
                    start_date=f"{year}-01-01",
                    end_date=f"{year + 1}-12-31" if contract_type == "rental" else None,
                    monthly_rate=1500000,
                )
        return self.list_spots()

    def simulate_observation(
        self, spot_id: str, *, plate: str | None = None, observed_at: datetime | None = None
    ) -> dict[str, object]:
        spot = self.get_spot(spot_id)
        observed_plate = normalize_plate_text(plate or str(spot["assigned_plate"] or "51X99999"))
        x1, y1, x2, y2 = (int(spot[key]) for key in ("x1", "y1", "x2", "y2"))
        recognition = PlateRecognition(
            bbox=[(x1 + x2) // 2 - 20, (y1 + y2) // 2 - 10, (x1 + x2) // 2 + 20, (y1 + y2) // 2 + 10],
            detection_confidence=1.0,
            text=observed_plate,
            ocr_confidence=1.0,
            detector_backend="simulation",
            ocr_backend="simulation",
        )
        result = ANPRResult(image_width=2000, image_height=1200, processing_ms=0, plates=[recognition])
        return self.observe(result, observed_at=observed_at, spot_ids={spot_id})

    def _start_session(self, spot: dict[str, object], plate: str, started_at: datetime) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO parking_sessions (spot_id, plate, vehicle_make, started_at, hourly_rate)
                VALUES (?, ?, ?, ?, ?)""",
                (spot["spot_id"], plate, spot["vehicle_make"], started_at.isoformat(), spot["hourly_rate"]),
            )

    def _alert(self, **values: object) -> dict[str, object]:
        return values

    def _insert_alert(self, alert: dict[str, object]) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO parking_alerts
                (spot_id, type, plate, expected_plate, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    alert["spot_id"],
                    alert["type"],
                    alert["plate"],
                    alert["expected_plate"],
                    alert["message"],
                    alert["created_at"],
                ),
            )


def _plate_in_spot(plates: Iterable[PlateRecognition], spot: dict[str, object]) -> PlateRecognition | None:
    x1, y1, x2, y2 = (int(spot[key]) for key in ("x1", "y1", "x2", "y2"))
    for plate in plates:
        px1, py1, px2, py2 = plate.bbox
        center_x = (px1 + px2) / 2
        center_y = (py1 + py2) / 2
        if x1 <= center_x < x2 and y1 <= center_y < y2:
            return plate
    return None


def _spot_dict(row: sqlite3.Row) -> dict[str, object]:
    return dict(row)


def _session_dict(row: sqlite3.Row) -> dict[str, object]:
    values = dict(row)
    values["duration_seconds"] = values["duration_seconds"] or 0
    values["amount"] = values["amount"] or 0
    return values


def _now() -> datetime:
    return datetime.now(UTC)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
