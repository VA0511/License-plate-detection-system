"""PostgreSQL event persistence and CSV export (FR-10, FR-11, FR-12).

Every counted crossing is written (and committed) as soon as it happens, so a
crash or a lost stream never loses events already counted. Plate fields are
filled in later with ``update_event_plate`` once the multi-frame vote for that
track is final.

Each processing run is a *session* that records its source, start/end time, the
configuration used (models, thresholds, line) and throughput, so experiments can
be compared later (FR-12).

The connection URL is read from an environment variable (``database.url_env`` in
the config, default ``ALPR_DATABASE_URL``) so passwords never live in Git:

    postgresql://alpr:<password>@localhost:5432/alpr_traffic
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DEFAULT_URL_ENV = "ALPR_DATABASE_URL"
PLATE_STATUSES = ("pending", "confirmed", "uncertain", "unread")
SESSION_STATUSES = ("running", "completed", "stopped", "failed")

EVENT_COLUMNS = [
    "id", "session_id", "occurred_at", "source_id", "frame_index", "position_seconds", "track_id",
    "vehicle_class", "direction", "vehicle_confidence", "plate_text", "plate_raw", "plate_status",
    "plate_confidence", "plate_observations", "frame_image_path", "plate_crop_path",
]
STAT_COLUMNS = ["direction", "vehicle_class", "vehicles", "plates_confirmed", "plates_uncertain", "plates_unread"]


class StorageError(RuntimeError):
    """Raised when the database is not configured or cannot be reached."""


def mask_database_url(url: str) -> str:
    """Hide the password in a connection URL so it can be logged."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    credentials, host = rest.rsplit("@", 1)
    user = credentials.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


@dataclass(frozen=True)
class EventRecord:
    """Fields known at the moment a vehicle crosses the line."""

    session_id: int
    occurred_at: datetime
    source_id: str
    frame_index: int
    position_seconds: float
    track_id: int
    vehicle_class: str
    direction: str
    vehicle_confidence: float
    frame_image_path: str | None = None


class EventStorage:
    """PostgreSQL store for sessions and crossing events; one instance per run."""

    def __init__(self, url: str, schema: str = "public", connect_timeout: int = 5) -> None:
        if not url:
            raise StorageError("PostgreSQL connection URL is empty.")
        self._url = url
        self.schema = schema
        self.connect_timeout = connect_timeout
        self._connection = self._connect()
        self.apply_schema()

    def _connect(self) -> psycopg.Connection:
        try:
            connection = psycopg.connect(self._url, autocommit=True, row_factory=dict_row,
                                         connect_timeout=self.connect_timeout)
        except psycopg.OperationalError as error:
            raise StorageError(f"Cannot connect to PostgreSQL at {mask_database_url(self._url)}: {error}") from error
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        return connection

    def reconnect(self) -> None:
        """Open a fresh connection (e.g. after the server restarted)."""
        try:
            self._connection.close()
        except psycopg.Error:
            pass
        self._connection = self._connect()

    @property
    def display_url(self) -> str:
        return mask_database_url(self._url)

    @classmethod
    def from_config(cls, config: dict) -> "EventStorage":
        database = config.get("database", {})
        env_name = database.get("url_env", DEFAULT_URL_ENV)
        url = os.environ.get(env_name)
        if not url:
            raise StorageError(
                f"Environment variable {env_name} is not set. Set it to the PostgreSQL URL, e.g. "
                "postgresql://alpr:<password>@localhost:5432/alpr_traffic (see README)."
            )
        return cls(url, schema=database.get("schema", "public"))

    def apply_schema(self) -> None:
        """Create the tables if they do not exist yet (idempotent)."""
        self._connection.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "EventStorage":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ sessions

    def start_session(self, source_id: str, config: dict, device: str | None = None) -> int:
        row = self._connection.execute(
            "INSERT INTO sessions (source_id, device, config) VALUES (%s, %s, %s) RETURNING id",
            (source_id, device, Jsonb(config)),
        ).fetchone()
        return int(row["id"])

    def set_session_frame_size(self, session_id: int, width: int, height: int) -> None:
        self._connection.execute("UPDATE sessions SET frame_width = %s, frame_height = %s WHERE id = %s",
                                 (width, height, session_id))

    def end_session(self, session_id: int, frames_processed: int, processing_fps: float,
                    status: str = "completed", error: str | None = None) -> None:
        if status not in SESSION_STATUSES:
            raise ValueError(f"Unknown session status '{status}'.")
        self._connection.execute(
            "UPDATE sessions SET ended_at = now(), frames_processed = %s, processing_fps = %s, status = %s, "
            "error = %s WHERE id = %s",
            (frames_processed, processing_fps, status, error, session_id),
        )

    def sessions(self) -> list[dict]:
        return self._connection.execute(
            "SELECT s.id, s.source_id, s.started_at, s.ended_at, s.frames_processed, s.processing_fps, "
            "s.frame_width, s.frame_height, s.device, s.status, s.error, "
            "(SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS event_count "
            "FROM sessions s ORDER BY s.id DESC"
        ).fetchall()

    def session_config(self, session_id: int) -> dict | None:
        row = self._connection.execute("SELECT config FROM sessions WHERE id = %s", (session_id,)).fetchone()
        return row["config"] if row else None

    # ------------------------------------------------------------------ events

    def insert_event(self, record: EventRecord) -> int:
        row = self._connection.execute(
            "INSERT INTO events (session_id, occurred_at, source_id, frame_index, position_seconds, track_id, "
            "vehicle_class, direction, vehicle_confidence, frame_image_path) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (record.session_id, record.occurred_at, record.source_id, record.frame_index, record.position_seconds,
             record.track_id, record.vehicle_class, record.direction, record.vehicle_confidence,
             record.frame_image_path),
        ).fetchone()
        return int(row["id"])

    def update_event_plate(self, event_id: int, plate_text: str | None, plate_raw: str | None, plate_status: str,
                           plate_confidence: float | None, plate_observations: int,
                           plate_crop_path: str | None = None) -> None:
        if plate_status not in PLATE_STATUSES:
            raise ValueError(f"Unknown plate status '{plate_status}'.")
        self._connection.execute(
            "UPDATE events SET plate_text = %s, plate_raw = %s, plate_status = %s, plate_confidence = %s, "
            "plate_observations = %s, plate_crop_path = COALESCE(%s, plate_crop_path) WHERE id = %s",
            (plate_text, plate_raw, plate_status, plate_confidence, plate_observations, plate_crop_path, event_id),
        )

    def events(self, session_id: int | None = None) -> list[dict]:
        columns = sql.SQL(", ").join(sql.Identifier(c) for c in EVENT_COLUMNS)
        if session_id is None:
            query = sql.SQL("SELECT {} FROM events ORDER BY id").format(columns)
            return self._connection.execute(query).fetchall()
        query = sql.SQL("SELECT {} FROM events WHERE session_id = %s ORDER BY id").format(columns)
        return self._connection.execute(query, (session_id,)).fetchall()

    def statistics(self, session_id: int | None = None) -> list[dict]:
        """Vehicles per direction and class, plus how many plates were read (FR-11)."""
        where = sql.SQL("WHERE session_id = %s") if session_id is not None else sql.SQL("")
        query = sql.SQL(
            "SELECT direction, vehicle_class, COUNT(*) AS vehicles, "
            "COUNT(*) FILTER (WHERE plate_status = 'confirmed') AS plates_confirmed, "
            "COUNT(*) FILTER (WHERE plate_status = 'uncertain') AS plates_uncertain, "
            "COUNT(*) FILTER (WHERE plate_status = 'unread') AS plates_unread "
            "FROM events {} GROUP BY direction, vehicle_class ORDER BY direction, vehicle_class"
        ).format(where)
        return self._connection.execute(query, (session_id,) if session_id is not None else None).fetchall()

    # ------------------------------------------------------------------ export

    def export_csv(self, output_dir: str | Path, session_id: int | None = None) -> tuple[Path, Path]:
        """Write events and statistics CSVs (UTF-8 with BOM so Excel shows them correctly)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"session_{session_id}" if session_id is not None else "all_sessions"
        events_path = output_dir / f"events_{suffix}.csv"
        stats_path = output_dir / f"statistics_{suffix}.csv"
        with events_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS)
            writer.writeheader()
            for row in self.events(session_id):
                writer.writerow({k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()})
        with stats_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=STAT_COLUMNS)
            writer.writeheader()
            writer.writerows(self.statistics(session_id))
        return events_path, stats_path


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
