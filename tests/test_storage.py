"""Tests for the PostgreSQL event storage.

Database tests need a server: set ALPR_TEST_DATABASE_URL (or ALPR_DATABASE_URL).
They run inside a throw-away schema that is dropped afterwards, so real data is
never touched.
"""

import csv
import os
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg import sql

from src.database.storage import EventRecord, EventStorage, StorageError, mask_database_url

TEST_URL = os.environ.get("ALPR_TEST_DATABASE_URL") or os.environ.get("ALPR_DATABASE_URL")


class StorageConfigTest(unittest.TestCase):
    def test_password_is_masked(self):
        self.assertEqual(mask_database_url("postgresql://alpr:s3cret@localhost:5432/db"),
                         "postgresql://alpr:***@localhost:5432/db")
        self.assertEqual(mask_database_url("postgresql://localhost/db"), "postgresql://localhost/db")

    def test_missing_environment_variable(self):
        with self.assertRaisesRegex(StorageError, "ALPR_TEST_UNSET_DB_URL"):
            EventStorage.from_config({"database": {"url_env": "ALPR_TEST_UNSET_DB_URL"}})

    def test_unreachable_server_has_clear_error_without_password(self):
        with self.assertRaises(StorageError) as context:
            EventStorage("postgresql://alpr:topsecret@127.0.0.1:1/nothing", connect_timeout=2)
        self.assertNotIn("topsecret", str(context.exception))


@unittest.skipUnless(TEST_URL, "set ALPR_TEST_DATABASE_URL or ALPR_DATABASE_URL to run PostgreSQL tests")
class EventStorageTest(unittest.TestCase):
    def setUp(self):
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.storage = EventStorage(TEST_URL, schema=self.schema)
        self.config = {"counting": {"line_start": [0.1, 0.6]}, "note": "Biển số"}
        self.session = self.storage.start_session("data/raw/test.mp4", self.config, device="cpu")

    def tearDown(self):
        self.storage.close()
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))

    def add_event(self, track_id, vehicle_class="car", direction="inbound"):
        return self.storage.insert_event(EventRecord(
            session_id=self.session, occurred_at=datetime(2026, 12, 12, 8, 30, tzinfo=timezone.utc),
            source_id="data/raw/test.mp4", frame_index=10 * track_id, position_seconds=track_id / 2,
            track_id=track_id, vehicle_class=vehicle_class, direction=direction, vehicle_confidence=0.87,
            frame_image_path=f"frames/{track_id}.jpg",
        ))

    def test_schema_is_idempotent(self):
        self.storage.apply_schema()
        self.storage.apply_schema()
        self.assertEqual(len(self.storage.sessions()), 1)

    def test_session_lifecycle_and_config(self):
        self.storage.set_session_frame_size(self.session, 1280, 720)
        self.storage.end_session(self.session, frames_processed=300, processing_fps=4.5)
        session = self.storage.sessions()[0]
        self.assertEqual((session["status"], session["frame_width"], session["frames_processed"]), ("completed", 1280, 300))
        self.assertIsNotNone(session["ended_at"])
        self.assertEqual(self.storage.session_config(self.session), self.config)
        with self.assertRaises(ValueError):
            self.storage.end_session(self.session, 0, 0.0, status="exploded")

    def test_event_then_plate_update(self):
        event_id = self.add_event(1)
        event = self.storage.events(self.session)[0]
        self.assertEqual((event["id"], event["plate_status"], event["plate_text"]), (event_id, "pending", None))
        self.storage.update_event_plate(event_id, "51F-617.12", "51F61712", "confirmed", 0.93, 5, "plates/1.jpg")
        event = self.storage.events(self.session)[0]
        self.assertEqual(event["plate_text"], "51F-617.12")
        self.assertEqual(event["plate_crop_path"], "plates/1.jpg")
        self.storage.update_event_plate(event_id, "51F-617.12", "51F61712", "confirmed", 0.95, 6)
        self.assertEqual(self.storage.events(self.session)[0]["plate_crop_path"], "plates/1.jpg")  # kept
        with self.assertRaises(ValueError):
            self.storage.update_event_plate(event_id, None, None, "maybe", None, 0)

    def test_statistics_and_csv_export(self):
        self.storage.update_event_plate(self.add_event(1, "car"), "51F-617.12", "51F61712", "confirmed", 0.9, 4)
        self.storage.update_event_plate(self.add_event(2, "car"), None, "5IF6", "uncertain", 0.4, 2)
        self.storage.update_event_plate(self.add_event(3, "motorcycle", "outbound"), None, None, "unread", None, 0)
        stats = {(r["direction"], r["vehicle_class"]): r for r in self.storage.statistics(self.session)}
        self.assertEqual(stats[("inbound", "car")]["vehicles"], 2)
        self.assertEqual(stats[("inbound", "car")]["plates_confirmed"], 1)
        self.assertEqual(stats[("inbound", "car")]["plates_uncertain"], 1)
        self.assertEqual(stats[("outbound", "motorcycle")]["plates_unread"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            events_csv, stats_csv = self.storage.export_csv(Path(tmp), self.session)
            with events_csv.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            with stats_csv.open(encoding="utf-8-sig") as handle:
                stat_rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["plate_text"], "51F-617.12")
        # Exported in the server's time zone with an explicit offset; same instant as stored.
        self.assertEqual(datetime.fromisoformat(rows[0]["occurred_at"]),
                         datetime(2026, 12, 12, 8, 30, tzinfo=timezone.utc))
        self.assertEqual(sum(int(r["vehicles"]) for r in stat_rows), 3)  # totals match stored events

    def test_events_survive_reconnect(self):
        self.add_event(1)
        self.storage.close()
        self.storage = EventStorage(TEST_URL, schema=self.schema)
        self.assertEqual(len(self.storage.events(self.session)), 1)

    def test_deleting_session_removes_its_events(self):
        self.add_event(1)
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DELETE FROM {}.sessions WHERE id = %s").format(sql.Identifier(self.schema)),
                          (self.session,))
        self.assertEqual(self.storage.events(), [])


if __name__ == "__main__":
    unittest.main()
