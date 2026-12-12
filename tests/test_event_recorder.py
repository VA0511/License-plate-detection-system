"""Tests for EventRecorder (step 8).

The resilience tests use a fake storage and need no database. The PostgreSQL tests
run in a throw-away schema (set ALPR_TEST_DATABASE_URL or ALPR_DATABASE_URL).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psycopg
import yaml
from psycopg import sql

from src.counter.line_counter import CrossingEvent
from src.database.event_recorder import EventRecorder
from src.database.storage import EventStorage
from src.detectors.plate_detector import PlateDetection
from src.ocr.postprocessor import VoteResult

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
TEST_URL = os.environ.get("ALPR_TEST_DATABASE_URL") or os.environ.get("ALPR_DATABASE_URL")


@dataclass
class Frame:
    image: np.ndarray
    index: int = 30
    position_seconds: float = 2.0
    captured_at: datetime = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
    source_id: str = "data/raw/test.mp4"


@dataclass
class Vehicle:
    track_id: int
    bbox: tuple


def crossing(track_id, direction="inbound", class_name="car"):
    return CrossingEvent(track_id, class_name, direction, 30, 2.0, (100.0, 200.0), 0.88)


def plate(track_id):
    crop = np.full((30, 100, 3), 200, np.uint8)
    return PlateDetection((10, 10, 110, 40), 0.8, crop, track_id, 25)


def vote(text="51F-617.12", status="confirmed"):
    return VoteResult(status, text, text.replace("-", "").replace(".", "") if text else None, 0.93, 5, 6, "51F-617.12")


class FakeStorage:
    """Records calls; can be told to fail inserts to simulate a lost database."""

    display_url = "postgresql://fake:***@localhost/fake"

    def __init__(self, fail_inserts=0):
        self.fail_inserts = fail_inserts
        self.events, self.plates, self.ended, self.reconnects = [], {}, None, 0

    def start_session(self, source_id, config, device=None):
        return 7

    def set_session_frame_size(self, session_id, width, height):
        pass

    def insert_event(self, record):
        if self.fail_inserts:
            self.fail_inserts -= 1
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        self.events.append(record)
        return len(self.events)

    def update_event_plate(self, event_id, plate_text, plate_raw, plate_status, plate_confidence,
                           plate_observations, plate_crop_path=None):
        self.plates[event_id] = (plate_text, plate_status, plate_crop_path)

    def end_session(self, session_id, frames_processed, processing_fps, status="completed", error=None):
        self.ended = (frames_processed, status, error)

    def export_csv(self, output_dir, session_id=None):
        return ()

    def reconnect(self):
        self.reconnects += 1

    def close(self):
        self.closed = True


class EventRecorderFakeStorageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.frame = Frame(np.zeros((360, 640, 3), np.uint8))

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, storage, **kwargs):
        recorder = EventRecorder(storage, Path(self.tmp.name) / "outputs", self.tmp.name, **kwargs)
        recorder.start("data/raw/test.mp4", {"k": 1})
        return recorder

    def test_records_event_with_frame_image_then_plate(self):
        storage = FakeStorage()
        recorder = self.make(storage)
        ids = recorder.record_crossings([crossing(4)], self.frame, [Vehicle(4, (50, 60, 200, 220))])
        self.assertEqual(ids, [1])
        record = storage.events[0]
        self.assertEqual((record.track_id, record.direction, record.session_id), (4, "inbound", 7))
        self.assertTrue((Path(self.tmp.name) / record.frame_image_path).is_file())
        self.assertFalse(Path(record.frame_image_path).is_absolute())  # stored relative to the project

    def test_evidence_frame_shows_counting_line(self):
        storage = FakeStorage()
        recorder = self.make(storage)
        recorder.set_counting_line((0, 300), (639, 300))
        recorder.record_crossings([crossing(4)], self.frame, [Vehicle(4, (50, 60, 200, 220))])
        saved = cv2.imread(str(Path(self.tmp.name) / storage.events[0].frame_image_path))
        self.assertGreater(int(saved[300, 600, 1]), 150)  # yellow line pixel (BGR green channel high)
        self.assertGreater(int(saved[200, 100, 2]), 150)  # red dot at the crossing point (100, 200)

        recorder.finalize_tracks([4], {4: plate(4)}, {4: vote()})
        text, status, crop_path = storage.plates[1]
        self.assertEqual((text, status), ("51F-617.12", "confirmed"))
        self.assertTrue(crop_path.endswith("track_00004_51F61712.jpg"))
        self.assertEqual(recorder.open_track_ids, [])

    def test_uncounted_tracks_are_ignored(self):
        storage = FakeStorage()
        recorder = self.make(storage)
        recorder.finalize_tracks([99], {99: plate(99)}, {99: vote()})
        self.assertEqual(storage.plates, {})

    def test_finish_marks_counted_tracks_without_plate_unread(self):
        storage = FakeStorage()
        recorder = self.make(storage)
        recorder.record_crossings([crossing(1), crossing(2, "outbound")], self.frame)
        recorder.finalize_tracks([1], {1: plate(1)}, {1: vote()})
        recorder.finish(100, 4.2, "stopped")
        self.assertEqual(storage.plates[2], (None, "unread", None))
        self.assertEqual(storage.ended, (100, "stopped", None))

    def test_plate_found_but_ocr_off_is_unread_with_crop(self):
        storage = FakeStorage()
        recorder = self.make(storage)
        recorder.record_crossings([crossing(1)], self.frame)
        recorder.finalize_tracks([1], {1: plate(1)}, {})
        text, status, crop_path = storage.plates[1]
        self.assertEqual((text, status), (None, "unread"))
        self.assertTrue(crop_path.endswith("track_00001_unread.jpg"))

    def test_settings_disable_images(self):
        storage = FakeStorage()
        recorder = self.make(storage, save_full_frame=False, save_plate_crop=False)
        recorder.record_crossings([crossing(1)], self.frame)
        recorder.finalize_tracks([1], {1: plate(1)}, {1: vote()})
        self.assertIsNone(storage.events[0].frame_image_path)
        self.assertIsNone(storage.plates[1][2])

    def test_transient_failure_is_retried_after_reconnect(self):
        storage = FakeStorage(fail_inserts=1)
        recorder = self.make(storage)
        self.assertEqual(recorder.record_crossings([crossing(1)], self.frame), [1])
        self.assertEqual((storage.reconnects, recorder.stats.failed_writes), (1, 0))

    def test_lasting_failure_goes_to_fallback_file_and_processing_continues(self):
        storage = FakeStorage(fail_inserts=2)
        recorder = self.make(storage)
        self.assertEqual(recorder.record_crossings([crossing(1)], self.frame), [None])
        recorder.finalize_tracks([1], {1: plate(1)}, {1: vote()})
        self.assertEqual(recorder.record_crossings([crossing(2)], self.frame), [1])  # database is back
        lines = (recorder.session_dir / "unsaved_events.jsonl").read_text(encoding="utf-8").splitlines()
        saved = [json.loads(line) for line in lines]
        self.assertEqual([r["type"] for r in saved], ["event", "plate"])
        self.assertEqual((saved[0]["track_id"], saved[1]["plate_text"]), (1, "51F-617.12"))
        self.assertEqual(recorder.stats.failed_writes, 2)


@unittest.skipUnless(TEST_URL, "set ALPR_TEST_DATABASE_URL or ALPR_DATABASE_URL to run PostgreSQL tests")
class EventRecorderPostgresTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.storage = EventStorage(TEST_URL, schema=self.schema)

    def tearDown(self):
        self.storage.close()
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.tmp.cleanup()

    def test_full_session_round_trip(self):
        recorder = EventRecorder(self.storage, Path(self.tmp.name) / "outputs", self.tmp.name)
        session = recorder.start("data/raw/test.mp4", CONFIG, device="cpu")
        recorder.set_frame_size(640, 360)
        frame = Frame(np.zeros((360, 640, 3), np.uint8))
        recorder.record_crossings([crossing(1), crossing(2, "outbound", "motorcycle")], frame)
        self.assertEqual([e["plate_status"] for e in self.storage.events(session)], ["pending", "pending"])
        recorder.finalize_tracks([1], {1: plate(1)}, {1: vote()})
        stats = recorder.finish(120, 3.5)

        events = self.storage.events(session)
        self.assertEqual([(e["track_id"], e["plate_status"], e["plate_text"]) for e in events],
                         [(1, "confirmed", "51F-617.12"), (2, "unread", None)])
        session_row = self.storage.sessions()[0]
        self.assertEqual((session_row["status"], session_row["frames_processed"], session_row["frame_width"]),
                         ("completed", 120, 640))
        self.assertEqual(self.storage.session_config(session)["counting"], CONFIG["counting"])
        self.assertEqual(len(stats.csv_files), 2)
        self.assertTrue(all(Path(p).is_file() for p in stats.csv_files))
        self.assertEqual(stats.failed_writes, 0)


VIDEO_READY = (ROOT_DIR / CONFIG["paths"]["vehicle_model"]).is_file() and (ROOT_DIR / CONFIG["paths"]["plate_model"]).is_file()


@unittest.skipUnless(TEST_URL and VIDEO_READY, "needs PostgreSQL and the vehicle/plate models")
class DemoScriptDatabaseTest(unittest.TestCase):
    """Runs the demo on a moving-bus video and checks what landed in the database."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))

    def tearDown(self):
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.tmp.cleanup()

    def test_demo_records_session_and_event(self):
        from tests.test_integration_counter import make_moving_bus_video

        tmp = Path(self.tmp.name)
        video = tmp / "bus.mp4"
        make_moving_bus_video(video)
        config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
        config["database"]["schema"] = self.schema
        config["database"]["url_env"] = "ALPR_TEST_RUN_URL"
        config["paths"]["output_dir"] = str(tmp / "outputs")
        config_path = tmp / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "run_pipeline.py"), "--config", str(config_path),
             "--source", str(video), "--output", str(tmp / "demo.mp4"), "--crops-dir", str(tmp / "crops"),
             "--no-ocr"],
            capture_output=True, text=True, timeout=600, env={**os.environ, "ALPR_TEST_RUN_URL": TEST_URL},
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("0 failed writes", result.stdout)

        with EventStorage(TEST_URL, schema=self.schema) as storage:
            sessions = storage.sessions()
            events = storage.events(sessions[0]["id"])
        self.assertEqual((len(sessions), sessions[0]["status"], sessions[0]["frames_processed"]), (1, "completed", 45))
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["vehicle_class"], events[0]["direction"]), ("bus", "inbound"))
        self.assertEqual(events[0]["plate_status"], "unread")  # OCR off; finalized, not left pending
        self.assertTrue((tmp / "outputs" / "sessions").is_dir())
        self.assertTrue(list((tmp / "outputs").rglob("events_session_*.csv")))


if __name__ == "__main__":
    unittest.main()
