"""End-to-end check of steps 1-4 with the real YOLO model on a synthetic video.

A bus image shipped with Ultralytics is moved down a plain background so that it
crosses the configured counting line once. Skipped when the vehicle model is not
prepared (python scripts/prepare_vehicle_model.py).
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.counter.line_counter import LineCounter
from src.detectors.vehicle_detector import VehicleDetector
from src.input.video_source import VideoSource
from src.tracker.bytetrack_wrapper import VehicleTracker

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
VEHICLE_WEIGHTS = ROOT_DIR / CONFIG["paths"]["vehicle_model"]


def make_moving_bus_video(path: Path, frames: int = 45, size=(960, 540)) -> None:
    import ultralytics

    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    bus = cv2.resize(bus, None, fx=0.35, fy=0.35)
    height, width = bus.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, size)
    x0 = (size[0] - width) // 2
    max_top = size[1] - height
    for i in range(frames):
        top = round(max_top * i / (frames - 1))
        canvas = np.full((size[1], size[0], 3), 114, dtype=np.uint8)
        canvas[top:top + height, x0:x0 + width] = bus
        writer.write(canvas)
    writer.release()


@unittest.skipUnless(VEHICLE_WEIGHTS.is_file(), "vehicle model not prepared")
class CounterPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "moving_bus.mp4"
        make_moving_bus_video(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bus_crossing_line_is_counted_once(self):
        detector = VehicleDetector.from_config(CONFIG, ROOT_DIR)
        tracker = VehicleTracker.from_config(CONFIG, detector, ROOT_DIR)
        tracker.reset()
        counter = None
        track_ids = set()
        with VideoSource("video", self.video) as source:
            for frame in source:
                if counter is None:
                    counter = LineCounter.from_config(CONFIG["counting"], frame.width, frame.height,
                                                      minimum_track_age=tracker.minimum_track_age)
                update = tracker.update(frame.image, frame.index)
                track_ids.update(v.track_id for v in update.vehicles)
                counter.update(update.vehicles, frame.index, frame.position_seconds)
                counter.forget(update.removed_ids)

        self.assertTrue(track_ids, "no vehicle was tracked")
        self.assertEqual(counter.total, 1, f"counts={counter.counts}, track_ids={track_ids}")
        self.assertEqual(counter.totals[CONFIG["counting"]["direction_positive"]], 1)
        self.assertEqual(counter.events[0].class_name, "bus")

        # A second stream must start from fresh Track IDs.
        tracker.reset()
        self.assertEqual(tracker.tracks, {})

    def test_detect_returns_only_vehicle_classes(self):
        import ultralytics

        detector = VehicleDetector.from_config(CONFIG, ROOT_DIR)
        image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
        detections = detector.detect(image)
        self.assertTrue(detections)
        self.assertTrue(all(d.class_name in CONFIG["inference"]["vehicle_classes"] for d in detections))
        self.assertTrue(all(d.track_id is None for d in detections))

    def test_demo_script_runs(self):
        output = Path(self.tmp.name) / "demo.mp4"
        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "run_pipeline.py"), "--source", str(self.video),
             "--output", str(output), "--crops-dir", str(Path(self.tmp.name) / "crops"), "--no-db"]
            + ([] if (ROOT_DIR / CONFIG["paths"]["plate_model"]).is_file() else ["--no-plates"]),
            capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("Totals:", result.stdout)
        self.assertTrue(output.is_file() and output.stat().st_size > 0)
        with VideoSource("video", output) as source:
            self.assertEqual(sum(1 for _ in source), 45)


if __name__ == "__main__":
    unittest.main()
