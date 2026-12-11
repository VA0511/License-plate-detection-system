"""End-to-end check of steps 1-6 with the real models on a Vietnamese plate.

Picks the first car image of the local Roboflow test split whose plate the OCR
reads as a valid Vietnamese plate, moves it across a synthetic video, and checks
that the counted vehicle gets the same plate through multi-frame voting.
Skipped when the models, PaddleOCR or the dataset are missing.
"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.counter.line_counter import LineCounter
from src.detectors.plate_detector import PlateDetector, VehiclePlateAssociator
from src.detectors.vehicle_detector import VehicleDetector
from src.input.video_source import VideoSource
from src.ocr.postprocessor import CONFIRMED, normalize_plate
from src.tracker.bytetrack_wrapper import VehicleTracker

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
TEST_IMAGES = ROOT_DIR / "data" / "processed" / "plate_roboflow" / "test" / "images"
READY = ((ROOT_DIR / CONFIG["paths"]["vehicle_model"]).is_file() and (ROOT_DIR / CONFIG["paths"]["plate_model"]).is_file()
         and TEST_IMAGES.is_dir() and importlib.util.find_spec("paddleocr") is not None)


class _Box:
    def __init__(self, track_id, bbox):
        self.track_id, self.bbox, self.is_confirmed = track_id, bbox, True


@unittest.skipUnless(READY, "models, paddleocr or plate test images not available")
class OcrPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.ocr.plate_reader import PaddlePlateReader

        cls.vehicles = VehicleDetector.from_config(CONFIG, ROOT_DIR)
        cls.plates = PlateDetector.from_config(CONFIG, ROOT_DIR)
        cls.reader = PaddlePlateReader.from_config(CONFIG)
        cls.image, cls.expected = None, None
        for path in sorted(TEST_IMAGES.glob("CarLongPlate*.jpg"))[:80]:
            image = cv2.imread(str(path))
            boxes = [_Box(i, d.bbox) for i, d in enumerate(cls.vehicles.detect(image)) if d.confidence >= 0.6]
            for plate in cls.plates.detect_in_vehicles(image, boxes).values():
                text = normalize_plate(list(cls.reader.read(plate.crop).lines))
                if text.is_valid and plate.width >= 60:
                    cls.image, cls.expected, cls.image_name = image, text.formatted, path.name
                    break
            if cls.image is not None:
                break
        if cls.image is None:
            raise unittest.SkipTest("no test image with a readable Vietnamese plate")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "vn_plate.mp4"
        height, width = cls.image.shape[:2]
        writer = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))
        for i in range(50):
            top = round((720 - height) * i / 49)
            canvas = np.full((720, 1280, 3), 114, np.uint8)
            canvas[top:top + height, (1280 - width) // 2:(1280 - width) // 2 + width] = cls.image
            writer.write(canvas)
        writer.release()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_counted_vehicle_gets_voted_plate(self):
        from src.ocr.track_reader import TrackPlateReader

        tracker = VehicleTracker.from_config(CONFIG, self.vehicles, ROOT_DIR)
        tracker.reset()
        associator = VehiclePlateAssociator.from_config(CONFIG, self.plates)
        ocr = TrackPlateReader.from_config(CONFIG, self.reader)
        counter = None
        with VideoSource("video", self.video) as source:
            for frame in source:
                if counter is None:
                    counter = LineCounter.from_config(CONFIG["counting"], frame.width, frame.height,
                                                      minimum_track_age=tracker.minimum_track_age)
                update = tracker.update(frame.image, frame.index)
                counter.update(update.vehicles, frame.index, frame.position_seconds)
                ocr.update(associator.update(frame.image, update.vehicles, frame.index), frame.index)

        self.assertEqual(counter.total, 1, self.image_name)
        result = ocr.result(counter.events[0].track_id)
        self.assertEqual(result.text, self.expected, self.image_name)
        self.assertEqual(result.status, CONFIRMED)
        self.assertGreaterEqual(result.observations, CONFIG["ocr"]["multi_frame_voting"]["minimum_observations"])

    def test_demo_script_prints_plate(self):
        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "run_pipeline.py"), "--source", str(self.video),
             "--output", str(Path(self.tmp.name) / "demo.mp4"), "--crops-dir", str(Path(self.tmp.name) / "crops"), "--no-db"],
            capture_output=True, text=True, timeout=900,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn(f"{self.expected} [confirmed", result.stdout)
        self.assertTrue(any(Path(self.tmp.name, "crops").glob("*_confirmed.jpg")))


if __name__ == "__main__":
    unittest.main()
