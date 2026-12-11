"""Tests for crop preparation, OCR scheduling and (when installed) the PaddleOCR reader."""

import importlib.util
import unittest

import cv2
import numpy as np
import yaml
from pathlib import Path

from src.detectors.plate_detector import PlateDetection
from src.ocr.plate_reader import PlateReading, resolve_paddle_device
from src.ocr.postprocessor import CONFIRMED, PlateVoter
from src.ocr.preprocessor import assess_crop, crop_text_region, group_lines, prepare_crop
from src.ocr.track_reader import TrackPlateReader

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))


def render_plate(lines, width=260, line_height=60):
    """Draw a clean synthetic plate (black text on white) with the given lines."""
    widest = max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)[0][0] for text in lines)
    width = max(width, widest + 30)  # never clip the text
    image = np.full((line_height * len(lines) + 20, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (2, 2), (width - 3, image.shape[0] - 3), (30, 30, 30), 3)
    for i, text in enumerate(lines):
        (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)
        cv2.putText(image, text, ((width - w) // 2, 10 + line_height * (i + 1) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 4)
    return image


def box(x1, y1, x2, y2):
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)


class PreprocessorTest(unittest.TestCase):
    def test_quality_checks(self):
        sharp = render_plate(["51F-617.12"])
        self.assertTrue(assess_crop(sharp).ok)
        self.assertIn("too small", assess_crop(sharp[:10, :40]).reason)
        self.assertIn("too blurry", assess_crop(np.full((40, 120, 3), 128, np.uint8)).reason)
        self.assertEqual(assess_crop(np.zeros((0, 0, 3), np.uint8)).reason, "empty crop")

    def test_prepare_crop_upscales_and_pads(self):
        out = prepare_crop(np.zeros((20, 60, 3), np.uint8), minimum_height=48, border=4)
        self.assertEqual(out.shape[:2], (56, 152))

    def test_group_lines_orders_rows_and_pieces(self):
        boxes = [box(100, 70, 180, 110), box(10, 10, 90, 50), box(10, 70, 90, 110), box(100, 12, 180, 52)]
        self.assertEqual(group_lines(boxes), [[1, 3], [2, 0]])
        self.assertEqual(group_lines([]), [])

    def test_crop_text_region_straightens_box(self):
        image = render_plate(["51F-617.12"])
        region = crop_text_region(image, box(10, 10, 210, 60))
        self.assertEqual(region.shape[:2], (50, 200))
        vertical = crop_text_region(image, box(10, 10, 40, 70))
        self.assertEqual(vertical.shape[:2], (30, 60))

    def test_paddle_device_mapping(self):
        self.assertIsNone(resolve_paddle_device("auto"))
        self.assertEqual(resolve_paddle_device("cpu"), "cpu")
        self.assertEqual(resolve_paddle_device(0), "gpu:0")


class FakeReader:
    def __init__(self, lines, confidence=0.95):
        self.lines, self.confidence, self.calls = tuple(lines), confidence, 0

    def read(self, crop):
        self.calls += 1
        return PlateReading(self.lines, (self.confidence,) * len(self.lines), self.confidence)


def detection(track_id, crop):
    return PlateDetection((0, 0, crop.shape[1], crop.shape[0]), 0.9, crop, track_id, 0)


class TrackPlateReaderTest(unittest.TestCase):
    def setUp(self):
        self.crop = render_plate(["51F-617.12"])

    def make(self, reader, **kwargs):
        return TrackPlateReader(reader, PlateVoter(minimum_observations=3, maximum_observations=4), **kwargs)

    def test_reads_every_n_frames_and_confirms(self):
        reader = FakeReader(["51F-617.12"])
        tracks = self.make(reader, every_n_frames=3)
        for frame in range(10):
            tracks.update({7: detection(7, self.crop)}, frame)
        self.assertEqual(reader.calls, 4)  # frames 0, 3, 6, 9
        result = tracks.result(7)
        self.assertEqual((result.status, result.text, result.observations), (CONFIRMED, "51F-617.12", 4))

    def test_stops_when_saturated(self):
        reader = FakeReader(["51F-617.12"])
        tracks = self.make(reader, every_n_frames=1)
        for frame in range(10):
            tracks.update({7: detection(7, self.crop)}, frame)
        self.assertEqual(reader.calls, 4)  # maximum_observations

    def test_rejected_crop_does_not_use_slot(self):
        reader = FakeReader(["51F-617.12"])
        tracks = self.make(reader, every_n_frames=5)
        attempts = tracks.update({7: detection(7, self.crop[:8, :30])}, 0)
        self.assertIsNone(attempts[0].reading)
        tracks.update({7: detection(7, self.crop)}, 1)  # good crop on the next frame is read at once
        self.assertEqual((reader.calls, tracks.rejected, tracks.attempts), (1, 1, 1))

    def test_empty_frames_and_forget(self):
        reader = FakeReader(["WHOOP"])
        tracks = self.make(reader)
        self.assertEqual(tracks.update({}, 0), [])
        tracks.update({1: detection(1, self.crop)}, 1)
        self.assertEqual(tracks.result(1).text, None)
        tracks.forget([1])
        self.assertEqual(tracks.result(1).status, "unread")


@unittest.skipUnless(importlib.util.find_spec("paddleocr"), "paddleocr not installed")
class PaddlePlateReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.ocr.plate_reader import PaddlePlateReader

        cls.reader = PaddlePlateReader.from_config(CONFIG)

    def test_reads_one_line_plate(self):
        reading = self.reader.read(render_plate(["51F-617.12"]))
        self.assertEqual(len(reading.lines), 1)
        from src.ocr.postprocessor import normalize_plate
        self.assertEqual(normalize_plate(list(reading.lines)).formatted, "51F-617.12")
        self.assertGreater(reading.confidence, 0.8)

    def test_reads_two_line_plate_top_to_bottom(self):
        reading = self.reader.read(render_plate(["59-C1", "162.74"], width=200))
        self.assertEqual(len(reading.lines), 2, reading)
        from src.ocr.postprocessor import normalize_plate
        self.assertEqual(normalize_plate(list(reading.lines)).formatted, "59-C1 162.74")

    def test_blank_crop_reads_nothing(self):
        reading = self.reader.read(np.full((60, 200, 3), 240, np.uint8))
        self.assertEqual((reading.lines, reading.confidence), ((), 0.0))


if __name__ == "__main__":
    unittest.main()
