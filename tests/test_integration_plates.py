"""End-to-end check of step 5 with the real vehicle and plate models.

Uses the first image of the local Roboflow test split in which the vehicle model
finds a vehicle and the plate model finds a plate inside it, then moves that image
across a synthetic video. Skipped when the models or the dataset are missing.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.detectors.plate_detector import PlateDetector, VehiclePlateAssociator, box_iou, center_inside
from src.detectors.vehicle_detector import VehicleDetector
from src.input.video_source import VideoSource
from src.tracker.bytetrack_wrapper import VehicleTracker

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
VEHICLE_WEIGHTS = ROOT_DIR / CONFIG["paths"]["vehicle_model"]
PLATE_WEIGHTS = ROOT_DIR / CONFIG["paths"]["plate_model"]
TEST_IMAGES = ROOT_DIR / "data" / "processed" / "plate_roboflow" / "test" / "images"
READY = VEHICLE_WEIGHTS.is_file() and PLATE_WEIGHTS.is_file() and TEST_IMAGES.is_dir()


class _Box:
    def __init__(self, track_id, bbox):
        self.track_id, self.bbox, self.is_confirmed = track_id, bbox, True


@unittest.skipUnless(READY, "vehicle/plate models or plate test images not available")
class PlatePipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vehicles = VehicleDetector.from_config(CONFIG, ROOT_DIR)
        cls.plates = PlateDetector.from_config(CONFIG, ROOT_DIR)
        cls.image = None
        for path in sorted(TEST_IMAGES.glob("*.jpg"))[:80]:
            image = cv2.imread(str(path))
            boxes = [_Box(i, d.bbox) for i, d in enumerate(cls.vehicles.detect(image)) if d.confidence >= 0.6]
            found = cls.plates.detect_in_vehicles(image, boxes)
            # Need a plate big enough to survive being moved around a synthetic video.
            if any(p.width >= 25 for p in found.values()):
                cls.image, cls.image_name = image, path.name
                break
        if cls.image is None:
            raise unittest.SkipTest("no test image with a detectable vehicle and plate")
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_plates_found_inside_vehicles_are_consistent(self):
        boxes = [_Box(i, d.bbox) for i, d in enumerate(self.vehicles.detect(self.image)) if d.confidence >= 0.6]
        in_vehicles = self.plates.detect_in_vehicles(self.image, boxes, frame_index=0)
        self.assertTrue(in_vehicles, self.image_name)
        claimed = list(in_vehicles.values())
        for track_id, plate in in_vehicles.items():
            vehicle_box = next(b.bbox for b in boxes if b.track_id == track_id)
            self.assertTrue(center_inside(plate.bbox, vehicle_box))
            self.assertLess(plate.width * plate.height, 0.5 * (vehicle_box[2] - vehicle_box[0]) * (vehicle_box[3] - vehicle_box[1]))
            self.assertGreaterEqual(plate.confidence, self.plates.confidence)
            self.assertGreater(plate.crop.size, 0)
            self.assertEqual((plate.track_id, plate.frame_index), (track_id, 0))
        # No plate may be assigned to two vehicles.
        for i, a in enumerate(claimed):
            for b in claimed[i + 1:]:
                self.assertLess(box_iou(a.bbox, b.bbox), 0.5)

    def _make_video(self, path: Path, frames: int = 40, size=(1280, 720)) -> None:
        scale = min(1.0, size[0] * 0.6 / self.image.shape[1], size[1] * 0.6 / self.image.shape[0])
        picture = cv2.resize(self.image, None, fx=scale, fy=scale)
        height, width = picture.shape[:2]
        x0 = (size[0] - width) // 2
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, size)
        for i in range(frames):
            top = round((size[1] - height) * i / (frames - 1))
            canvas = np.full((size[1], size[0], 3), 114, dtype=np.uint8)
            canvas[top:top + height, x0:x0 + width] = picture
            writer.write(canvas)
        writer.release()

    def test_tracked_vehicle_gets_its_plate(self):
        video = Path(self.tmp.name) / "moving_vehicle.mp4"
        self._make_video(video)
        tracker = VehicleTracker.from_config(CONFIG, self.vehicles, ROOT_DIR)
        tracker.reset()
        associator = VehiclePlateAssociator.from_config(CONFIG, self.plates)
        with VideoSource("video", video) as source:
            for frame in source:
                update = tracker.update(frame.image, frame.index)
                found = associator.update(frame.image, update.vehicles, frame.index)
                boxes = {v.track_id: v.bbox for v in update.vehicles}
                for track_id, plate in found.items():
                    self.assertTrue(center_inside(plate.bbox, boxes[track_id]))
        with_plates = {tid: s for tid, s in associator.tracks.items() if s.best is not None}
        self.assertTrue(with_plates, f"no plate associated ({self.image_name})")
        for state in with_plates.values():
            self.assertGreaterEqual(state.observations, 3)
            self.assertGreater(state.best.crop.size, 0)

    def test_demo_script_saves_plate_crops(self):
        video = Path(self.tmp.name) / "demo_source.mp4"
        self._make_video(video)
        crops = Path(self.tmp.name) / "crops"
        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "run_pipeline.py"), "--source", str(video),
             "--output", str(Path(self.tmp.name) / "demo.mp4"), "--crops-dir", str(crops), "--no-db"],
            capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("Plate crops saved:", result.stdout)
        saved = list(crops.glob("track_*.jpg"))
        self.assertTrue(saved, result.stdout)
        self.assertIsNotNone(cv2.imread(str(saved[0])))


if __name__ == "__main__":
    unittest.main()
