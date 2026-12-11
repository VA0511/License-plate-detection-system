import unittest
from dataclasses import dataclass

import numpy as np

from src.detectors.plate_detector import (
    PlateDetection,
    PlateDetector,
    VehiclePlateAssociator,
    box_iou,
    center_inside,
    crop_image,
    expand_box,
    resolve_shared_plates,
    select_plate,
)


@dataclass
class Vehicle:
    track_id: int
    bbox: tuple
    is_confirmed: bool = True


def plate(track_id, bbox=(10, 10, 50, 30), conf=0.8, frame_index=0):
    return PlateDetection(bbox, conf, np.zeros((5, 5, 3), np.uint8), track_id, frame_index)


def make_detector(predict):
    """A PlateDetector without a model; ``predict(crops)`` stands in for YOLO."""
    detector = object.__new__(PlateDetector)
    detector.vehicle_padding = 0.0
    detector.min_vehicle_size = 40
    detector.crop_margin = 0.0
    detector.crops_seen = []

    def fake_predict(crops):
        detector.crops_seen.extend(c.shape for c in crops)
        return predict(crops)

    detector._predict = fake_predict
    return detector


class GeometryTest(unittest.TestCase):
    def test_expand_box_clips_to_image(self):
        self.assertEqual(expand_box((10, 10, 110, 60), 0.1, 200, 100), (0, 5, 120, 65))
        self.assertEqual(expand_box((0, 0, 200, 100), 0.5, 200, 100), (0, 0, 200, 100))

    def test_iou_and_center(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(box_iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)
        self.assertTrue(center_inside((40, 40, 60, 60), (0, 0, 100, 100)))
        self.assertFalse(center_inside((90, 90, 130, 130), (0, 0, 100, 100)))

    def test_select_plate_prefers_confident_plate_inside_vehicle(self):
        candidates = [((0, 0, 10, 10), 0.95), ((40, 80, 60, 90), 0.6), ((45, 70, 65, 80), 0.7)]
        self.assertEqual(select_plate(candidates, (20, 20, 100, 100)), ((45, 70, 65, 80), 0.7))
        self.assertIsNone(select_plate([((0, 0, 10, 10), 0.9)], (20, 20, 100, 100)))

    def test_shared_plate_goes_to_smallest_vehicle(self):
        shared = ((100, 100, 140, 120), 0.8)
        kept = resolve_shared_plates(
            {1: shared, 2: shared, 3: ((300, 300, 340, 320), 0.7)},
            {1: (0, 0, 500, 400), 2: (80, 60, 180, 160), 3: (250, 250, 400, 400)},
        )
        self.assertEqual(sorted(kept), [2, 3])

    def test_crop_image_and_quality(self):
        image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
        self.assertEqual(crop_image(image, (10, 20, 50, 40)).shape, (20, 40, 3))
        small, large = plate(1, (0, 0, 20, 10), 0.9), plate(1, (0, 0, 80, 40), 0.7)
        self.assertGreater(large.quality, small.quality)


class DetectInVehiclesTest(unittest.TestCase):
    def test_maps_crop_coordinates_back_to_frame(self):
        detector = make_detector(lambda crops: [[((20, 50, 60, 70), 0.9)] for _ in crops])
        image = np.zeros((400, 600, 3), np.uint8)
        plates = detector.detect_in_vehicles(image, [Vehicle(7, (100, 200, 200, 300))], frame_index=3)
        self.assertEqual(list(plates), [7])
        self.assertEqual(plates[7].bbox, (120, 250, 160, 270))
        self.assertEqual(plates[7].crop.shape, (20, 40, 3))
        self.assertEqual((plates[7].track_id, plates[7].frame_index), (7, 3))

    def test_small_vehicles_are_skipped_and_batched(self):
        detector = make_detector(lambda crops: [[] for _ in crops])
        image = np.zeros((400, 600, 3), np.uint8)
        vehicles = [Vehicle(1, (0, 0, 30, 100)), Vehicle(2, (0, 0, 100, 100)), Vehicle(3, (200, 200, 300, 260))]
        self.assertEqual(detector.detect_in_vehicles(image, vehicles), {})
        self.assertEqual(detector.crops_seen, [(100, 100, 3), (60, 100, 3)])

    def test_plate_outside_vehicle_is_ignored(self):
        # Padding lets the crop include area outside the vehicle; a plate there is not the vehicle's.
        detector = make_detector(lambda crops: [[((0, 0, 8, 4), 0.9)] for _ in crops])
        detector.vehicle_padding = 0.2
        image = np.zeros((400, 600, 3), np.uint8)
        self.assertEqual(detector.detect_in_vehicles(image, [Vehicle(1, (100, 100, 200, 200))]), {})


class FakePlateDetector:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def detect_in_vehicles(self, image, vehicles, frame_index=None):
        self.calls.append((frame_index, [v.track_id for v in vehicles]))
        return self.results.pop(0) if self.results else {}


class AssociatorTest(unittest.TestCase):
    def test_runs_every_n_frames_on_confirmed_tracks(self):
        fake = FakePlateDetector([])
        associator = VehiclePlateAssociator(fake, every_n_frames=2, only_confirmed=True)
        vehicles = [Vehicle(1, (0, 0, 100, 100)), Vehicle(2, (0, 0, 100, 100), is_confirmed=False)]
        for i in range(5):
            associator.update(None, vehicles, i)
        self.assertEqual(fake.calls, [(0, [1]), (2, [1]), (4, [1])])

    def test_keeps_best_plate_and_forgets(self):
        fake = FakePlateDetector([
            {1: plate(1, (0, 0, 40, 10), 0.9, 0)},
            {1: plate(1, (0, 0, 120, 30), 0.7, 1)},
            {1: plate(1, (0, 0, 40, 10), 0.95, 2)},
        ])
        associator = VehiclePlateAssociator(fake)
        for i in range(3):
            associator.update(None, [Vehicle(1, (0, 0, 200, 200))], i)
        state = associator.tracks[1]
        self.assertEqual(state.observations, 3)
        self.assertEqual(state.best.frame_index, 1)  # biggest view wins
        self.assertEqual(state.last.frame_index, 2)
        self.assertEqual(associator.best(1).frame_index, 1)
        final = associator.forget([1, 99])
        self.assertEqual(len(final), 1)
        self.assertIsNone(associator.best(1))

    def test_nothing_to_search(self):
        fake = FakePlateDetector([])
        associator = VehiclePlateAssociator(fake)
        self.assertEqual(associator.update(None, [], 0), {})
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
