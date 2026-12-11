import tempfile
import unittest
from pathlib import Path

from src.detectors.vehicle_detector import Detection
from src.tracker.bytetrack_wrapper import VehicleTracker


class FakeDetector:
    """Returns a scripted list of detections per frame."""

    def __init__(self, script):
        self.script = list(script)
        self.resets = 0

    def track(self, image, tracker_config):
        return self.script.pop(0) if self.script else []

    def reset_tracker(self):
        self.resets += 1


def det(track_id, class_name="car", conf=0.9, y=100):
    return Detection((10, y - 20, 50, y), conf, 2, class_name, track_id)


class VehicleTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Path(self.tmp.name) / "bytetrack.yaml"
        self.config.write_text("tracker_type: bytetrack\n")

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, script, **kwargs):
        return VehicleTracker(FakeDetector(script), self.config, **kwargs)

    def test_age_confirmation_and_anchor(self):
        tracker = self.make([[det(1)], [det(1)], [det(1)]], minimum_track_age=3)
        states = [tracker.update(None).vehicles[0] for _ in range(3)]
        self.assertEqual([v.age for v in states], [1, 2, 3])
        self.assertEqual([v.is_confirmed for v in states], [False, False, True])
        self.assertEqual(states[0].anchor, (30.0, 100.0))  # bottom-center

    def test_center_anchor(self):
        tracker = self.make([[det(1)]], anchor="center")
        self.assertEqual(tracker.update(None).vehicles[0].anchor, (30.0, 90.0))

    def test_class_vote_is_stable(self):
        script = [[det(1, "car", 0.9)], [det(1, "car", 0.8)], [det(1, "truck", 0.6)]]
        tracker = self.make(script)
        vehicles = [tracker.update(None).vehicles[0] for _ in range(3)]
        self.assertEqual(vehicles[2].raw_class_name, "truck")
        self.assertEqual(vehicles[2].class_name, "car")

    def test_lost_tracks_are_removed(self):
        tracker = self.make([[det(1)], [], [], []], lost_track_buffer=2)
        removed = [tracker.update(None).removed_ids for _ in range(4)]
        self.assertEqual(removed, [[], [], [], [1]])
        self.assertNotIn(1, tracker.tracks)

    def test_trail_and_reset(self):
        tracker = self.make([[det(1, y=100)], [det(1, y=110)]])
        tracker.update(None)
        tracker.update(None)
        self.assertEqual(list(tracker.tracks[1].trail), [(30.0, 100.0), (30.0, 110.0)])
        tracker.reset()
        self.assertEqual(tracker.tracks, {})
        self.assertEqual(tracker.detector.resets, 1)

    def test_missing_config_and_bad_anchor(self):
        with self.assertRaises(FileNotFoundError):
            VehicleTracker(FakeDetector([]), Path(self.tmp.name) / "nope.yaml")
        with self.assertRaises(ValueError):
            self.make([], anchor="top")


if __name__ == "__main__":
    unittest.main()
