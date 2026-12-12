import unittest
from dataclasses import dataclass

import numpy as np

from src.counter.line_counter import CrossingEvent, LineCounter
from src.ocr.postprocessor import VoteResult
from src.visualization.annotator import LINE_COLOR, Annotator, put_text, text_size


@dataclass
class Vehicle:
    track_id: int
    bbox: tuple
    class_name: str = "car"


def crossing(track_id):
    return CrossingEvent(track_id, "car", "inbound", 0, 0.0, (0.0, 0.0), 0.9)


class AnnotatorTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((360, 640, 3), 90, np.uint8)
        self.annotator = Annotator((64, 216), (576, 216), "inbound", "outbound", highlight_frames=2)

    def test_draw_returns_new_image(self):
        out = self.annotator.draw(self.image, [Vehicle(1, (100, 100, 200, 200))])
        self.assertEqual(out.shape, self.image.shape)
        self.assertTrue((self.image == 90).all())  # input untouched
        self.assertFalse((out == 90).all())

    def test_line_is_drawn(self):
        out = self.annotator.draw_line_preview(self.image)
        self.assertEqual(tuple(int(v) for v in out[216, 320]), LINE_COLOR)

    def test_counted_vehicle_highlight_expires(self):
        vehicle = [Vehicle(1, (100, 250, 200, 340))]
        first = self.annotator.draw(self.image, vehicle, crossings=[crossing(1)])
        self.assertIn(1, self.annotator._recent)
        self.annotator.draw(self.image, vehicle)
        self.assertNotIn(1, self.annotator._recent)  # highlight_frames=2
        plain = self.annotator.draw(self.image, vehicle)
        # A point on the bottom edge, away from the anchor dot drawn at its centre.
        self.assertEqual(tuple(int(v) for v in first[340, 120]), (0, 0, 255))  # red box while highlighted
        self.assertNotEqual(tuple(int(v) for v in plain[340, 120]), (0, 0, 255))

    def test_panel_plate_votes_and_trails(self):
        vote = VoteResult("uncertain", "51F-617.12", "51F61712", 0.4, 2, 2, "51F-617.12")
        out = self.annotator.draw(
            self.image, [Vehicle(3, (300, 100, 420, 200), "motorcycle")], trails={3: [(360, 120), (360, 200)]},
            plate_votes={3: vote}, counts={"inbound": {"car": 2}, "outbound": {}}, totals={"inbound": 2, "outbound": 0},
            fps=7.5)
        self.assertLess(int(out[10, 10].mean()), 90)  # dark panel in the top-left corner (padding, not text)

    def test_vietnamese_text_is_rendered(self):
        canvas = np.zeros((60, 200, 3), np.uint8)
        put_text(canvas, "vào - xe máy", (5, 5), (255, 255, 255), 0.6)
        self.assertGreater(int(canvas.sum()), 0)
        self.assertGreater(text_size("vào", 0.6)[0], 0)
        annotator = Annotator((10, 100), (600, 100), "vào", "ra")
        out = annotator.draw(self.image, counts={"vào": {"xe máy": 1}, "ra": {}}, totals={"vào": 1, "ra": 0})
        self.assertFalse((out == 90).all())

    def test_from_counter_and_degenerate_line(self):
        counter = LineCounter((0, 100), (200, 100), "in", "out")
        annotator = Annotator.from_counter(counter)
        self.assertEqual((annotator.positive_label, annotator.line_end), ("in", (200, 100)))
        Annotator((50, 50), (50, 50)).draw_line_preview(self.image)  # zero-length line must not crash

    def test_trail_of_stopped_vehicle_is_not_drawn(self):
        jitter = [(300 + dx, 250 + dy) for dx, dy in ((0, 0), (5, -3), (-4, 4), (6, -2), (-5, 3), (3, -4)) * 8]
        vehicle = [Vehicle(1, (250, 150, 350, 250))]
        with_trail = self.annotator.draw(self.image, vehicle, trails={1: jitter})
        without = self.annotator.draw(self.image, vehicle)
        self.assertTrue((with_trail == without).all())

    def test_moving_trail_is_smoothed(self):
        from src.visualization.annotator import smooth_trail

        zigzag = [(300 + (6 if i % 2 else -6), 100 + 4 * i) for i in range(40)]
        smoothed = smooth_trail(zigzag, 7)
        self.assertEqual(smoothed.shape, (40, 2))
        self.assertLess(np.abs(np.diff(smoothed[3:-3, 0])).max(), 3)  # sideways zigzag mostly removed
        self.assertAlmostEqual(smoothed[20, 1], 180, delta=1)  # forward motion kept
        out = self.annotator.draw(self.image, [Vehicle(1, (250, 200, 350, 260))], trails={1: zigzag})
        self.assertFalse((out[100:250, 290:310] == 90).all())  # trail drawn

    def test_label_near_top_edge_goes_below_box(self):
        out = self.annotator.draw(self.image, [Vehicle(1, (100, 0, 200, 80))])
        self.assertFalse((out[85:100, 100:200] == 90).all())


if __name__ == "__main__":
    unittest.main()
