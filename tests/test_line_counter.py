import unittest
from dataclasses import dataclass

from src.counter.line_counter import LineCounter


@dataclass
class FakeTrack:
    track_id: int
    anchor: tuple
    class_name: str = "car"
    confidence: float = 0.9
    age: int = 10


def run(counter, track_id, points, class_name="car", ages=None):
    events = []
    for i, point in enumerate(points):
        age = ages[i] if ages else 10
        events += counter.update([FakeTrack(track_id, point, class_name, age=age)], frame_index=i, position_seconds=i / 10)
    return events


def make_counter(**kwargs):
    # Horizontal line y=100 from x=0 to x=200, drawn left to right.
    return LineCounter((0, 100), (200, 100), "inbound", "outbound", **kwargs)


class LineCounterTest(unittest.TestCase):
    def test_moving_down_counts_positive(self):
        counter = make_counter()
        events = run(counter, 1, [(100, 60), (100, 90), (100, 110), (100, 140)])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].direction, "inbound")
        self.assertEqual(events[0].frame_index, 2)
        self.assertEqual(counter.counts, {"inbound": {"car": 1}, "outbound": {}})

    def test_moving_up_counts_negative(self):
        counter = make_counter()
        events = run(counter, 1, [(100, 140), (100, 110), (100, 90)], class_name="bus")
        self.assertEqual([e.direction for e in events], ["outbound"])
        self.assertEqual(counter.counts["outbound"], {"bus": 1})

    def test_no_crossing_no_count(self):
        counter = make_counter()
        self.assertEqual(run(counter, 1, [(100, 10), (120, 50), (150, 99)]), [])
        self.assertEqual(counter.total, 0)

    def test_crossing_beside_segment_is_ignored(self):
        counter = make_counter()
        self.assertEqual(run(counter, 1, [(300, 60), (300, 140)]), [])

    def test_diagonal_step_through_segment_counts(self):
        counter = make_counter()
        events = run(counter, 1, [(190, 80), (230, 120)])  # crosses y=100 at x=210 -> outside
        self.assertEqual(events, [])
        counter = make_counter()
        events = run(counter, 2, [(170, 80), (200, 120)])  # crosses y=100 at x=185 -> inside
        self.assertEqual(len(events), 1)

    def test_jitter_on_line_counts_once(self):
        counter = make_counter()
        events = run(counter, 1, [(100, 95), (100, 105), (100, 95), (100, 105), (100, 130)])
        self.assertEqual(len(events), 1)
        self.assertEqual(counter.totals, {"inbound": 1, "outbound": 0})

    def test_point_exactly_on_line_waits(self):
        counter = make_counter()
        events = run(counter, 1, [(100, 80), (100, 100), (100, 100), (100, 120)])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].frame_index, 3)

    def test_count_every_crossing_when_not_once(self):
        counter = make_counter(count_once_per_track=False)
        events = run(counter, 1, [(100, 80), (100, 120), (100, 80)])
        self.assertEqual([e.direction for e in events], ["inbound", "outbound"])

    def test_young_track_crossing_is_counted_when_confirmed(self):
        counter = make_counter(minimum_track_age=3)
        events = run(counter, 1, [(100, 90), (100, 110), (100, 120)], ages=[1, 2, 3])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].frame_index, 1)  # reports the real crossing frame

    def test_young_track_that_crosses_back_is_not_counted(self):
        counter = make_counter(minimum_track_age=5)
        events = run(counter, 1, [(100, 90), (100, 110), (100, 90), (100, 80)], ages=[1, 2, 3, 5])
        self.assertEqual(events, [])

    def test_short_lived_track_is_never_counted(self):
        counter = make_counter(minimum_track_age=3)
        self.assertEqual(run(counter, 1, [(100, 90), (100, 110)], ages=[1, 2]), [])
        self.assertEqual(counter.total, 0)

    def test_separate_tracks_and_classes(self):
        counter = make_counter()
        run(counter, 1, [(50, 80), (50, 120)], class_name="car")
        run(counter, 2, [(60, 80), (60, 120)], class_name="motorcycle")
        run(counter, 3, [(70, 120), (70, 80)], class_name="car")
        self.assertEqual(counter.counts, {"inbound": {"car": 1, "motorcycle": 1}, "outbound": {"car": 1}})
        self.assertEqual(counter.total, 3)

    def test_from_config_scales_normalized_points(self):
        counter = LineCounter.from_config(
            {"line_start": [0.1, 0.6], "line_end": [0.9, 0.6], "direction_positive": "in", "direction_negative": "out"},
            frame_width=1000, frame_height=500,
        )
        self.assertEqual(counter.line_start, (100.0, 300.0))
        self.assertEqual(counter.line_end, (900.0, 300.0))
        self.assertEqual(counter.side_of((500, 400)), 1)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            LineCounter.from_config({"line_start": [0.1, 1.5], "line_end": [0.9, 0.6]}, 100, 100)
        with self.assertRaises(ValueError):
            LineCounter((0, 0), (0, 0))

    def test_margin_ignores_jitter_of_a_stopped_vehicle(self):
        # Anchor of a vehicle standing on the line, jittering +-6 px (like YOLO boxes in a traffic jam).
        jitter = [(100, 100 + d) for d in (-6, 5, -4, 6, -5, 4, -6, 6) * 5]
        self.assertEqual(len(run(make_counter(), 1, jitter)), 1)  # without margin: noise counted as a crossing
        self.assertEqual(run(make_counter(margin=10), 1, jitter), [])

    def test_margin_still_counts_real_crossing_once(self):
        counter = make_counter(margin=10)
        path = [(100, y) for y in range(70, 140, 3)] + [(100, 125), (100, 131), (100, 126)]
        events = run(counter, 1, path)
        self.assertEqual(len(events), 1)
        self.assertGreater(events[0].point[1], 110)  # counted only after leaving the band below the line

    def test_margin_from_config_scales_with_frame_height(self):
        counter = LineCounter.from_config({"line_start": [0.0, 0.5], "line_end": [1.0, 0.5], "crossing_margin": 0.02},
                                          frame_width=1280, frame_height=720)
        self.assertAlmostEqual(counter.margin, 14.4)
        self.assertEqual(counter.side_of((640, 370)), 0)
        self.assertEqual(counter.side_of((640, 380)), 1)
        self.assertAlmostEqual(counter.distance_to_line((640, 300)), -60.0)
        with self.assertRaises(ValueError):
            make_counter(margin=-1)

    def test_forget_and_reset(self):
        counter = make_counter()
        run(counter, 1, [(100, 80), (100, 120)])
        counter.forget([1])
        counter.reset()
        self.assertEqual(counter.total, 0)
        self.assertEqual(counter.events, [])


if __name__ == "__main__":
    unittest.main()
