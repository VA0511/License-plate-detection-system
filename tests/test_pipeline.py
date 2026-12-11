"""TrafficPipeline tests with the real vehicle model on the moving-bus video (no plates, no database)."""

import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import yaml

from src.input.video_source import VideoSource
from src.pipeline import PipelineOptions, TrafficPipeline
from tests.test_event_recorder import FakeStorage
from tests.test_integration_counter import make_moving_bus_video

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
READY = (ROOT_DIR / CONFIG["paths"]["vehicle_model"]).is_file()


@unittest.skipUnless(READY, "vehicle model not prepared")
class TrafficPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "bus.mp4"
        make_moving_bus_video(cls.video)
        cls.pipeline = TrafficPipeline.load(CONFIG, ROOT_DIR, detect_plates=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def source(self):
        return VideoSource("video", self.video)

    def isolated_config(self):
        """Config whose evidence images go to the temp folder, not data/outputs."""
        config = yaml.safe_load(yaml.safe_dump(CONFIG))
        config["paths"]["output_dir"] = str(Path(self.tmp.name) / "outputs")
        return config

    def test_full_run_counts_and_annotates(self):
        options = PipelineOptions(detect_plates=False, record=False)
        results = list(self.pipeline.run(self.source(), options))
        self.assertEqual(len(results), 45)
        self.assertEqual(results[-1].annotated.shape, results[-1].frame.image.shape)
        self.assertEqual(sum(len(r.crossings) for r in results), 1)
        summary = self.pipeline.last_summary
        self.assertEqual((summary.status, summary.processed, summary.totals["inbound"]), ("completed", 45, 1))
        self.assertGreater(summary.fps, 0)
        self.assertEqual(summary.events[0].class_name, "bus")

    def test_runs_are_independent(self):
        options = PipelineOptions(detect_plates=False, record=False)
        list(self.pipeline.run(self.source(), options))
        results = list(self.pipeline.run(self.source(), options))
        ids = {v.track_id for r in results for v in r.vehicles}
        self.assertEqual(min(ids), 1)  # tracker restarted: Track IDs begin at 1 again
        self.assertEqual(self.pipeline.last_summary.totals["inbound"], 1)  # counts not carried over

    def test_counting_line_override_per_run(self):
        config = yaml.safe_load(yaml.safe_dump(CONFIG))
        config["counting"].update(line_start=[0.0, 0.05], line_end=[1.0, 0.05])  # above the bus path: no crossing
        list(self.pipeline.run(self.source(), PipelineOptions(detect_plates=False, record=False), config))
        self.assertEqual(self.pipeline.last_summary.totals["inbound"], 0)

    def test_max_frames_stops_and_records_session(self):
        storage = FakeStorage()
        pipeline = TrafficPipeline(self.isolated_config(), ROOT_DIR, self.pipeline.vehicle_detector,
                                   storage_factory=lambda config: storage)
        results = list(pipeline.run(self.source(), PipelineOptions(detect_plates=False, max_frames=10)))
        self.assertEqual(len(results), 10)
        self.assertEqual(pipeline.last_summary.status, "stopped")
        self.assertEqual(storage.ended, (10, "stopped", None))

    def test_closing_early_marks_session_stopped_and_finalizes_events(self):
        storage = FakeStorage()
        pipeline = TrafficPipeline(self.isolated_config(), ROOT_DIR, self.pipeline.vehicle_detector,
                                   storage_factory=lambda config: storage)
        with closing(pipeline.run(self.source(), PipelineOptions(detect_plates=False))) as results:
            for result in results:
                if result.crossings:
                    break  # like pressing Stop right after the bus was counted
        self.assertEqual(pipeline.last_summary.status, "stopped")
        self.assertEqual(storage.ended[1:], ("stopped", "stopped by user"))
        self.assertEqual(len(storage.events), 1)
        self.assertEqual(storage.plates[1][1], "unread")  # counted track finalized, not left pending

    def test_error_marks_session_failed(self):
        storage = FakeStorage()

        class Broken:
            device = None
            minimum_track_age = 3

            def track(self, image, tracker_config):
                raise RuntimeError("model crashed")

            def reset_tracker(self):
                pass

        pipeline = TrafficPipeline(self.isolated_config(), ROOT_DIR, Broken(), storage_factory=lambda config: storage)
        with self.assertRaises(RuntimeError):
            list(pipeline.run(self.source(), PipelineOptions(detect_plates=False)))
        self.assertEqual(pipeline.last_summary.status, "failed")
        self.assertEqual(storage.ended[1], "failed")
        self.assertIn("model crashed", storage.ended[2])


if __name__ == "__main__":
    unittest.main()
