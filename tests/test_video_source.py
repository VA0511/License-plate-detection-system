import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.input.video_source import VideoSource, VideoSourceError, _mask_url


def write_video(path: Path, frames: int = 12, fps: float = 10.0, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        image = np.full((size[1], size[0], 3), i * 20 % 255, dtype=np.uint8)
        writer.write(image)
    writer.release()


class VideoSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "clip.mp4"
        write_video(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reads_all_frames_with_timestamps(self):
        with VideoSource("video", self.video) as source:
            self.assertEqual(source.frame_size, (64, 48))
            self.assertAlmostEqual(source.fps, 10.0, places=1)
            frames = list(source)
        self.assertEqual(len(frames), 12)
        self.assertEqual([f.index for f in frames], list(range(12)))
        self.assertAlmostEqual(frames[5].position_seconds, 0.5, places=3)
        self.assertEqual(frames[0].image.shape, (48, 64, 3))
        self.assertEqual(frames[0].source_id, str(self.video))

    def test_frame_stride_skips_frames(self):
        with VideoSource("video", self.video, frame_stride=3) as source:
            indices = [f.index for f in source]
        self.assertEqual(indices, [0, 3, 6, 9])

    def test_missing_file_has_clear_error(self):
        with self.assertRaisesRegex(VideoSourceError, "not found"):
            VideoSource("video", Path(self.tmp.name) / "missing.mp4").open()

    def test_unreadable_file_has_clear_error(self):
        bad = Path(self.tmp.name) / "bad.mp4"
        bad.write_bytes(b"not a video")
        with self.assertRaisesRegex(VideoSourceError, "Could not open"):
            VideoSource("video", bad).open()

    def test_from_config_resolves_relative_path(self):
        source = VideoSource.from_config({"mode": "video", "video_path": "clip.mp4"}, self.tmp.name)
        self.assertEqual(source.video_path, self.video)

    def test_rtsp_requires_environment_variable(self):
        with self.assertRaisesRegex(VideoSourceError, "ALPR_TEST_UNSET_URL"):
            VideoSource.from_config({"mode": "rtsp", "rtsp_url_env": "ALPR_TEST_UNSET_URL"}, ".")

    def test_invalid_settings_rejected(self):
        with self.assertRaises(VideoSourceError):
            VideoSource("ftp", "x")
        with self.assertRaises(VideoSourceError):
            VideoSource("video", self.video, frame_stride=0)

    def test_rtsp_credentials_are_masked(self):
        self.assertEqual(_mask_url("rtsp://admin:secret@10.0.0.5:554/s1"), "rtsp://***@10.0.0.5:554/s1")
        source = VideoSource("rtsp", rtsp_url="rtsp://admin:secret@cam/s1")
        self.assertNotIn("secret", source.source_id)


if __name__ == "__main__":
    unittest.main()
