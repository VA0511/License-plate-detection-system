"""Video, webcam, and RTSP source adapter.

``VideoSource`` gives the pipeline one iterator of ``Frame`` objects regardless of
where the images come from. Failures to open a source raise ``VideoSourceError``
with a readable message (FR-02). Live sources (webcam, RTSP) are reopened after a
read failure, up to ``max_reconnect_attempts`` times.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

SUPPORTED_MODES = ("video", "webcam", "rtsp")


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot be opened or configured."""


@dataclass(frozen=True)
class Frame:
    """One decoded frame plus where and when it came from."""

    image: np.ndarray
    index: int
    """Position of the frame in the stream, counting skipped frames (0-based)."""
    position_seconds: float
    """Seconds since the start of the stream (video time for files)."""
    captured_at: datetime
    """Wall-clock time (UTC) when the frame was read."""
    source_id: str

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class VideoSource:
    """Iterate over frames from a video file, a webcam, or an RTSP stream."""

    def __init__(
        self,
        mode: str,
        video_path: str | Path | None = None,
        device_index: int = 0,
        rtsp_url: str | None = None,
        frame_stride: int = 1,
        reconnect_interval_seconds: float = 3.0,
        max_reconnect_attempts: int = 5,
    ) -> None:
        if mode not in SUPPORTED_MODES:
            raise VideoSourceError(f"Unsupported input mode '{mode}'. Use one of: {', '.join(SUPPORTED_MODES)}.")
        if frame_stride < 1:
            raise VideoSourceError(f"frame_stride must be >= 1, got {frame_stride}.")
        if mode == "video" and not video_path:
            raise VideoSourceError("Input mode 'video' needs a video_path.")
        if mode == "rtsp" and not rtsp_url:
            raise VideoSourceError("Input mode 'rtsp' needs an RTSP URL.")

        self.mode = mode
        self.video_path = Path(video_path) if video_path else None
        self.device_index = int(device_index)
        self._rtsp_url = rtsp_url
        self.frame_stride = int(frame_stride)
        self.reconnect_interval_seconds = float(reconnect_interval_seconds)
        self.max_reconnect_attempts = int(max_reconnect_attempts)
        self._capture: cv2.VideoCapture | None = None

    @classmethod
    def from_config(cls, input_config: dict, root_dir: str | Path) -> "VideoSource":
        """Build a source from the ``input`` section of ``configs/config.yaml``."""
        mode = input_config.get("mode", "video")
        video_path = None
        if mode == "video":
            raw_path = input_config.get("video_path")
            if not raw_path:
                raise VideoSourceError("config input.video_path is empty.")
            video_path = Path(raw_path)
            if not video_path.is_absolute():
                video_path = Path(root_dir) / video_path

        rtsp_url = None
        if mode == "rtsp":
            env_name = input_config.get("rtsp_url_env", "ALPR_RTSP_URL")
            rtsp_url = os.environ.get(env_name)
            if not rtsp_url:
                raise VideoSourceError(f"Input mode 'rtsp' reads the stream URL from environment variable {env_name}, which is not set.")

        return cls(
            mode=mode,
            video_path=video_path,
            device_index=input_config.get("device_index", 0),
            rtsp_url=rtsp_url,
            frame_stride=input_config.get("frame_stride", 1),
            reconnect_interval_seconds=input_config.get("reconnect_interval_seconds", 3),
            max_reconnect_attempts=input_config.get("max_reconnect_attempts", 5),
        )

    # ------------------------------------------------------------------ properties

    @property
    def is_live(self) -> bool:
        return self.mode in ("webcam", "rtsp")

    @property
    def source_id(self) -> str:
        """A printable source name. RTSP credentials are never included."""
        if self.mode == "video":
            return str(self.video_path)
        if self.mode == "webcam":
            return f"webcam:{self.device_index}"
        return "rtsp:" + _mask_url(self._rtsp_url or "")

    @property
    def fps(self) -> float:
        """Nominal frame rate reported by the source (0.0 when unknown)."""
        self._require_open()
        value = self._capture.get(cv2.CAP_PROP_FPS)
        return float(value) if value and value > 0 and np.isfinite(value) else 0.0

    @property
    def frame_size(self) -> tuple[int, int]:
        """(width, height) reported by the source."""
        self._require_open()
        return (
            int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    @property
    def frame_count(self) -> int | None:
        """Number of frames in a video file, or None for live sources."""
        if self.is_live:
            return None
        self._require_open()
        value = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return value if value > 0 else None

    # ------------------------------------------------------------------ lifecycle

    def open(self) -> "VideoSource":
        if self._capture is not None:
            return self
        if self.mode == "video" and not self.video_path.is_file():
            raise VideoSourceError(f"Video file not found: {self.video_path}")
        self._capture = self._create_capture()
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            raise VideoSourceError(f"Could not open input source {self.source_id}.")
        LOGGER.info("Opened %s", self.source_id)
        return self

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ reading

    def __iter__(self) -> Iterator[Frame]:
        self.open()
        index = -1
        start_monotonic = time.monotonic()
        failures = 0
        while True:
            index += 1
            keep = index % self.frame_stride == 0
            # grab() skips decoding for frames that frame_stride drops.
            ok = self._capture.grab()
            image = None
            if ok and keep:
                ok, image = self._capture.retrieve()
                ok = ok and image is not None
            if not ok:
                if not self.is_live:
                    return  # end of the video file
                failures += 1
                if failures > self.max_reconnect_attempts:
                    raise VideoSourceError(f"Lost {self.source_id} and could not reconnect after {self.max_reconnect_attempts} attempts.")
                LOGGER.warning("Read failed on %s; reconnecting (%d/%d)", self.source_id, failures, self.max_reconnect_attempts)
                self._reconnect()
                index -= 1
                continue
            failures = 0
            if not keep:
                continue
            yield Frame(
                image=image,
                index=index,
                position_seconds=self._position_seconds(index, start_monotonic),
                captured_at=datetime.now(timezone.utc),
                source_id=self.source_id,
            )

    # ------------------------------------------------------------------ helpers

    def _create_capture(self) -> cv2.VideoCapture:
        if self.mode == "video":
            return cv2.VideoCapture(str(self.video_path))
        if self.mode == "webcam":
            return cv2.VideoCapture(self.device_index)
        return cv2.VideoCapture(self._rtsp_url, cv2.CAP_FFMPEG)

    def _reconnect(self) -> None:
        if self._capture is not None:
            self._capture.release()
        time.sleep(self.reconnect_interval_seconds)
        self._capture = self._create_capture()

    def _position_seconds(self, index: int, start_monotonic: float) -> float:
        if not self.is_live:
            fps = self.fps
            if fps > 0:
                return index / fps
        return time.monotonic() - start_monotonic

    def _require_open(self) -> None:
        if self._capture is None:
            raise VideoSourceError("VideoSource is not open; call open() first.")


def _mask_url(url: str) -> str:
    """Hide user:password in an RTSP URL so it never reaches logs."""
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"
