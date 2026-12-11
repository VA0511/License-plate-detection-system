"""ByteTrack integration and per-track history.

``VehicleTracker`` runs the detector's ByteTrack tracking each frame and keeps,
for every Track ID:

* how many frames it has been seen (``age``), so short-lived false positives can
  be ignored until they reach ``minimum_track_age``;
* a confidence-weighted vote over the detected class, so a vehicle that flickers
  between e.g. ``car`` and ``truck`` keeps one stable class;
* a short trail of anchor points for counting and drawing.

Tracks unseen for more than ``lost_track_buffer`` processed frames are removed
and reported in ``TrackUpdate.removed_ids``.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from src.detectors.vehicle_detector import Detection


class TrackingDetector(Protocol):
    def track(self, image: np.ndarray, tracker_config: str | Path) -> list[Detection]: ...

    def reset_tracker(self) -> None: ...


@dataclass(frozen=True)
class TrackedVehicle:
    """A vehicle in the current frame with its stable per-track information."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_name: str
    """Majority class over the track's life (use this for counting)."""
    raw_class_name: str
    """Class detected in this frame only."""
    anchor: tuple[float, float]
    age: int
    """Number of processed frames in which this track was seen."""
    is_confirmed: bool
    """True once age >= minimum_track_age."""


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    last_step: int
    age: int = 0
    class_votes: Counter = field(default_factory=Counter)
    trail: deque = field(default_factory=lambda: deque(maxlen=60))

    @property
    def class_name(self) -> str:
        return self.class_votes.most_common(1)[0][0]


@dataclass(frozen=True)
class TrackUpdate:
    vehicles: list[TrackedVehicle]
    removed_ids: list[int]


class VehicleTracker:
    """Track vehicles across frames of one stream."""

    def __init__(
        self,
        detector: TrackingDetector,
        tracker_config: str | Path,
        anchor: str = "bottom_center",
        minimum_track_age: int = 3,
        lost_track_buffer: int = 30,
        trail_length: int = 60,
    ) -> None:
        tracker_config = Path(tracker_config)
        if not tracker_config.is_file():
            raise FileNotFoundError(f"Tracker config not found: {tracker_config}")
        if anchor not in ("bottom_center", "center"):
            raise ValueError(f"Unknown anchor '{anchor}'. Use 'bottom_center' or 'center'.")
        self.detector = detector
        self.tracker_config = tracker_config
        self.anchor = anchor
        self.minimum_track_age = max(1, int(minimum_track_age))
        self.lost_track_buffer = max(1, int(lost_track_buffer))
        self.trail_length = int(trail_length)
        self._tracks: dict[int, TrackState] = {}
        self._step = 0

    @classmethod
    def from_config(cls, config: dict, detector: TrackingDetector, root_dir: str | Path) -> "VehicleTracker":
        """Build the tracker from the full ``configs/config.yaml`` dictionary."""
        tracking = config["tracking"]
        tracker_name = tracking.get("tracker", "bytetrack")
        if tracker_name != "bytetrack":
            raise ValueError(f"Only the 'bytetrack' tracker is supported, got '{tracker_name}'.")
        tracker_config = Path(tracking["config_file"])
        if not tracker_config.is_absolute():
            tracker_config = Path(root_dir) / tracker_config
        return cls(
            detector=detector,
            tracker_config=tracker_config,
            anchor=config.get("counting", {}).get("anchor", "bottom_center"),
            minimum_track_age=tracking.get("minimum_track_age", 3),
            lost_track_buffer=tracking.get("lost_track_buffer", 30),
        )

    @property
    def tracks(self) -> dict[int, TrackState]:
        return self._tracks

    def reset(self) -> None:
        """Forget all tracks; call before processing a new stream."""
        self.detector.reset_tracker()
        self._tracks.clear()
        self._step = 0

    def update(self, image: np.ndarray, frame_index: int | None = None) -> TrackUpdate:
        """Track one frame and return the vehicles in it."""
        self._step += 1
        frame_index = self._step - 1 if frame_index is None else frame_index
        detections = self.detector.track(image, self.tracker_config)

        vehicles = []
        for detection in detections:
            state = self._tracks.get(detection.track_id)
            if state is None:
                state = TrackState(
                    track_id=detection.track_id,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    last_step=self._step,
                    trail=deque(maxlen=self.trail_length),
                )
                self._tracks[detection.track_id] = state
            if state.last_step == self._step and state.age > 0:
                continue  # defensive: ignore a repeated Track ID within one frame
            state.age += 1
            state.last_frame = frame_index
            state.last_step = self._step
            state.class_votes[detection.class_name] += detection.confidence
            anchor = detection.anchor(self.anchor)
            state.trail.append(anchor)
            vehicles.append(
                TrackedVehicle(
                    track_id=detection.track_id,
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    class_name=state.class_name,
                    raw_class_name=detection.class_name,
                    anchor=anchor,
                    age=state.age,
                    is_confirmed=state.age >= self.minimum_track_age,
                )
            )

        removed = [tid for tid, s in self._tracks.items() if self._step - s.last_step > self.lost_track_buffer]
        for tid in removed:
            del self._tracks[tid]
        return TrackUpdate(vehicles=vehicles, removed_ids=removed)
