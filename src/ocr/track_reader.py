"""Per-track OCR scheduling (FR-07, rule 2).

``TrackPlateReader`` receives the plates found in each frame (from
``VehiclePlateAssociator``) and decides which ones to read:

* at most once every ``every_n_frames`` processed frames per track;
* only crops that pass the size/blur check (a rejected crop does not use up
  the slot, so the next frame can try again);
* not any more once the track has ``maximum_observations`` valid reads.

Every read is normalized and handed to ``PlateVoter``; ``result`` gives the
current vote for a track.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.ocr.plate_reader import PlateReader, PlateReading
from src.ocr.postprocessor import PlateText, PlateVoter, VoteResult, normalize_plate
from src.ocr.preprocessor import CropQuality, assess_crop


@dataclass(frozen=True)
class OcrAttempt:
    track_id: int
    frame_index: int | None
    quality: CropQuality
    reading: PlateReading | None = None
    """None when the crop was rejected by the quality check."""
    plate: PlateText | None = None


class TrackPlateReader:
    def __init__(self, reader: PlateReader, voter: PlateVoter, every_n_frames: int = 5,
                 minimum_crop_width: int = 48, minimum_crop_height: int = 16, blur_threshold: float = 40.0,
                 allow_corrections: bool = True) -> None:
        self.reader = reader
        self.voter = voter
        self.every_n_frames = max(1, int(every_n_frames))
        self.minimum_crop_width = int(minimum_crop_width)
        self.minimum_crop_height = int(minimum_crop_height)
        self.blur_threshold = float(blur_threshold)
        self.allow_corrections = bool(allow_corrections)
        self._step = 0
        self._last_read_step: dict[int, int] = {}
        self.attempts = 0
        self.rejected = 0

    @classmethod
    def from_config(cls, config: dict, reader: PlateReader) -> "TrackPlateReader":
        ocr = config.get("ocr", {})
        return cls(
            reader=reader,
            voter=PlateVoter.from_config(ocr),
            every_n_frames=ocr.get("run_every_n_frames", 5),
            minimum_crop_width=ocr.get("minimum_crop_width", 48),
            minimum_crop_height=ocr.get("minimum_crop_height", 16),
            blur_threshold=ocr.get("blur_threshold", 40.0),
            allow_corrections=ocr.get("allow_position_corrections", True),
        )

    def update(self, plates: dict, frame_index: int | None = None) -> list[OcrAttempt]:
        """Call once per processed frame with that frame's ``{track_id: PlateDetection}`` (may be empty)."""
        self._step += 1
        attempts = []
        for track_id, detection in plates.items():
            last = self._last_read_step.get(track_id)
            if last is not None and self._step - last < self.every_n_frames:
                continue
            if self.voter.is_saturated(track_id):
                continue
            quality = assess_crop(detection.crop, self.minimum_crop_width, self.minimum_crop_height,
                                  self.blur_threshold)
            if not quality.ok:
                self.rejected += 1
                attempts.append(OcrAttempt(track_id, frame_index, quality))
                continue
            reading = self.reader.read(detection.crop)
            plate = normalize_plate(list(reading.lines), self.allow_corrections)
            self.voter.add(track_id, plate, reading.confidence)
            self._last_read_step[track_id] = self._step
            self.attempts += 1
            attempts.append(OcrAttempt(track_id, frame_index, quality, reading, plate))
        return attempts

    def result(self, track_id: int) -> VoteResult:
        return self.voter.result(track_id)

    def forget(self, track_ids: Iterable[int]) -> None:
        for track_id in track_ids:
            self.voter.forget(track_id)
            self._last_read_step.pop(track_id, None)

    def reset(self) -> None:
        for track_id in list(self._last_read_step):
            self.forget([track_id])
        self.voter = PlateVoter(self.voter.enabled, self.voter.minimum_observations, self.voter.minimum_confidence,
                                self.voter.maximum_observations)
        self._step = 0
        self.attempts = 0
        self.rejected = 0
