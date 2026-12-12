"""Orchestration entry point for the video-to-results pipeline (step 9).

``TrafficPipeline`` chains every step for one input source:

    VideoSource -> VehicleTracker (YOLO + ByteTrack) -> LineCounter
                -> VehiclePlateAssociator (plate YOLO) -> TrackPlateReader (PaddleOCR + voting)
                -> EventRecorder (PostgreSQL + evidence images) -> Annotator

Heavy models are loaded once (``TrafficPipeline.load``) and reused by every
``run``, so the dashboard can start many runs without reloading them.

``run`` is a generator yielding one ``FrameResult`` per processed frame. Stopping
early (``break`` plus ``close()``, which ``contextlib.closing`` does for you, a
dashboard Stop button, Ctrl+C) closes the database session as ``stopped``; an
error closes it as ``failed``. The run's totals are in ``pipeline.last_summary``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from src.counter.line_counter import CrossingEvent, LineCounter
from src.detectors.plate_detector import PlateDetector, VehiclePlateAssociator
from src.detectors.vehicle_detector import VehicleDetector
from src.input.video_source import Frame, VideoSource
from src.tracker.bytetrack_wrapper import TrackedVehicle, VehicleTracker
from src.visualization.annotator import Annotator

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineOptions:
    detect_plates: bool = True
    read_plates: bool = True
    record: bool = True
    """Write the session and events to PostgreSQL (needs the database URL)."""
    annotate: bool = True
    max_frames: int | None = None
    crops_dir: Path | None = None
    """If set, save the best plate crop of every finished track here (for inspection)."""


@dataclass
class FrameResult:
    frame: Frame
    annotated: np.ndarray | None
    vehicles: list[TrackedVehicle]
    plates: dict
    crossings: list[CrossingEvent]
    counts: dict
    totals: dict
    processed: int
    fps: float
    plate_votes: dict = field(default_factory=dict)


@dataclass
class RunSummary:
    status: str = "running"
    error: str | None = None
    processed: int = 0
    elapsed: float = 0.0
    counts: dict = field(default_factory=dict)
    totals: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    plate_results: dict = field(default_factory=dict)
    """{track_id: VoteResult} for every track whose plate was read."""
    ocr_attempts: int = 0
    ocr_rejected: int = 0
    saved_crops: int = 0
    session_id: int | None = None
    session_dir: Path | None = None
    recorder_stats: object = None

    @property
    def fps(self) -> float:
        return self.processed / self.elapsed if self.elapsed > 0 else 0.0


class TrafficPipeline:
    def __init__(self, config: dict, root_dir: str | Path, vehicle_detector: VehicleDetector,
                 plate_detector: PlateDetector | None = None, plate_reader=None,
                 storage_factory: Callable | None = None) -> None:
        self.config = config
        self.root_dir = Path(root_dir)
        self.vehicle_detector = vehicle_detector
        self.plate_detector = plate_detector
        self.plate_reader = plate_reader
        self.storage_factory = storage_factory
        self.last_summary: RunSummary | None = None

    @classmethod
    def load(cls, config: dict, root_dir: str | Path, detect_plates: bool = True, read_plates: bool = True
             ) -> "TrafficPipeline":
        """Load the models that ``config`` names (plate/OCR models only if requested)."""
        vehicle_detector = VehicleDetector.from_config(config, root_dir)
        plate_detector = PlateDetector.from_config(config, root_dir) if detect_plates else None
        plate_reader = None
        if detect_plates and read_plates:
            from src.ocr.plate_reader import PaddlePlateReader

            LOGGER.info("Loading PaddleOCR models (the first run downloads them)...")
            plate_reader = PaddlePlateReader.from_config(config)
        return cls(config, root_dir, vehicle_detector, plate_detector, plate_reader)

    def _open_storage(self, config: dict):
        if self.storage_factory is not None:
            return self.storage_factory(config)
        from src.database.storage import EventStorage

        return EventStorage.from_config(config)

    # ------------------------------------------------------------------ run

    def run(self, source: VideoSource, options: PipelineOptions | None = None,
            config: dict | None = None) -> Iterator[FrameResult]:
        """Process ``source`` frame by frame. ``config`` overrides the counting line etc. for this run."""
        options = options or PipelineOptions()
        config = config or self.config
        detect_plates = options.detect_plates and self.plate_detector is not None
        read_plates = detect_plates and options.read_plates and self.plate_reader is not None

        tracker = VehicleTracker.from_config(config, self.vehicle_detector, self.root_dir)
        tracker.reset()
        associator = VehiclePlateAssociator.from_config(config, self.plate_detector) if detect_plates else None
        ocr = None
        if read_plates:
            from src.ocr.track_reader import TrackPlateReader

            ocr = TrackPlateReader.from_config(config, self.plate_reader)

        summary = RunSummary()
        self.last_summary = summary
        recorder = None
        if options.record:
            from src.database.event_recorder import EventRecorder

            storage = self._open_storage(config)  # raises StorageError before any frame is read
            recorder = EventRecorder.from_config(config, storage, self.root_dir)
            summary.session_id = recorder.start(source.source_id, config,
                                                device=str(self.vehicle_detector.device or "auto"))
            summary.session_dir = recorder.session_dir

        counter: LineCounter | None = None
        annotator: Annotator | None = None
        started = time.perf_counter()
        source.open()
        try:
            for frame in source:
                if counter is None:
                    counter = LineCounter.from_config(config["counting"], frame.width, frame.height,
                                                      minimum_track_age=tracker.minimum_track_age)
                    annotator = Annotator.from_counter(counter)
                    if recorder is not None:
                        recorder.set_frame_size(frame.width, frame.height)
                        recorder.set_counting_line(counter.line_start, counter.line_end)

                update = tracker.update(frame.image, frame.index)
                crossings = counter.update(update.vehicles, frame.index, frame.position_seconds)
                if recorder is not None and crossings:
                    recorder.record_crossings(crossings, frame, update.vehicles)
                counter.forget(update.removed_ids)

                plates = {}
                if associator is not None:
                    plates = associator.update(frame.image, update.vehicles, frame.index)
                    if ocr is not None:
                        ocr.update(plates, frame.index)
                self._finish_tracks(update.removed_ids, associator, ocr, recorder, options, summary)

                votes = {v.track_id: ocr.result(v.track_id) for v in update.vehicles} if ocr is not None else {}
                summary.processed += 1
                summary.elapsed = time.perf_counter() - started
                annotated = None
                if options.annotate:
                    trails = {v.track_id: list(tracker.tracks[v.track_id].trail) for v in update.vehicles}
                    annotated = annotator.draw(frame.image, update.vehicles, trails, plates, votes, counter.counts,
                                               counter.totals, crossings, summary.fps)
                yield FrameResult(frame, annotated, update.vehicles, plates, crossings, counter.counts,
                                  counter.totals, summary.processed, summary.fps, votes)
                if options.max_frames and summary.processed >= options.max_frames:
                    summary.status = "stopped"
                    break
            if summary.status == "running":
                summary.status = "completed"
        except (GeneratorExit, KeyboardInterrupt):
            summary.status, summary.error = "stopped", "stopped by user"
            raise
        except BaseException as exc:
            summary.status, summary.error = "failed", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            source.close()
            summary.elapsed = time.perf_counter() - started
            remaining = list(associator.tracks) if associator is not None else []
            if recorder is not None:
                remaining = sorted(set(remaining) | set(recorder.open_track_ids))
            self._finish_tracks(remaining, associator, ocr, recorder, options, summary)
            if counter is not None:
                summary.counts, summary.totals, summary.events = counter.counts, counter.totals, list(counter.events)
            if ocr is not None:
                summary.ocr_attempts, summary.ocr_rejected = ocr.attempts, ocr.rejected
            if recorder is not None:
                try:
                    summary.recorder_stats = recorder.finish(summary.processed, summary.fps, summary.status,
                                                             summary.error)
                finally:
                    recorder.storage.close()

    def _finish_tracks(self, track_ids, associator, ocr, recorder, options, summary) -> None:
        """Collect the final plate of ended tracks, save crops and write them to the database."""
        if not track_ids:
            return
        states = associator.forget(track_ids) if associator is not None else []
        best_plates, votes = {}, {}
        for state in states:
            best = state.best
            if best is None or best.crop.size == 0:
                continue
            best_plates[best.track_id] = best
            if ocr is not None:
                vote = ocr.result(best.track_id)
                votes[best.track_id] = summary.plate_results[best.track_id] = vote
            if options.crops_dir is not None:
                vote = votes.get(best.track_id)
                text = f"_{vote.compact}_{vote.status}" if vote is not None and vote.compact else ""
                name = f"track_{best.track_id:05d}_frame_{best.frame_index}_conf_{best.confidence:.2f}{text}.jpg"
                Path(options.crops_dir).mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(Path(options.crops_dir) / name), best.crop):
                    summary.saved_crops += 1
        if ocr is not None:
            ocr.forget(track_ids)
        if recorder is not None:
            recorder.finalize_tracks(track_ids, best_plates, votes)
