"""Persist a processing run: session, crossing events, evidence images, final plates (step 8).

``EventRecorder`` sits between the counter/OCR and ``EventStorage``:

1. ``start``            -> one row in ``sessions`` with the config used (FR-12);
2. ``record_crossings`` -> each crossing is written immediately with
                           ``plate_status='pending'`` plus a frame image showing the
                           counted vehicle (FR-10);
3. ``finalize_tracks``  -> when a counted track ends, its voted plate, raw OCR text
                           and best plate crop are written to its events (FR-07/08);
4. ``finish``           -> remaining tracks are finalized, the session is closed and
                           the events/statistics CSVs are exported (FR-11).

A failed database write is retried once after reconnecting; if it still fails the
record is appended to ``unsaved_events.jsonl`` in the session folder and processing
continues, so a database hiccup never stops counting or loses an event.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import psycopg

from src.database.storage import EventRecord, EventStorage

LOGGER = logging.getLogger(__name__)


@dataclass
class RecorderStats:
    events_recorded: int = 0
    plates_updated: int = 0
    frame_images: int = 0
    plate_images: int = 0
    failed_writes: int = 0
    csv_files: list = field(default_factory=list)


class EventRecorder:
    def __init__(self, storage: EventStorage, output_dir: str | Path, root_dir: str | Path,
                 save_full_frame: bool = True, save_plate_crop: bool = True, export_csv: bool = True) -> None:
        self.storage = storage
        self.output_dir = Path(output_dir)
        self.root_dir = Path(root_dir)
        self.save_full_frame = bool(save_full_frame)
        self.save_plate_crop = bool(save_plate_crop)
        self.export_csv = bool(export_csv)
        self.session_id: int | None = None
        self.session_dir: Path | None = None
        self.stats = RecorderStats()
        self.counting_line: tuple | None = None
        """(start, end) in pixels; drawn on evidence frames so the crossing can be checked by eye."""
        self._open_tracks: dict[int, list[int | None]] = {}
        """Counted tracks whose plate is not final yet -> their event ids (None = not stored)."""

    @classmethod
    def from_config(cls, config: dict, storage: EventStorage, root_dir: str | Path) -> "EventRecorder":
        output_dir = Path(config["paths"].get("output_dir", "data/outputs"))
        if not output_dir.is_absolute():
            output_dir = Path(root_dir) / output_dir
        settings = config.get("storage", {})
        return cls(storage, output_dir, root_dir,
                   save_full_frame=settings.get("save_full_frame", True),
                   save_plate_crop=settings.get("save_plate_crop", True),
                   export_csv=settings.get("export_csv", True))

    # ------------------------------------------------------------------ lifecycle

    def start(self, source_id: str, config: dict, device: str | None = None) -> int:
        """Open a session; raises StorageError if the database is unreachable."""
        self.session_id = self.storage.start_session(source_id, config, device)
        self.session_dir = self.output_dir / "sessions" / f"session_{self.session_id:05d}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Recording session %d to %s (%s)", self.session_id, self.storage.display_url, self.session_dir)
        return self.session_id

    def set_frame_size(self, width: int, height: int) -> None:
        self._write(lambda: self.storage.set_session_frame_size(self.session_id, width, height),
                    {"type": "frame_size", "width": width, "height": height})

    def finish(self, frames_processed: int, processing_fps: float, status: str = "completed",
               error: str | None = None) -> RecorderStats:
        self.finalize_tracks(list(self._open_tracks), {}, {})
        self._write(lambda: self.storage.end_session(self.session_id, frames_processed, processing_fps, status, error),
                    {"type": "end_session", "frames": frames_processed, "fps": processing_fps, "status": status,
                     "error": error})
        if self.export_csv:
            try:
                self.stats.csv_files = list(self.storage.export_csv(self.session_dir, self.session_id))
            except psycopg.Error as exc:
                LOGGER.error("CSV export failed: %s", exc)
        return self.stats

    # ------------------------------------------------------------------ events

    def record_crossings(self, events: Iterable, frame, vehicles: Iterable = ()) -> list[int | None]:
        """Store crossing events (from ``LineCounter.update``) for the current frame."""
        boxes = {v.track_id: v for v in vehicles}
        ids = []
        for event in events:
            image_path = None
            if self.save_full_frame:
                image_path = self._save_frame(frame, event, boxes.get(event.track_id))
            record = EventRecord(
                session_id=self.session_id, occurred_at=frame.captured_at, source_id=frame.source_id,
                frame_index=event.frame_index, position_seconds=event.position_seconds, track_id=event.track_id,
                vehicle_class=event.class_name, direction=event.direction,
                vehicle_confidence=event.confidence, frame_image_path=image_path,
            )
            event_id = self._write(lambda r=record: self.storage.insert_event(r),
                                   {"type": "event", **{k: _jsonable(v) for k, v in record.__dict__.items()}})
            if event_id is not None:
                self.stats.events_recorded += 1
            self._open_tracks.setdefault(event.track_id, []).append(event_id)
            ids.append(event_id)
        return ids

    def finalize_tracks(self, track_ids: Iterable[int], best_plates: dict, votes: dict) -> None:
        """Write the final plate of counted tracks that ended.

        ``best_plates``: {track_id: PlateDetection} (best crop); ``votes``: {track_id: VoteResult}.
        Tracks that were never counted are ignored.
        """
        for track_id in track_ids:
            event_ids = self._open_tracks.pop(track_id, None)
            if event_ids is None:
                continue
            plate, vote = best_plates.get(track_id), votes.get(track_id)
            crop_path = self._save_plate(track_id, plate, vote) if plate is not None else None
            if vote is not None and vote.total_reads > 0:
                fields = dict(plate_text=vote.text, plate_raw=vote.raw, plate_status=vote.status,
                              plate_confidence=vote.confidence, plate_observations=vote.observations)
            else:
                fields = dict(plate_text=None, plate_raw=None, plate_status="unread", plate_confidence=None,
                              plate_observations=0)
            for event_id in event_ids:
                if event_id is None:
                    self._fallback({"type": "plate", "track_id": track_id, **fields, "plate_crop_path": crop_path})
                    continue
                ok = self._write(lambda e=event_id: self.storage.update_event_plate(e, plate_crop_path=crop_path,
                                                                                    **fields),
                                 {"type": "plate", "event_id": event_id, **fields, "plate_crop_path": crop_path},
                                 returns_value=False)
                if ok:
                    self.stats.plates_updated += 1

    @property
    def open_track_ids(self) -> list[int]:
        return list(self._open_tracks)

    # ------------------------------------------------------------------ evidence images

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root_dir).as_posix()
        except ValueError:
            return path.as_posix()

    def set_counting_line(self, start, end) -> None:
        self.counting_line = ((int(round(start[0])), int(round(start[1]))), (int(round(end[0])), int(round(end[1]))))

    def _save_frame(self, frame, event, vehicle) -> str | None:
        image = frame.image.copy()
        if self.counting_line is not None:
            cv2.line(image, self.counting_line[0], self.counting_line[1], (0, 230, 255), 3, cv2.LINE_AA)
        # The point that crossed the line (bottom-centre of the box by default).
        cv2.circle(image, (int(event.point[0]), int(event.point[1])), 7, (0, 0, 255), -1, cv2.LINE_AA)
        if vehicle is not None:
            x1, y1, x2, y2 = (int(v) for v in vehicle.bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(image, f"#{event.track_id} {event.class_name} {event.direction}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        path = self.session_dir / "frames" / f"frame_{event.frame_index:06d}_track_{event.track_id:05d}.jpg"
        return self._imwrite(path, image, "frame_images")

    def _save_plate(self, track_id: int, plate, vote) -> str | None:
        if not self.save_plate_crop or plate.crop is None or plate.crop.size == 0:
            return None
        label = vote.compact if vote is not None and vote.compact else "unread"
        path = self.session_dir / "plates" / f"track_{track_id:05d}_{label}.jpg"
        return self._imwrite(path, plate.crop, "plate_images")

    def _imwrite(self, path: Path, image: np.ndarray, counter: str) -> str | None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            LOGGER.error("Could not write evidence image %s", path)
            return None
        setattr(self.stats, counter, getattr(self.stats, counter) + 1)
        return self._relative(path)

    # ------------------------------------------------------------------ resilient writes

    def _write(self, operation: Callable, fallback_record: dict, returns_value: bool = True):
        """Run a storage call; reconnect and retry once; else save to the fallback file."""
        for attempt in (1, 2):
            try:
                result = operation()
                return result if returns_value else True
            except psycopg.Error as exc:
                LOGGER.error("Database write failed (attempt %d): %s", attempt, str(exc).splitlines()[0])
                if attempt == 1:
                    try:
                        self.storage.reconnect()
                    except Exception as reconnect_error:  # noqa: BLE001 - keep processing whatever happened
                        LOGGER.error("Reconnect failed: %s", reconnect_error)
                        break
        self._fallback(fallback_record)
        return None if returns_value else False

    def _fallback(self, record: dict) -> None:
        self.stats.failed_writes += 1
        path = self.session_dir / "unsaved_events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"session_id": self.session_id, **record}, ensure_ascii=False, default=str) + "\n")
        LOGGER.warning("Saved record to %s instead of the database", path)


def _jsonable(value):
    return value.isoformat() if isinstance(value, datetime) else value
