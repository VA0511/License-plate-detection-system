"""Directed virtual-line crossing counter (FR-04, FR-05).

A vehicle is counted when its anchor point (normally the bottom-center of its box)
moves from one side of the counting line to the other **and** the step between the
two positions actually passes through the line segment, not beside its ends.

Direction: walking on screen from ``line_start`` to ``line_end``, the right-hand
side is the *positive* side. Moving from the left-hand side to the right-hand side
is counted as ``positive_label``; the opposite move as ``negative_label``. With the
default horizontal line drawn left to right, a vehicle moving **down** the image
is counted as positive.

Points inside a band of ``margin`` pixels on either side of the line do not change
a track's side (hysteresis). Detector boxes jitter by a few pixels from frame to
frame; without the band, a vehicle standing still with its anchor near the line
could "cross" it on noise alone. A vehicle that stops on the line is still counted
once when it leaves the band on the other side.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Protocol

Point = tuple[float, float]
_EPS = 1e-9


class CountableTrack(Protocol):
    track_id: int
    anchor: Point
    class_name: str
    confidence: float
    age: int


@dataclass(frozen=True)
class CrossingEvent:
    track_id: int
    class_name: str
    direction: str
    frame_index: int
    """Frame in which the anchor crossed the line."""
    position_seconds: float
    point: Point
    """Anchor position right after the crossing."""
    confidence: float


@dataclass
class _Pending:
    direction: str
    frame_index: int
    position_seconds: float
    point: Point


@dataclass
class _TrackLineState:
    side: int  # -1 or +1, never 0
    point: Point  # last anchor seen on that side
    counted: set = field(default_factory=set)  # directions already counted
    pending: _Pending | None = None


def _cross(origin: Point, a: Point, b: Point) -> float:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def _sign(value: float) -> int:
    if value > _EPS:
        return 1
    if value < -_EPS:
        return -1
    return 0


class LineCounter:
    """Count tracks that cross one directed line segment, by direction and class."""

    def __init__(
        self,
        line_start: Point,
        line_end: Point,
        positive_label: str = "inbound",
        negative_label: str = "outbound",
        count_once_per_track: bool = True,
        minimum_track_age: int = 1,
        margin: float = 0.0,
    ) -> None:
        line_start = (float(line_start[0]), float(line_start[1]))
        line_end = (float(line_end[0]), float(line_end[1]))
        if abs(line_start[0] - line_end[0]) < _EPS and abs(line_start[1] - line_end[1]) < _EPS:
            raise ValueError("Counting line start and end must be different points.")
        if positive_label == negative_label:
            raise ValueError("Positive and negative direction labels must differ.")
        self.line_start = line_start
        self.line_end = line_end
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.count_once_per_track = bool(count_once_per_track)
        self.minimum_track_age = max(1, int(minimum_track_age))
        if margin < 0:
            raise ValueError("Crossing margin must be >= 0.")
        self.margin = float(margin)
        self._length = float(((line_end[0] - line_start[0]) ** 2 + (line_end[1] - line_start[1]) ** 2) ** 0.5)
        self._states: dict[int, _TrackLineState] = {}
        self._counts: dict[str, dict[str, int]] = {positive_label: defaultdict(int), negative_label: defaultdict(int)}
        self.events: list[CrossingEvent] = []

    @classmethod
    def from_config(
        cls,
        counting_config: dict,
        frame_width: int,
        frame_height: int,
        minimum_track_age: int = 1,
    ) -> "LineCounter":
        """Build from the ``counting`` config section (line coordinates normalized 0..1)."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(f"Invalid frame size {frame_width}x{frame_height}.")

        def to_pixels(point) -> Point:
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Counting line point {point} must be normalized to 0..1.")
            return (x * frame_width, y * frame_height)

        return cls(
            line_start=to_pixels(counting_config["line_start"]),
            line_end=to_pixels(counting_config["line_end"]),
            positive_label=counting_config.get("direction_positive", "inbound"),
            negative_label=counting_config.get("direction_negative", "outbound"),
            count_once_per_track=counting_config.get("count_once_per_track", True),
            minimum_track_age=minimum_track_age,
            # crossing_margin is a fraction of the frame height (resolution independent).
            margin=float(counting_config.get("crossing_margin", 0.0)) * frame_height,
        )

    # ------------------------------------------------------------------ geometry

    def distance_to_line(self, point: Point) -> float:
        """Signed perpendicular distance in pixels (positive on the positive side)."""
        return _cross(self.line_start, self.line_end, point) / self._length

    def side_of(self, point: Point) -> int:
        """+1 on the positive side, -1 on the negative side, 0 within ``margin`` of the line."""
        distance = self.distance_to_line(point)
        if distance > self.margin + _EPS:
            return 1
        if distance < -self.margin - _EPS:
            return -1
        return 0

    def _passes_through_segment(self, p: Point, q: Point) -> bool:
        """True if the step p -> q touches the counting segment (p, q on opposite sides)."""
        a, b = self.line_start, self.line_end
        return _sign(_cross(p, q, a)) * _sign(_cross(p, q, b)) <= 0

    # ------------------------------------------------------------------ counting

    def update(self, tracks: Iterable[CountableTrack], frame_index: int, position_seconds: float = 0.0) -> list[CrossingEvent]:
        """Feed the tracks of one frame; return the crossings counted in it."""
        new_events = []
        for track in tracks:
            point = (float(track.anchor[0]), float(track.anchor[1]))
            side = self.side_of(point)
            state = self._states.get(track.track_id)

            if state is None:
                if side != 0:
                    self._states[track.track_id] = _TrackLineState(side=side, point=point)
                continue
            if side == 0:
                continue  # on the line: wait until it leaves to decide

            if side != state.side:
                if self._passes_through_segment(state.point, point):
                    direction = self.positive_label if side > 0 else self.negative_label
                    self._register_crossing(state, direction, frame_index, position_seconds, point)
                state.side = side
            state.point = point

            if state.pending is not None and track.age >= self.minimum_track_age:
                event = self._emit(track, state, state.pending)
                if event is not None:
                    new_events.append(event)
                state.pending = None
        return new_events

    def _register_crossing(self, state: _TrackLineState, direction: str, frame_index: int, position_seconds: float, point: Point) -> None:
        if state.pending is not None and state.pending.direction != direction:
            state.pending = None  # crossed back before being counted: net movement is zero
            return
        state.pending = _Pending(direction, frame_index, position_seconds, point)

    def _emit(self, track: CountableTrack, state: _TrackLineState, pending: _Pending) -> CrossingEvent | None:
        if self.count_once_per_track and state.counted:
            return None
        state.counted.add(pending.direction)
        self._counts[pending.direction][track.class_name] += 1
        event = CrossingEvent(
            track_id=track.track_id,
            class_name=track.class_name,
            direction=pending.direction,
            frame_index=pending.frame_index,
            position_seconds=pending.position_seconds,
            point=pending.point,
            confidence=float(track.confidence),
        )
        self.events.append(event)
        return event

    def forget(self, track_ids: Iterable[int]) -> None:
        """Drop per-track state for tracks that the tracker has removed."""
        for track_id in track_ids:
            self._states.pop(track_id, None)

    def reset(self) -> None:
        self._states.clear()
        for per_class in self._counts.values():
            per_class.clear()
        self.events.clear()

    # ------------------------------------------------------------------ results

    @property
    def counts(self) -> dict[str, dict[str, int]]:
        """{direction: {class_name: count}}"""
        return {direction: dict(per_class) for direction, per_class in self._counts.items()}

    @property
    def totals(self) -> dict[str, int]:
        """{direction: count over all classes}"""
        return {direction: sum(per_class.values()) for direction, per_class in self._counts.items()}

    @property
    def total(self) -> int:
        return sum(self.totals.values())
