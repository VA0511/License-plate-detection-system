"""Drawing helpers for boxes, tracks, plates, and counters (FR-09, step 7).

``Annotator.draw`` returns an annotated copy of a frame showing:

* the counting line, with arrows and labels for both counting directions;
* every tracked vehicle: box coloured by class, ``#track class`` label and the
  voted plate (``?`` suffix while uncertain), plus its recent trail;
* plate boxes found in this frame;
* vehicles that were just counted, highlighted for a short time;
* a panel with the counts per direction and class, the total and the FPS.

OpenCV's ``putText`` only draws ASCII, so text with other characters (e.g.
Vietnamese direction labels such as "vào") is drawn with Pillow instead.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CLASS_COLORS = {  # BGR
    "motorcycle": (0, 200, 255),
    "car": (60, 200, 60),
    "bus": (255, 150, 0),
    "truck": (220, 60, 220),
}
DEFAULT_COLOR = (200, 200, 200)
LINE_COLOR = (0, 230, 255)
PLATE_COLOR = (0, 0, 255)
COUNTED_COLOR = (0, 0, 255)
FONT_CANDIDATES = ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/System/Library/Fonts/Supplemental/Arial.ttf")


@lru_cache(maxsize=8)
def _pil_font(size: int):
    from PIL import ImageFont

    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def text_size(text: str, scale: float = 0.55, thickness: int = 1, force_pil: bool = False) -> tuple[int, int]:
    if text.isascii() and not force_pil:
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        return width, height + baseline
    font = _pil_font(max(10, int(round(scale * 30))))
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top + 4


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], color=(255, 255, 255), scale: float = 0.55,
             thickness: int = 1, background=None, padding: int = 3, force_pil: bool = False) -> None:
    """Draw text whose top-left corner is ``origin``; optional filled background box.

    ASCII text uses OpenCV; other text (or ``force_pil``) uses Pillow with a TrueType font.
    """
    x, y = int(origin[0]), int(origin[1])
    width, height = text_size(text, scale, thickness, force_pil)
    if background is not None:
        cv2.rectangle(image, (x - padding, y - padding), (x + width + padding, y + height + padding), background, -1)
    if text.isascii() and not force_pil:
        (_, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.putText(image, text, (x, y + text_height), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw

    x1, y1 = max(0, x - padding), max(0, y - padding)
    x2, y2 = min(image.shape[1], x + width + padding), min(image.shape[0], y + height + padding)
    if x2 <= x1 or y2 <= y1:
        return
    patch = Image.fromarray(cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(patch).text((x - x1, y - y1), text, font=_pil_font(max(10, int(round(scale * 30)))),
                               fill=(color[2], color[1], color[0]))
    image[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)


def smooth_trail(points, window: int = 7) -> np.ndarray:
    """Moving average over ``window`` points (edges padded), so detector jitter does not zigzag."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 3 or window <= 1:
        return pts
    k = min(int(window), len(pts))
    padded = np.pad(pts, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    return np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)], axis=1)


class Annotator:
    """Draw pipeline results on frames for one counting-line configuration."""

    def __init__(self, line_start, line_end, positive_label: str = "inbound", negative_label: str = "outbound",
                 class_colors: dict | None = None, show_trails: bool = True, highlight_frames: int = 15,
                 trail_smoothing: int = 7, min_trail_length: float = 40.0) -> None:
        self.line_start = (int(round(line_start[0])), int(round(line_start[1])))
        self.line_end = (int(round(line_end[0])), int(round(line_end[1])))
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.class_colors = {**CLASS_COLORS, **(class_colors or {})}
        self.show_trails = show_trails
        self.highlight_frames = max(0, int(highlight_frames))
        self.trail_smoothing = int(trail_smoothing)
        self.min_trail_length = float(min_trail_length)
        """Trails whose smoothed start-to-end distance is shorter (a vehicle standing still) are not drawn."""
        self._recent: dict[int, tuple[int, str]] = {}  # track_id -> (frames left, direction)

    @classmethod
    def from_counter(cls, counter, **kwargs) -> "Annotator":
        return cls(counter.line_start, counter.line_end, counter.positive_label, counter.negative_label, **kwargs)

    def color_for(self, class_name: str):
        return self.class_colors.get(class_name, DEFAULT_COLOR)

    # ------------------------------------------------------------------ public

    def draw(self, image: np.ndarray, vehicles=(), trails: dict | None = None, plates: dict | None = None,
             plate_votes: dict | None = None, counts: dict | None = None, totals: dict | None = None,
             crossings=(), fps: float | None = None, extra_lines=()) -> np.ndarray:
        """Return an annotated copy of ``image``.

        trails: {track_id: [(x, y), ...]}; plates: {track_id: PlateDetection} found this frame;
        plate_votes: {track_id: VoteResult}; crossings: CrossingEvents counted in this frame.
        """
        canvas = image.copy()
        for event in crossings:
            self._recent[event.track_id] = (self.highlight_frames, event.direction)
        self._draw_line(canvas)
        for vehicle in vehicles:
            trail = (trails or {}).get(vehicle.track_id)
            if self.show_trails and trail is not None and len(trail) > 1:
                # Window grows with the trail (a third of it): at high frame rates jitter spans many frames.
                smoothed = smooth_trail(trail, max(self.trail_smoothing, len(trail) // 3))
                if float(np.hypot(*(smoothed[-1] - smoothed[0]))) < self.min_trail_length:
                    continue  # standing (almost) still: the trail would only show box jitter
                points = np.round(smoothed).astype(np.int32)
                cv2.polylines(canvas, [points], False, self.color_for(vehicle.class_name), 2, cv2.LINE_AA)
        for plate in (plates or {}).values():
            x1, y1, x2, y2 = (int(v) for v in plate.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), PLATE_COLOR, 2)
        for vehicle in vehicles:
            self._draw_vehicle(canvas, vehicle, (plate_votes or {}).get(vehicle.track_id))
        if counts is not None:
            self._draw_panel(canvas, counts, totals or {}, fps, extra_lines)
        self._recent = {tid: (left - 1, d) for tid, (left, d) in self._recent.items() if left > 1}
        return canvas

    def draw_line_preview(self, image: np.ndarray) -> np.ndarray:
        """Only the counting line and its direction labels (for configuring the line)."""
        canvas = image.copy()
        self._draw_line(canvas)
        return canvas

    # ------------------------------------------------------------------ parts

    def _draw_line(self, canvas: np.ndarray) -> None:
        start, end = np.array(self.line_start, float), np.array(self.line_end, float)
        cv2.line(canvas, self.line_start, self.line_end, LINE_COLOR, 3, cv2.LINE_AA)
        for point in (self.line_start, self.line_end):
            cv2.circle(canvas, point, 6, LINE_COLOR, -1, cv2.LINE_AA)
        direction = end - start
        length = float(np.hypot(*direction))
        if length < 1:
            return
        # Normal pointing to the positive side (right-hand side when walking start -> end on screen).
        normal = np.array([-direction[1], direction[0]]) / length
        arrow = max(25.0, min(60.0, length * 0.08))
        # Arrows near the line ends so they do not hide vehicles crossing in the middle.
        for sign, label, position in ((1, self.positive_label, 0.9), (-1, self.negative_label, 0.1)):
            tail = start + direction * position - sign * normal * arrow * 0.5
            head = tail + sign * normal * arrow
            cv2.arrowedLine(canvas, tuple(int(v) for v in tail), tuple(int(v) for v in head), LINE_COLOR, 2,
                            cv2.LINE_AA, tipLength=0.35)
            width, height = text_size(label, 0.55)
            # Label centre beyond the arrow head, far enough along the normal to clear the line.
            reach = abs(normal[0]) * width / 2 + abs(normal[1]) * height / 2 + 8
            centre = head + sign * normal * reach
            put_text(canvas, label, (int(centre[0] - width / 2), int(centre[1] - height / 2)), (0, 0, 0), 0.55, 1,
                     background=LINE_COLOR)

    def _draw_vehicle(self, canvas: np.ndarray, vehicle, vote) -> None:
        color = self.color_for(vehicle.class_name)
        x1, y1, x2, y2 = (int(v) for v in vehicle.bbox)
        recent = self._recent.get(vehicle.track_id)
        thickness = 4 if recent else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COUNTED_COLOR if recent else color, thickness)
        label = f"#{vehicle.track_id} {vehicle.class_name}"
        if vote is not None and vote.text:
            label += f" | {vote.text}" + ("" if vote.status == "confirmed" else "?")
        if recent:
            label += f" | {recent[1]}"
        width, height = text_size(label, 0.5)
        top = y1 - height - 6 if y1 - height - 6 >= 0 else y2 + 4
        put_text(canvas, label, (x1 + 3, top), (0, 0, 0), 0.5, 1, background=COUNTED_COLOR if recent else color)
        anchor = (int((x1 + x2) / 2), y2)
        cv2.circle(canvas, anchor, 4, color, -1, cv2.LINE_AA)

    def _draw_panel(self, canvas: np.ndarray, counts: dict, totals: dict, fps, extra_lines) -> None:
        lines = []
        for direction in (self.positive_label, self.negative_label):
            per_class = counts.get(direction, {})
            detail = ", ".join(f"{name} {n}" for name, n in sorted(per_class.items()) if n) or "-"
            lines.append(f"{direction}: {totals.get(direction, 0)}  ({detail})")
        lines.append(f"total: {sum(totals.values())}" + (f"   fps: {fps:.1f}" if fps is not None else ""))
        lines.extend(extra_lines)
        scale = max(0.5, min(0.8, canvas.shape[1] / 1600))
        use_pil = not all(line.isascii() for line in lines)  # one font for the whole panel
        heights = [text_size(line, scale, 2, use_pil)[1] for line in lines]
        width = max(text_size(line, scale, 2, use_pil)[0] for line in lines) + 20
        height = sum(heights) + 8 * len(lines) + 12
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, dst=canvas)
        y = 16
        for line, line_height in zip(lines, heights):
            put_text(canvas, line, (18, y), (255, 255, 255), scale, 2, force_pil=use_pil)
            y += line_height + 8
