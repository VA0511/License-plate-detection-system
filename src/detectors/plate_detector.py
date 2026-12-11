"""License-plate detection and plate-to-vehicle association (FR-06, step 5).

``PlateDetector`` wraps the fine-tuned plate YOLO model. Its main entry point,
``detect_in_vehicles``, crops every tracked vehicle (plus a small margin), searches
all crops in one batch, maps the plate boxes back to frame coordinates and assigns
at most one plate to each Track ID.

``VehiclePlateAssociator`` runs that search every ``every_n_frames`` frames and
remembers, for each Track ID, the best plate crop seen so far; this is what the
OCR step reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from src.detectors.vehicle_detector import resolve_device

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class PlateDetection:
    """A plate in frame coordinates, optionally tied to a vehicle track."""

    bbox: BBox
    confidence: float
    crop: np.ndarray
    """Plate image cut from the frame (with ``crop_margin`` around the box)."""
    track_id: int | None = None
    frame_index: int | None = None

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def quality(self) -> float:
        """Ranking score for picking a track's best plate: confidence x sqrt(area).

        Larger plates are easier to read, so a slightly less confident but much
        larger view of the same plate wins.
        """
        return self.confidence * float(np.sqrt(max(self.width, 0.0) * max(self.height, 0.0)))


class VehicleBox(Protocol):
    track_id: int
    bbox: BBox


# ---------------------------------------------------------------------- geometry helpers


def expand_box(bbox: BBox, padding: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Grow a box by ``padding`` x its size on each side, clipped to the image (integer pixels)."""
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    return (
        max(0, int(np.floor(x1 - pad_x))),
        max(0, int(np.floor(y1 - pad_y))),
        min(width, int(np.ceil(x2 + pad_x))),
        min(height, int(np.ceil(y2 + pad_y))),
    )


def box_area(bbox: BBox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def box_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = box_area((ix1, iy1, ix2, iy2)) if ix2 > ix1 and iy2 > iy1 else 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def center_inside(inner: BBox, outer: BBox) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2.0, (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def select_plate(candidates: Sequence[tuple[BBox, float]], vehicle_bbox: BBox) -> tuple[BBox, float] | None:
    """Pick the most confident plate whose center lies inside the (unpadded) vehicle box."""
    inside = [c for c in candidates if center_inside(c[0], vehicle_bbox)]
    return max(inside, key=lambda c: c[1]) if inside else None


def resolve_shared_plates(assignments: dict[int, tuple[BBox, float]], vehicle_boxes: dict[int, BBox],
                          iou_threshold: float = 0.5) -> dict[int, tuple[BBox, float]]:
    """When overlapping vehicles claim the same plate, keep it only for the smallest vehicle.

    In dense traffic a large vehicle's box often contains a smaller vehicle in
    front of it; the plate then belongs to the smaller (closer, tighter) box.
    """
    order = sorted(assignments, key=lambda tid: box_area(vehicle_boxes[tid]))
    kept: dict[int, tuple[BBox, float]] = {}
    for track_id in order:
        plate_box = assignments[track_id][0]
        if any(box_iou(plate_box, other[0]) >= iou_threshold for other in kept.values()):
            continue
        kept[track_id] = assignments[track_id]
    return kept


def crop_image(image: np.ndarray, bbox: BBox, margin: float = 0.0) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = expand_box(bbox, margin, width, height)
    return image[y1:y2, x1:x2].copy()


# ---------------------------------------------------------------------- detector


class PlateDetector:
    """Find license plates with the fine-tuned YOLO plate model."""

    def __init__(
        self,
        weights_path: str | Path,
        confidence: float = 0.35,
        iou: float = 0.45,
        image_size: int = 640,
        device=None,
        vehicle_padding: float = 0.05,
        min_vehicle_size: int = 40,
        crop_margin: float = 0.08,
    ) -> None:
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Plate model weights not found: {weights_path}\n"
                "Train one with scripts/train_plate_yolo.py (or on Colab) and copy best.pt there."
            )
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        if self.model.task != "detect" or len(self.model.names) != 1:
            raise ValueError(
                f"{weights_path.name} does not look like a plate model "
                f"(task={self.model.task}, classes={list(self.model.names.values())})."
            )
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = resolve_device(device)
        self.vehicle_padding = float(vehicle_padding)
        self.min_vehicle_size = int(min_vehicle_size)
        self.crop_margin = float(crop_margin)

    @classmethod
    def from_config(cls, config: dict, root_dir: str | Path) -> "PlateDetector":
        """Build the detector from the full ``configs/config.yaml`` dictionary."""
        inference = config["inference"]
        weights = Path(config["paths"]["plate_model"])
        if not weights.is_absolute():
            weights = Path(root_dir) / weights
        return cls(
            weights_path=weights,
            confidence=inference.get("plate_confidence", 0.35),
            iou=inference.get("plate_iou", 0.45),
            image_size=inference.get("plate_image_size", inference.get("image_size", 640)),
            device=inference.get("device"),
            vehicle_padding=inference.get("plate_vehicle_padding", 0.05),
            min_vehicle_size=inference.get("plate_min_vehicle_size", 40),
        )

    def _predict(self, images: list[np.ndarray]) -> list[list[tuple[BBox, float]]]:
        """Run the model on a batch of images; return (bbox, confidence) lists per image."""
        if not images:
            return []
        results = self.model.predict(images, conf=self.confidence, iou=self.iou, imgsz=self.image_size,
                                     device=self.device, verbose=False)
        output = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                output.append([])
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            output.append([(tuple(float(v) for v in xyxy[i]), float(conf[i])) for i in range(len(xyxy))])
        return output

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        """Find all plates in a whole image (no vehicle association)."""
        candidates = self._predict([image])[0]
        return [PlateDetection(bbox, conf, crop_image(image, bbox, self.crop_margin)) for bbox, conf in candidates]

    def detect_in_vehicles(self, image: np.ndarray, vehicles: Iterable[VehicleBox],
                           frame_index: int | None = None) -> dict[int, PlateDetection]:
        """Search a plate inside each vehicle box; return {track_id: plate} for vehicles with one."""
        height, width = image.shape[:2]
        crops, regions, vehicle_boxes = [], [], {}
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.bbox
            if x2 - x1 < self.min_vehicle_size or y2 - y1 < self.min_vehicle_size:
                continue
            region = expand_box(vehicle.bbox, self.vehicle_padding, width, height)
            if region[2] - region[0] < 2 or region[3] - region[1] < 2:
                continue
            crops.append(image[region[1]:region[3], region[0]:region[2]])
            regions.append((vehicle.track_id, region))
            vehicle_boxes[vehicle.track_id] = tuple(float(v) for v in vehicle.bbox)

        assignments: dict[int, tuple[BBox, float]] = {}
        for (track_id, region), candidates in zip(regions, self._predict(crops)):
            ox, oy = region[0], region[1]
            in_frame = [((b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy), c) for b, c in candidates]
            chosen = select_plate(in_frame, vehicle_boxes[track_id])
            if chosen is not None:
                assignments[track_id] = chosen

        plates = {}
        for track_id, (bbox, conf) in resolve_shared_plates(assignments, vehicle_boxes).items():
            plates[track_id] = PlateDetection(bbox, conf, crop_image(image, bbox, self.crop_margin), track_id, frame_index)
        return plates


# ---------------------------------------------------------------------- per-track memory


@dataclass
class TrackPlateState:
    best: PlateDetection | None = None
    last: PlateDetection | None = None
    observations: int = 0
    """Number of frames in which a plate was found for this track."""


class VehiclePlateAssociator:
    """Schedule plate searches and keep the best plate per Track ID."""

    def __init__(self, detector: PlateDetector, every_n_frames: int = 1, only_confirmed: bool = True) -> None:
        self.detector = detector
        self.every_n_frames = max(1, int(every_n_frames))
        self.only_confirmed = bool(only_confirmed)
        self._states: dict[int, TrackPlateState] = {}
        self._step = 0

    @classmethod
    def from_config(cls, config: dict, detector: PlateDetector) -> "VehiclePlateAssociator":
        inference = config["inference"]
        return cls(
            detector=detector,
            every_n_frames=inference.get("plate_every_n_frames", 1),
            only_confirmed=inference.get("plate_only_confirmed_tracks", True),
        )

    @property
    def tracks(self) -> dict[int, TrackPlateState]:
        return self._states

    def best(self, track_id: int) -> PlateDetection | None:
        state = self._states.get(track_id)
        return state.best if state else None

    def update(self, image: np.ndarray, vehicles: Iterable, frame_index: int | None = None) -> dict[int, PlateDetection]:
        """Search plates for this frame's vehicles if it is a scheduled frame.

        Returns the plates found in this frame ({} on skipped frames).
        """
        self._step += 1
        if (self._step - 1) % self.every_n_frames != 0:
            return {}
        candidates = [v for v in vehicles if not self.only_confirmed or getattr(v, "is_confirmed", True)]
        if not candidates:
            return {}
        plates = self.detector.detect_in_vehicles(image, candidates, frame_index)
        for track_id, plate in plates.items():
            state = self._states.setdefault(track_id, TrackPlateState())
            state.last = plate
            state.observations += 1
            if state.best is None or plate.quality > state.best.quality:
                state.best = plate
        return plates

    def forget(self, track_ids: Iterable[int]) -> list[TrackPlateState]:
        """Drop removed tracks; returns their final states (e.g. to save the best crop)."""
        return [state for tid in track_ids if (state := self._states.pop(tid, None)) is not None]

    def reset(self) -> None:
        self._states.clear()
        self._step = 0
