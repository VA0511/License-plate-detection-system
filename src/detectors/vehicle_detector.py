"""YOLO-based vehicle detection wrapper.

``VehicleDetector`` runs an Ultralytics YOLO model and returns plain ``Detection``
objects for the configured vehicle classes only (FR-03). ``track`` additionally
runs Ultralytics' built-in ByteTrack so each detection carries a Track ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One detected object in pixel coordinates (x1, y1, x2, y2)."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    def anchor(self, kind: str = "bottom_center") -> tuple[float, float]:
        """The point used for counting: 'bottom_center' (default) or 'center'."""
        if kind == "center":
            return self.center
        if kind == "bottom_center":
            return self.bottom_center
        raise ValueError(f"Unknown anchor '{kind}'. Use 'bottom_center' or 'center'.")


def resolve_device(value):
    """Translate a config device value into what Ultralytics expects (None = auto)."""
    if value is None or str(value).lower() == "auto":
        return None
    if str(value).lower() == "cpu":
        return "cpu"
    if str(value).isdigit():
        return int(value)
    return value


class VehicleDetector:
    """Detect (and optionally track) vehicles with a YOLO model."""

    def __init__(
        self,
        weights_path: str | Path,
        class_names: list[str],
        confidence: float = 0.35,
        iou: float = 0.45,
        image_size: int = 640,
        device=None,
    ) -> None:
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Vehicle model weights not found: {weights_path}\n"
                "Run: python scripts/prepare_vehicle_model.py  (copies the COCO-pretrained YOLOv8n there)."
            )
        from ultralytics import YOLO  # imported lazily so the module loads without the heavy dependency

        self.model = YOLO(str(weights_path))
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = resolve_device(device)

        model_names = {int(k): str(v) for k, v in self.model.names.items()}
        by_name = {name: class_id for class_id, name in model_names.items()}
        missing = [name for name in class_names if name not in by_name]
        if missing:
            raise ValueError(
                f"Classes {missing} are not in model {weights_path.name}. "
                f"Available classes: {sorted(by_name)}"
            )
        self.class_names = model_names
        self.class_ids = [by_name[name] for name in class_names]

    @classmethod
    def from_config(cls, config: dict, root_dir: str | Path) -> "VehicleDetector":
        """Build the detector from the full ``configs/config.yaml`` dictionary."""
        inference = config["inference"]
        weights = Path(config["paths"]["vehicle_model"])
        if not weights.is_absolute():
            weights = Path(root_dir) / weights
        return cls(
            weights_path=weights,
            class_names=list(inference["vehicle_classes"]),
            confidence=inference.get("vehicle_confidence", 0.35),
            iou=inference.get("vehicle_iou", 0.45),
            image_size=inference.get("image_size", 640),
            device=inference.get("device"),
        )

    # ------------------------------------------------------------------ inference

    def _common_args(self) -> dict:
        return {
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.image_size,
            "classes": self.class_ids,
            "device": self.device,
            "verbose": False,
        }

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect vehicles in one BGR image without tracking."""
        result = self.model.predict(image, **self._common_args())[0]
        return self._to_detections(result, with_ids=False)

    def track(self, image: np.ndarray, tracker_config: str | Path) -> list[Detection]:
        """Detect and track vehicles in the next frame of one stream.

        Tracker state persists between calls; call ``reset_tracker`` before a new
        stream. Detections that ByteTrack has not confirmed yet have no Track ID
        and are dropped.
        """
        result = self.model.track(image, persist=True, tracker=str(tracker_config), **self._common_args())[0]
        return [d for d in self._to_detections(result, with_ids=True) if d.track_id is not None]

    def reset_tracker(self) -> None:
        """Forget all tracks and restart Track IDs at 1 (call before a new stream)."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def _to_detections(self, result, with_ids: bool) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int) if with_ids and boxes.id is not None else None
        detections = []
        for i in range(len(xyxy)):
            class_id = int(class_ids[i])
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy[i]),
                    confidence=float(confidences[i]),
                    class_id=class_id,
                    class_name=self.class_names.get(class_id, str(class_id)),
                    track_id=int(track_ids[i]) if track_ids is not None else None,
                )
            )
        return detections
