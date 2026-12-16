"""Trained damage detector (YOLOv8-seg) for the repair step.

The model was trained by scripts/train_damage_seg.py on synthetic scratches plus real
OpenPhoto pairs. On held-out real photos it beat the classical detector (IoU 0.153 vs 0.137)
and flagged about 10x fewer pixels on undamaged photos (0.05% vs 0.48%).

Ultralytics is imported lazily so the rest of the restoration package works without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorSettings:
    weights: Path
    conf: float = 0.1  # held-out real photos: IoU 0.326 at 0.1 vs 0.153 at 0.25; clean photos flagged 0.19% vs 0.05%
    imgsz: int = 640
    # Old photos can hold hundreds of dust specks/crack pieces; Ultralytics' default of 300 would drop some.
    max_det: int = 1000
    dilate: int = 1  # grow the mask a little so inpainting also covers the soft edge of a scratch
    device: str = "cpu"

    @classmethod
    def from_config(cls, config: dict | None, root_dir: Path) -> "DetectorSettings | None":
        """restoration.damage_detector section -> settings, or None when the section is missing."""
        if not config or not config.get("weights"):
            return None
        weights = Path(config["weights"])
        return cls(
            weights=weights if weights.is_absolute() else root_dir / weights,
            conf=float(config.get("conf", cls.conf)),
            imgsz=int(config.get("imgsz", cls.imgsz)),
            max_det=int(config.get("max_det", cls.max_det)),
            dilate=int(config.get("dilate", cls.dilate)),
            device=str(config.get("device", cls.device)),
        )

    @property
    def available(self) -> bool:
        return self.weights.is_file()


class DamageModel:
    """Loads the weights once; detect() returns a uint8 mask (255 = damage) the size of the image."""

    def __init__(self, settings: DetectorSettings):
        if not settings.available:
            raise FileNotFoundError(f"Damage model not found: {settings.weights}")
        from ultralytics import YOLO

        self.settings = settings
        self.name = settings.weights.stem
        self._model = YOLO(str(settings.weights))

    def detect(self, image: np.ndarray, conf: float | None = None) -> np.ndarray:
        s = self.settings
        result = self._model.predict(image, imgsz=s.imgsz, conf=s.conf if conf is None else float(conf),
                                     max_det=s.max_det, device=s.device, retina_masks=True, verbose=False)[0]
        mask = np.zeros(image.shape[:2], np.uint8)
        if result.masks is not None:
            data = result.masks.data.cpu().numpy() > 0.5
            if data.shape[1:] != mask.shape:  # retina_masks should match already; be safe
                data = np.stack([cv2.resize(m.astype(np.uint8), (mask.shape[1], mask.shape[0]),
                                            interpolation=cv2.INTER_NEAREST) > 0 for m in data])
            mask[data.any(axis=0)] = 255
        if s.dilate > 0 and mask.any():
            size = 2 * s.dilate + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        return mask
