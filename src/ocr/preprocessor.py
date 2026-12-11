"""Plate crop quality checks and one/two-line preparation (FR-06, rule 2 and 3).

* ``assess_crop`` rejects crops that are too small or too blurry to read, so OCR
  time is only spent on usable images.
* ``prepare_crop`` upscales small crops and adds a thin border, which helps the
  text detector find characters touching the crop edge.
* ``group_lines`` orders detected text boxes into rows, top to bottom and left
  to right inside a row; a two-line plate gives two rows.
* ``crop_text_region`` cuts one (possibly tilted) text box out as an upright image.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CropQuality:
    ok: bool
    width: int
    height: int
    sharpness: float
    """Variance of the Laplacian of the grayscale crop (higher = sharper)."""
    reason: str | None = None


def sharpness(image: np.ndarray) -> float:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_crop(crop: np.ndarray, minimum_width: int = 48, minimum_height: int = 16,
                blur_threshold: float = 40.0) -> CropQuality:
    if crop is None or crop.size == 0:
        return CropQuality(False, 0, 0, 0.0, "empty crop")
    height, width = crop.shape[:2]
    if width < minimum_width or height < minimum_height:
        return CropQuality(False, width, height, 0.0, f"too small ({width}x{height} < {minimum_width}x{minimum_height})")
    value = sharpness(crop)
    if value < blur_threshold:
        return CropQuality(False, width, height, value, f"too blurry (sharpness {value:.1f} < {blur_threshold})")
    return CropQuality(True, width, height, value)


def prepare_crop(crop: np.ndarray, minimum_height: int = 48, border: int = 4) -> np.ndarray:
    """Upscale small crops (keeping aspect ratio) and pad with replicated edges."""
    height = crop.shape[0]
    if height < minimum_height:
        scale = minimum_height / height
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if border > 0:
        crop = cv2.copyMakeBorder(crop, border, border, border, border, cv2.BORDER_REPLICATE)
    return crop


def group_lines(boxes: list[np.ndarray]) -> list[list[int]]:
    """Group text boxes (4x2 point arrays) into rows; returns box indices per row, top row first.

    Two boxes are in the same row when their vertical centers differ by less than
    half of the smaller box height.
    """
    if not boxes:
        return []
    info = []
    for index, box in enumerate(boxes):
        points = np.asarray(box, dtype=float).reshape(-1, 2)
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        info.append((index, (y_min + y_max) / 2.0, y_max - y_min, points[:, 0].min()))
    info.sort(key=lambda item: item[1])
    rows: list[list[tuple]] = []
    for item in info:
        if rows:
            last = rows[-1]
            row_center = sum(i[1] for i in last) / len(last)
            row_height = min(i[2] for i in last)
            if abs(item[1] - row_center) < 0.5 * min(row_height, item[2]):
                last.append(item)
                continue
        rows.append([item])
    return [[i[0] for i in sorted(row, key=lambda i: i[3])] for row in rows]


def crop_text_region(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Cut a quadrilateral text box out of ``image`` as an upright rectangle."""
    points = np.asarray(box, dtype=np.float32).reshape(4, 2)
    # Order: top-left, top-right, bottom-right, bottom-left.
    s = points.sum(axis=1)
    d = np.diff(points, axis=1).ravel()
    ordered = np.array([points[np.argmin(s)], points[np.argmin(d)], points[np.argmax(s)], points[np.argmax(d)]],
                       dtype=np.float32)
    width = int(max(np.linalg.norm(ordered[0] - ordered[1]), np.linalg.norm(ordered[3] - ordered[2])))
    height = int(max(np.linalg.norm(ordered[0] - ordered[3]), np.linalg.norm(ordered[1] - ordered[2])))
    width, height = max(width, 1), max(height, 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered, target)
    region = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE,
                                 flags=cv2.INTER_CUBIC)
    if height / width >= 1.5:  # vertical text box: rotate to horizontal
        region = np.rot90(region)
    return region
