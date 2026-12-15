"""Damage masks from (pristine, damaged) photo pairs, e.g. the OpenPhoto Restore dataset.

Such datasets ship the clean original and the damaged copy but no mask. The damage
mixes *global* changes (sepia/grayscale, fading, brightness) with *local* defects
(cracks, tears, scratches, dust) and film grain. Only the local defects are wanted:

1. compare lightness only (sepia and colour shifts disappear);
2. fit the global tone change damaged ~= a * pristine + b by least squares and remove it
   (fading and brightness changes disappear);
3. smooth the residual a little (film grain is fine and random; defects are coherent);
4. keep residuals far above the image's own noise level (robust MAD estimate), clean up
   with morphology and drop specks.
"""

from __future__ import annotations

import cv2
import numpy as np


def derive_damage_mask(pristine: np.ndarray, damaged: np.ndarray, sensitivity: float = 4.0,
                       min_threshold: float = 18.0, min_area: int = 30) -> tuple[np.ndarray, dict]:
    """Mask (uint8 0/255) of local damage and diagnostics (tone fit, threshold, damaged fraction)."""
    if pristine.shape[:2] != damaged.shape[:2]:
        damaged = cv2.resize(damaged, (pristine.shape[1], pristine.shape[0]), interpolation=cv2.INTER_AREA)
    clean = cv2.cvtColor(pristine, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dirty = cv2.cvtColor(damaged, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Global tone change as a lookup table: for every clean grey level, the median damaged
    # level (robust to the few damaged pixels). Aging effects (sepia, highlight compression)
    # are non-linear: a straight-line fit left bright regions (a white feather) as "damage",
    # and a cubic polynomial was numerically unstable.
    sample = np.random.default_rng(0).choice(clean.size, size=min(clean.size, 300_000), replace=False)
    levels, targets = clean.ravel()[sample].astype(np.uint8), dirty.ravel()[sample]
    lut = np.full(256, np.nan, np.float32)
    for level in np.unique(levels):
        lut[level] = np.median(targets[levels == level])
    known = ~np.isnan(lut)
    lut = np.interp(np.arange(256), np.flatnonzero(known), lut[known]).astype(np.float32)
    lut = np.convolve(np.pad(lut, 4, mode="edge"), np.ones(9) / 9, mode="valid").astype(np.float32)
    a, b = np.polyfit(clean.ravel()[sample], targets, 1)  # reported only (overall gain/offset)
    residual = dirty - lut[clean.astype(np.uint8)]
    # Remove what is left of very smooth tone differences; tears up to ~100 px wide survive.
    residual = residual - cv2.GaussianBlur(residual, (0, 0), 60)
    residual = cv2.GaussianBlur(residual, (0, 0), 1.2)

    deviation = np.abs(residual - np.median(residual))
    noise = 1.4826 * float(np.median(deviation))  # robust sigma of the grain
    threshold = max(min_threshold, sensitivity * noise)
    mask = (deviation > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[labels].astype(np.uint8) * 255
    info = {"tone_gain": round(float(a), 3), "tone_offset": round(float(b), 2), "noise": round(noise, 2),
            "threshold": round(threshold, 2), "damaged_fraction": round(float(np.count_nonzero(mask)) / mask.size, 4)}
    return mask, info


def polygons_without_holes(mask: np.ndarray, cell: int = 48, min_area: float = 8.0,
                           epsilon: float = 1.0) -> list[np.ndarray]:
    """Polygons covering the mask, safe for YOLO-seg (which cannot represent holes).

    A crack network that closes a loop has an outer contour enclosing undamaged photo;
    filling it would label that area as damage. Cutting the mask into ``cell`` x ``cell``
    tiles breaks loops larger than a tile, and tiles whose contour has holes are cut
    again into quarters until no hole remains (or the tile is tiny).
    """
    polygons: list[np.ndarray] = []

    def add_tile(x: int, y: int, size: int) -> None:
        tile = mask[y:y + size, x:x + size]
        if not np.any(tile):
            return
        contours, hierarchy = cv2.findContours((tile > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = hierarchy is not None and np.any(hierarchy[0][:, 3] >= 0)
        if has_hole and size > 6:
            half = (size + 1) // 2
            for dy in (0, half):
                for dx in (0, half):
                    add_tile(x + dx, y + dy, half)
            return
        for index, contour in enumerate(contours):
            if hierarchy is not None and hierarchy[0][index][3] >= 0:
                continue  # a hole contour (only possible in tiny tiles): skip
            if cv2.contourArea(contour) < min_area:
                continue
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(approx) >= 3:
                polygons.append(approx + [x, y])

    for y in range(0, mask.shape[0], cell):
        for x in range(0, mask.shape[1], cell):
            add_tile(x, y, cell)
    return polygons
