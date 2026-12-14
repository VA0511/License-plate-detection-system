"""Controlled synthetic damage for evaluation (FR-14, rule 4).

``degrade`` turns a clean photo into an "old" one with known damage: scratches
(with their exact mask), noise, blur, fading, a yellow/sepia cast or grayscale, and
JPEG compression. The same seed always produces the same image, so results can be
reproduced and compared across configurations. The scratch masks can also serve as
labels for training a damage-segmentation model (phase 2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class DegradeParams:
    scratches: int = 12
    noise_sigma: float = 8.0
    blur_sigma: float = 1.0
    fade: float = 0.35
    """0 = none, 1 = completely washed out."""
    yellow_cast: float = 0.3
    """0 = none, 1 = strong yellow/sepia tint."""
    grayscale: bool = False
    jpeg_quality: int = 70
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DegradedSample:
    image: np.ndarray
    clean: np.ndarray
    scratch_mask: np.ndarray
    params: DegradeParams
    scratch_strokes: list = field(default_factory=list)
    """One (points N x 2, mask thickness) per scratch: lets labels keep crossing scratches apart."""


def _draw_scratches(image: np.ndarray, count: int, rng: np.random.Generator
                    ) -> tuple[np.ndarray, np.ndarray, list]:
    height, width = image.shape[:2]
    out = image.copy()
    mask = np.zeros((height, width), np.uint8)
    strokes = []
    for _ in range(count):
        points = [(int(rng.integers(0, width)), int(rng.integers(0, height)))]
        segments = int(rng.integers(2, 6))
        angle = rng.uniform(0, np.pi)
        for _ in range(segments):
            angle += rng.normal(0, 0.25)  # slightly curved, like real scratches
            step = rng.uniform(0.04, 0.12) * max(height, width)
            x, y = points[-1]
            points.append((int(np.clip(x + np.cos(angle) * step, 0, width - 1)),
                           int(np.clip(y + np.sin(angle) * step, 0, height - 1))))
        thickness = int(rng.integers(1, 4))
        value = int(rng.choice([rng.integers(215, 256), rng.integers(0, 40)]))  # light or dark scratch
        polyline = np.array(points, np.int32)
        cv2.polylines(out, [polyline], False, (value, value, value), thickness, cv2.LINE_AA)
        cv2.polylines(mask, [polyline], False, 255, thickness + 2, cv2.LINE_8)  # mask covers the antialiased edge
        strokes.append((polyline, thickness + 2))
    return out, mask, strokes


def degrade(clean: np.ndarray, params: DegradeParams = DegradeParams()) -> DegradedSample:
    rng = np.random.default_rng(params.seed)
    image = clean.astype(np.float32)
    if params.grayscale:
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
        image = np.repeat(gray[..., None], 3, axis=2)
    if params.fade > 0:  # compress the tonal range towards light gray
        image = image * (1 - 0.6 * params.fade) + 255 * 0.5 * params.fade
    if params.yellow_cast > 0:
        tint = np.array([0.80, 0.95, 1.05], np.float32)  # BGR: less blue, a bit more red
        image = image * (1 + (tint - 1) * params.yellow_cast)
    if params.blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), params.blur_sigma)
    image = np.clip(image, 0, 255).astype(np.uint8)
    image, mask, strokes = _draw_scratches(image, params.scratches, rng)
    if params.noise_sigma > 0:
        noise = rng.normal(0, params.noise_sigma, image.shape[:2])[..., None]  # film grain: same in all channels
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if 0 < params.jpeg_quality < 100:
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(params.jpeg_quality)])
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return DegradedSample(image, clean.copy(), mask, params, strokes)
