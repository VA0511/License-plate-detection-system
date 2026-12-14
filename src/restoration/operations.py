"""Restoration operations (phase 1: classical image processing, fast on CPU).

Every function takes a BGR ``uint8`` image and returns a new image; inputs are never
modified. Grayscale photos are kept as 3-channel BGR with equal channels.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


class ImageLoadError(ValueError):
    """Raised when the uploaded bytes are not a readable image."""


# ---------------------------------------------------------------------- loading


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image / 257.0).round().astype(np.uint8)
    array = image.astype(np.float32)
    span = float(array.max() - array.min()) or 1.0
    return ((array - array.min()) / span * 255).astype(np.uint8)


def load_image(data: bytes, max_side: int | None = 1600) -> tuple[np.ndarray, dict]:
    """Decode image bytes to BGR uint8 (EXIF rotation applied, alpha flattened on white, 16-bit scaled).

    Uses OpenCV rather than Pillow: Ultralytics patches ``PIL.Image.open`` so that an
    unreadable file triggers an attempt to pip-install a HEIF plugin, which a web app
    must not do on user uploads. Returns the image and info about the conversion.
    """
    buffer = np.frombuffer(data, np.uint8)
    raw = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED) if buffer.size else None
    if raw is None:
        raise ImageLoadError("Không đọc được ảnh: định dạng không hỗ trợ hoặc tệp bị hỏng.")
    channels = 1 if raw.ndim == 2 else raw.shape[2]
    mode = f"{channels}ch-{raw.dtype}"
    if channels == 4:  # flatten transparency on white (EXIF rotation is rare in PNG/WebP with alpha)
        bgra = _to_uint8(raw).astype(np.float32)
        alpha = bgra[..., 3:4] / 255.0
        image = (bgra[..., :3] * alpha + 255.0 * (1 - alpha)).round().astype(np.uint8)
    else:  # IMREAD_COLOR applies the EXIF orientation; ANYDEPTH keeps 16-bit for proper scaling
        image = _to_uint8(cv2.imdecode(buffer, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH))
    info = {"original_width": int(image.shape[1]), "original_height": int(image.shape[0]), "mode": mode,
            "resized": False}
    if max_side and max(image.shape[:2]) > max_side:
        scale = max_side / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        info["resized"] = True
    info.update(width=int(image.shape[1]), height=int(image.shape[0]))
    return image, info


def encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode image as PNG.")
    return buffer.tobytes()


def is_grayscale(image: np.ndarray, tolerance: float = 4.0) -> bool:
    """True when the three channels are (almost) equal, e.g. a black-and-white scan."""
    b, g, r = (image[..., i].astype(np.int16) for i in range(3))
    return float(np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))) / 2 < tolerance


# ---------------------------------------------------------------------- damage


def detect_scratches(image: np.ndarray, sensitivity: float = 0.5, min_length: int | None = None,
                     max_width: float = 6.0, window: int = 11, dilate: int = 1) -> np.ndarray:
    """Mask (uint8 0/255) of long, thin defects: scratches, cracks, hair lines.

    A median filter erases lines much thinner than its window, so the difference between
    the photo and its median-filtered copy keeps thin features while broad edges largely
    cancel. A component is kept only if it is long (``min_length``, by default 3.5% of the
    longer image side) and thin (mean width = area / length of its rotated bounding box
    <= ``max_width`` px). Higher sensitivity finds fainter scratches and more false alarms.

    Tuned on synthetic damage (6 samples): IoU 0.45, precision 0.74, recall 0.53, and 1.8%
    of pixels flagged on clean photos (the previous 7x7 window, length >= 12 version:
    IoU 0.29, recall 0.31, 4.7% flagged). Thin real details (wires, poles) are still found,
    which is why the dashboard shows the mask before repairing.
    """
    sensitivity = float(np.clip(sensitivity, 0.0, 1.0))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if min_length is None:
        min_length = max(20, int(round(0.035 * max(gray.shape))))
    difference = cv2.absdiff(gray, cv2.medianBlur(gray, int(window) | 1))
    # Thresholds from strict (60) down to the one for this sensitivity; the kept components of
    # every level are merged. A single low threshold would glue scratches to nearby texture,
    # making them too wide to keep, so higher sensitivity could find fewer scratches. The
    # union makes the result monotonic: raising the sensitivity only adds to the mask.
    lowest = 15 + (1.0 - sensitivity) * 45
    levels = [t for t in (60.0, 50.0, 40.0, 30.0, 20.0) if t > lowest] + [lowest]
    mask = np.zeros_like(gray)
    for threshold in levels:
        candidates = (difference > threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
        keep = np.zeros(count, dtype=bool)
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if max(w, h) < min_length:
                continue
            points = np.column_stack(np.nonzero(labels[y:y + h, x:x + w] == label)).astype(np.float32)
            length = max(cv2.minAreaRect(points)[1]) or 1.0
            keep[label] = area / length <= max_width
        mask[keep[labels]] = 255
    if dilate > 0 and mask.any():
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return mask


def inpaint(image: np.ndarray, mask: np.ndarray, method: str = "telea", radius: int = 3) -> np.ndarray:
    """Fill the masked pixels from their surroundings (Telea or Navier-Stokes)."""
    if mask is None or not np.any(mask):
        return image.copy()
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    return cv2.inpaint(image, (mask > 0).astype(np.uint8) * 255, int(radius), flag)


# ---------------------------------------------------------------------- tone, noise, detail


def denoise(image: np.ndarray, strength: float = 5.0, search_window: int = 11) -> np.ndarray:
    """Remove grain: non-local means on lightness, light blur on the color channels.

    ``strength`` ~3 (light) to ~15 (heavy). Measured on two synthetic old photos (~1 MP,
    CPU on battery): this took ~1.0 s per photo versus ~20 s for OpenCV's color NL-means
    with a 21 px search window, and it no longer erased fine detail in the texture-rich
    photo (SSIM +0.040 instead of -0.044) while keeping most of the gain on the other
    (+0.146 instead of +0.171). Grain lives mostly in lightness; color noise is smooth.
    """
    h = float(strength)
    window = int(search_window) | 1
    if is_grayscale(image):
        gray = cv2.fastNlMeansDenoising(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, h, 7, window)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    luma = cv2.fastNlMeansDenoising(ycrcb[..., 0], None, h, 7, window)
    chroma = [cv2.GaussianBlur(ycrcb[..., c], (0, 0), 1.5) for c in (1, 2)]
    return cv2.cvtColor(cv2.merge([luma, *chroma]), cv2.COLOR_YCrCb2BGR)


def white_balance(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Gray-world white balance, blended with the input by ``strength`` (0..1)."""
    if is_grayscale(image):
        return image.copy()
    pixels = image.reshape(-1, 3).astype(np.float32)
    means = pixels.mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-3)
    balanced = np.clip(image.astype(np.float32) * gains, 0, 255)
    strength = float(np.clip(strength, 0.0, 1.0))
    return (image.astype(np.float32) * (1 - strength) + balanced * strength).round().astype(np.uint8)


def restore_contrast(image: np.ndarray, clip_limit: float = 0.0, stretch: bool = True,
                     saturation: float = 1.0) -> np.ndarray:
    """Recover faded photos: stretch lightness (1st-99th percentile), optional CLAHE and saturation boost.

    CLAHE is off by default: on synthetic faded photos it lowered PSNR/SSIM against the
    original (it adds local contrast the photo never had and amplifies grain), while the
    global stretch alone improved them. It stays available for a stronger visual effect.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    if stretch:
        low, high = np.percentile(lightness, (1, 99))
        if high - low > 10:
            lightness = np.clip((lightness.astype(np.float32) - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    if clip_limit > 0:
        lightness = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(lightness)
    result = cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
    if saturation != 1.0 and not is_grayscale(image):
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * float(saturation), 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return result


def sharpen(image: np.ndarray, amount: float = 0.6, sigma: float = 1.2) -> np.ndarray:
    """Unsharp mask."""
    blurred = cv2.GaussianBlur(image, (0, 0), float(sigma))
    return cv2.addWeighted(image, 1.0 + float(amount), blurred, -float(amount), 0)


# ---------------------------------------------------------------------- resolution


def superres_model_path(models_dir: str | Path, factor: int) -> Path:
    return Path(models_dir) / f"FSRCNN_x{int(factor)}.pb"


def upscale(image: np.ndarray, factor: int = 2, models_dir: str | Path | None = None) -> tuple[np.ndarray, str]:
    """Upscale x2/x4 with the FSRCNN model when its file exists, else Lanczos. Returns (image, method used)."""
    factor = int(factor)
    if factor not in (2, 3, 4):
        raise ValueError("Upscale factor must be 2, 3 or 4.")
    if models_dir is not None and hasattr(cv2, "dnn_superres"):
        model = superres_model_path(models_dir, factor)
        if model.is_file():
            try:
                engine = cv2.dnn_superres.DnnSuperResImpl_create()
                engine.readModel(str(model))
                engine.setModel("fsrcnn", factor)
                return engine.upsample(image), f"FSRCNN x{factor}"
            except cv2.error as error:  # fall back rather than fail the whole restoration
                LOGGER.warning("FSRCNN failed (%s); using Lanczos.", error)
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_LANCZOS4), f"Lanczos x{factor}"
