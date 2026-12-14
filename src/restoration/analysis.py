"""Image analysis and step suggestions (FR-02, FR-03).

Each measurement is computed on a copy resized to ``ANALYSIS_SIDE`` px on its long
side, so thresholds mean the same thing for small scans and large photos. Every
suggestion is tied to one measurement and one configurable threshold (rule 3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from src.restoration.operations import detect_scratches, is_grayscale

ANALYSIS_SIDE = 1024

DEFAULT_THRESHOLDS = {
    "blur_sharpness": 120.0,     # Laplacian variance below this -> blurry -> sharpen
    # Estimated grain above this -> denoise (clean photos measured 0.3-1.1, light grain >= 2.8;
    # see estimate_noise). Re-tune on a separate image set.
    "noise_sigma": 2.0,
    "faded_range": 190.0,        # lightness range (p1..p99) below this -> faded -> contrast
    "low_contrast_std": 45.0,    # lightness std below this -> low contrast -> contrast
    "color_cast": 7.0,           # mean a*/b* offset above this -> color cast -> white balance
    # The classical scratch detector also marks thin real details (poles, wires, edges): on
    # clean photos it still flags ~1.8% of pixels, about as much as real scratches cover.
    # Its ratio cannot tell damaged from clean photos, so repair is not suggested
    # automatically (None). Set a value once a trained damage model (phase 2) is reliable.
    "scratch_ratio": None,
    "low_resolution_side": 900,  # long side below this -> upscale
}


@dataclass
class Suggestion:
    step: str
    reason: str


@dataclass
class ImageAnalysis:
    width: int
    height: int
    grayscale: bool
    sharpness: float
    noise_sigma: float
    lightness_std: float
    lightness_range: float
    color_cast: float
    scratch_ratio: float
    suggestions: list[Suggestion] = field(default_factory=list)

    @property
    def suggested_steps(self) -> set[str]:
        return {s.step for s in self.suggestions}

    def to_dict(self) -> dict:
        data = asdict(self)
        data["suggestions"] = [asdict(s) for s in self.suggestions]
        return data


def laplacian_sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_noise(gray: np.ndarray, block: int = 8, percentile: float = 10.0) -> float:
    """Grain/noise level measured in the flattest parts of the photo.

    High-pass residual (photo minus a Gaussian blur), standard deviation per 8x8 block,
    then the 10th percentile over blocks: flat areas (sky, walls) dominate the low
    percentiles, so texture and edges are not mistaken for noise. Use it on the
    full-resolution photo: downscaling averages grain away.

    Two estimators were tried first and rejected because texture-rich clean photos read
    as noisier than grainy ones: Immerkaer's Laplacian method (clean 4.15 vs damaged 2.5)
    and the wavelet MAD estimate (clean 2.22, damaged 2.22-2.97). This one measured
    clean 0.3-1.1, grain sigma 4 after JPEG 2.8-3.4, sigma 8 after JPEG 3.9-4.7.
    """
    gray = gray.astype(np.float32)
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    height, width = (gray.shape[0] // block) * block, (gray.shape[1] // block) * block
    if height == 0 or width == 0:
        return 0.0
    blocks = residual[:height, :width].reshape(height // block, block, width // block, block).std(axis=(1, 3))
    return float(np.percentile(blocks, percentile))


def analyze_image(image: np.ndarray, thresholds: dict | None = None, scratch_sensitivity: float = 0.5
                  ) -> ImageAnalysis:
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    height, width = image.shape[:2]
    scale = min(1.0, ANALYSIS_SIDE / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0]
    low, high = np.percentile(lightness, (1, 99))
    grayscale = is_grayscale(small)
    cast = 0.0 if grayscale else float(np.hypot(lab[..., 1].mean() - 128, lab[..., 2].mean() - 128))
    scratch_ratio = float(np.count_nonzero(detect_scratches(small, scratch_sensitivity)) / gray.size)

    full_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # noise is measured at full resolution
    result = ImageAnalysis(
        width=int(width), height=int(height), grayscale=grayscale,
        sharpness=round(laplacian_sharpness(gray), 1), noise_sigma=round(estimate_noise(full_gray), 2),
        lightness_std=round(float(lightness.std()), 1), lightness_range=round(float(high - low), 1),
        color_cast=round(cast, 1), scratch_ratio=round(scratch_ratio, 5),
    )
    if limits["scratch_ratio"] is not None and result.scratch_ratio > limits["scratch_ratio"]:
        result.suggestions.append(Suggestion("repair", f"Phát hiện vết xước/đường nứt chiếm "
                                                       f"{result.scratch_ratio * 100:.2f}% ảnh"))
    if result.noise_sigma > limits["noise_sigma"]:
        result.suggestions.append(Suggestion("denoise", f"Mức nhiễu ước lượng {result.noise_sigma:.1f} "
                                                        f"(> {limits['noise_sigma']})"))
    if result.color_cast > limits["color_cast"]:
        result.suggestions.append(Suggestion("white_balance", f"Ảnh bị lệch màu {result.color_cast:.1f} "
                                                              f"(> {limits['color_cast']})"))
    if result.lightness_range < limits["faded_range"] or result.lightness_std < limits["low_contrast_std"]:
        result.suggestions.append(Suggestion("contrast", f"Ảnh phai/tương phản thấp: dải sáng "
                                                         f"{result.lightness_range:.0f}, độ lệch {result.lightness_std:.0f}"))
    if result.sharpness < limits["blur_sharpness"]:
        result.suggestions.append(Suggestion("sharpen", f"Ảnh mờ: độ nét {result.sharpness:.0f} "
                                                        f"(< {limits['blur_sharpness']:.0f})"))
    if max(width, height) < limits["low_resolution_side"]:
        result.suggestions.append(Suggestion("upscale", f"Độ phân giải thấp: cạnh dài {max(width, height)} px"))
    return result
