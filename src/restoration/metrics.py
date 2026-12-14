"""Quality metrics against a known clean image (FR-14)."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _match_size(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Upscaled results are resized back to the reference size before comparing."""
    if image.shape[:2] == reference.shape[:2]:
        return image
    return cv2.resize(image, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA)


def psnr(image: np.ndarray, reference: np.ndarray) -> float:
    value = peak_signal_noise_ratio(reference, _match_size(image, reference), data_range=255)
    return float(min(value, 100.0))  # identical images give inf; cap for storage and display


def ssim(image: np.ndarray, reference: np.ndarray) -> float:
    return float(structural_similarity(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY),
                                       cv2.cvtColor(_match_size(image, reference), cv2.COLOR_BGR2GRAY),
                                       data_range=255))


def mask_iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    predicted, truth = predicted > 0, truth > 0
    union = np.logical_or(predicted, truth).sum()
    return float(np.logical_and(predicted, truth).sum() / union) if union else 1.0


def compare(degraded: np.ndarray, restored: np.ndarray, clean: np.ndarray) -> dict:
    """PSNR/SSIM of the damaged and the restored image against the clean one, and the gain."""
    before = {"psnr": psnr(degraded, clean), "ssim": ssim(degraded, clean)}
    after = {"psnr": psnr(restored, clean), "ssim": ssim(restored, clean)}
    return {
        "psnr_before": round(before["psnr"], 2), "psnr_after": round(after["psnr"], 2),
        "psnr_gain": round(after["psnr"] - before["psnr"], 2),
        "ssim_before": round(before["ssim"], 4), "ssim_after": round(after["ssim"], 4),
        "ssim_gain": round(after["ssim"] - before["ssim"], 4),
    }
