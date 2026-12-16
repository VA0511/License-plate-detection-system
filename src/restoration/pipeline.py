"""Run the restoration steps in their fixed order (FR-10, rule 1 and 2).

Order: repair (scratches) -> denoise -> white balance -> contrast -> sharpen -> upscale.
Repairing first keeps the denoiser from smearing scratches into the photo; upscaling
last avoids enlarging noise. Each step returns a new image, kept for display and
evaluation, with its run time.

The repair step's "model" detector combines two trained models: the scratch U-Net of the
pretrained "Bringing Old Photos Back to Life" model (Microsoft; finds cracks, wavy "ripple"
lines, blotches) and our own YOLOv8-seg damage_seg_v2 (finds thin straight scratches and dust
the U-Net misses). The marked pixels are filled by inpainting (Telea / Navier-Stokes) or by the
Microsoft restoration network ("model", which re-renders the whole photo and is ~20x slower).
The "classical" detector finds scratches with a median filter.

Measured (evaluation script in the Git history) on 12 damaged photos with their clean originals
(6 OpenPhoto, 6 synthetic): share of the damage removed, U-Net alone 60%, damage_seg_v2 alone
59%, both 71%, classical 28%; inpainting and the network fill the same pixels about equally
well (60% vs 56% with the U-Net mask), inpainting in ~3 s instead of ~60 s per photo on CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from src.restoration import operations as ops

if TYPE_CHECKING:
    from src.restoration.damage_model import DamageModel
    from src.restoration.old_photo_model import OldPhotoRestorer

DETECTORS = ("model", "classical")
FILL_METHODS = ("telea", "ns", "model")
MODEL_NAME = "bringing_old_photos_v1"
UNET_GROW = 3    # px added around the U-Net mask (its mask hugs the scratch core)
YOLO_GROW = 2    # px added around the damage_seg_v2 mask


@dataclass(frozen=True)
class StepSpec:
    key: str
    title: str
    description: str
    defaults: dict


STEPS: list[StepSpec] = [
    StepSpec("repair", "Sửa vết xước", "Tìm vết xước/đường nứt/bụi và vá lại từ vùng xung quanh.",
             {"detector": "model", "conf": 0.3, "sensitivity": 0.5, "method": "telea", "radius": 5}),
    StepSpec("denoise", "Khử nhiễu", "Giảm nhiễu hạt (non-local means trên độ sáng, làm mịn kênh màu).",
             {"strength": 5.0}),
    StepSpec("white_balance", "Cân bằng trắng", "Sửa ám màu (vàng, xanh) theo giả định gray-world.",
             {"strength": 1.0}),
    StepSpec("contrast", "Khôi phục tương phản", "Kéo giãn dải sáng cho ảnh phai; tùy chọn tương phản cục bộ (CLAHE).",
             {"clip_limit": 0.0, "stretch": True, "saturation": 1.0}),
    StepSpec("sharpen", "Làm nét", "Tăng độ nét bằng unsharp mask.", {"amount": 0.5, "sigma": 1.2}),
    StepSpec("upscale", "Tăng độ phân giải", "Phóng to x2/x4 (FSRCNN nếu có mô hình, nếu không Lanczos).",
             {"factor": 2}),
]
STEP_ORDER = [step.key for step in STEPS]
STEPS_BY_KEY = {step.key: step for step in STEPS}


@dataclass
class StepResult:
    key: str
    image: np.ndarray
    milliseconds: float
    params: dict
    info: dict = field(default_factory=dict)


@dataclass
class RestorationResult:
    original: np.ndarray
    final: np.ndarray
    steps: list[StepResult]
    mask: np.ndarray | None = None

    @property
    def total_milliseconds(self) -> float:
        return sum(step.milliseconds for step in self.steps)

    def settings(self) -> dict:
        """{step: params} of the steps that ran, in order (what gets stored with a job)."""
        return {step.key: {**step.params, **step.info} for step in self.steps}


def merged_params(key: str, params: dict | None, config_defaults: dict | None = None) -> dict:
    return {**STEPS_BY_KEY[key].defaults, **((config_defaults or {}).get(key) or {}), **(params or {})}


def model_ready(old_photo_model: "OldPhotoRestorer | None") -> bool:
    return old_photo_model is not None and old_photo_model.settings.scratch_available


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0 or not mask.any():
        return mask
    size = 2 * pixels + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def detect_damage(image: np.ndarray, params: dict, old_photo_model: "OldPhotoRestorer | None" = None,
                  damage_model: "DamageModel | None" = None) -> tuple[np.ndarray, str]:
    """Mask of the damage the repair step will fix, and the name of the detector(s) that made it.

    params["detector"]: "model" = Microsoft's scratch U-Net (threshold params["conf"]) united with
    our damage_seg_v2 (its own threshold) when each is available; "classical" = median-filter
    detector (params["sensitivity"]), also used when neither model is available.
    """
    detector = params.get("detector", "model")
    if detector not in DETECTORS:
        raise ValueError(f"Unknown damage detector: {detector!r} (expected one of {DETECTORS})")
    if detector == "model" and (model_ready(old_photo_model) or damage_model is not None):
        mask, names = np.zeros(image.shape[:2], np.uint8), []
        if model_ready(old_photo_model):
            mask |= _grow(old_photo_model.detect_scratches(image, params.get("conf")), UNET_GROW)
            names.append(MODEL_NAME)
        if damage_model is not None:
            mask |= _grow(damage_model.detect(image), YOLO_GROW)
            names.append(damage_model.name)
        return mask, "+".join(names)
    return ops.detect_scratches(image, params["sensitivity"]), "classical"


def restore(image: np.ndarray, settings: dict, mask: np.ndarray | None = None, models_dir: str | Path | None = None,
            config_defaults: dict | None = None, progress: Callable[[str], None] | None = None,
            mask_source: str = "given", old_photo_model: "OldPhotoRestorer | None" = None,
            damage_model: "DamageModel | None" = None) -> RestorationResult:
    """Run the enabled steps.

    settings: {step_key: params or {}} for the steps to run (missing keys are skipped);
    mask: damage mask for the repair step (detected automatically when None, see detect_damage);
    mask_source: detector name stored with a given mask;
    old_photo_model, damage_model: trained models used by the repair step (detection, "model" fill).
    """
    unknown = set(settings) - set(STEP_ORDER)
    if unknown:
        raise ValueError(f"Unknown restoration steps: {sorted(unknown)}")
    current = image
    results: list[StepResult] = []
    used_mask = None
    for key in STEP_ORDER:
        if key not in settings:
            continue
        params = merged_params(key, settings[key], config_defaults)
        if progress is not None:
            progress(key)
        started = time.perf_counter()
        info: dict = {}
        if key == "repair":
            if mask is not None:
                used_mask, info["detector"] = mask, mask_source
            else:
                used_mask, info["detector"] = detect_damage(current, params, old_photo_model, damage_model)
            info["masked_ratio"] = round(float(np.count_nonzero(used_mask)) / used_mask.size, 5)
            method = params["method"]
            if method not in FILL_METHODS:
                raise ValueError(f"Unknown fill method: {method!r} (expected one of {FILL_METHODS})")
            if method == "model" and not model_ready(old_photo_model):
                method = "telea"
            if method == "model":
                output, _ = old_photo_model.restore(current, with_scratch=True, mask=used_mask, fill="full")
            else:
                output = ops.inpaint(current, used_mask, method, int(params["radius"]))
            info["fill"] = method
        elif key == "denoise":
            output = ops.denoise(current, params["strength"])
        elif key == "white_balance":
            output = ops.white_balance(current, params["strength"])
        elif key == "contrast":
            output = ops.restore_contrast(current, params["clip_limit"], bool(params["stretch"]), params["saturation"])
        elif key == "sharpen":
            output = ops.sharpen(current, params["amount"], params["sigma"])
        else:  # upscale
            output, method = ops.upscale(current, int(params["factor"]), models_dir)
            info["method"] = method
        results.append(StepResult(key, output, (time.perf_counter() - started) * 1000, params, info))
        current = output
    return RestorationResult(image, current, results, used_mask)
