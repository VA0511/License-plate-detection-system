"""Run the restoration steps in their fixed order (FR-10, rule 1 and 2).

Order: repair (scratches) -> denoise -> white balance -> contrast -> sharpen -> upscale.
Repairing first keeps the denoiser from smearing scratches into the photo; upscaling
last avoids enlarging noise. Each step returns a new image, kept for display and
evaluation, with its run time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from src.restoration import operations as ops

if TYPE_CHECKING:
    from src.restoration.damage_model import DamageModel

DETECTORS = ("model", "classical")


@dataclass(frozen=True)
class StepSpec:
    key: str
    title: str
    description: str
    defaults: dict


STEPS: list[StepSpec] = [
    StepSpec("repair", "Sửa vết xước", "Tìm vết xước/đường nứt/bụi và vá lại từ vùng xung quanh.",
             {"detector": "model", "conf": 0.25, "sensitivity": 0.5, "method": "telea", "radius": 3}),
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


def detect_damage(image: np.ndarray, params: dict, damage_model: "DamageModel | None" = None) -> tuple[np.ndarray, str]:
    """Mask of the pixels the repair step will fill, and the name of the detector that made it.

    params["detector"] == "model" uses the trained segmentation model (threshold params["conf"]);
    without a loaded model, or with "classical", the classical detector (params["sensitivity"]) runs.
    """
    detector = params.get("detector", "model")
    if detector not in DETECTORS:
        raise ValueError(f"Unknown damage detector: {detector!r} (expected one of {DETECTORS})")
    if detector == "model" and damage_model is not None:
        return damage_model.detect(image, params.get("conf")), damage_model.name
    return ops.detect_scratches(image, params["sensitivity"]), "classical"


def restore(image: np.ndarray, settings: dict, mask: np.ndarray | None = None, models_dir: str | Path | None = None,
            config_defaults: dict | None = None, progress: Callable[[str], None] | None = None,
            damage_model: "DamageModel | None" = None, mask_source: str = "given") -> RestorationResult:
    """Run the enabled steps.

    settings: {step_key: params or {}} for the steps to run (missing keys are skipped);
    mask: damage mask for the repair step (detected automatically when None, with
    damage_model if given and params["detector"] is "model", else the classical detector);
    mask_source: detector name stored with a given mask.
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
                used_mask, info["detector"] = detect_damage(current, params, damage_model)
            info["masked_ratio"] = round(float(np.count_nonzero(used_mask)) / used_mask.size, 5)
            output = ops.inpaint(current, used_mask, params["method"], int(params["radius"]))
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
