"""Run the restoration steps in their fixed order (FR-10, rule 1 and 2).

Order: repair (scratches) -> denoise -> white balance -> contrast -> sharpen -> upscale.
Repairing first keeps the denoiser from smearing scratches into the photo; upscaling
last avoids enlarging noise. Each step returns a new image, kept for display and
evaluation, with its run time.

The repair step runs the pretrained old-photo restoration model (src/restoration/old_photo_model)
as its original pipeline does: (1) the scratch U-Net marks the damage, (2) the restoration network
re-renders the whole photo with the marked scratches filled, (3) faces are found (dlib), aligned and
restored by the face network, (4) the restored faces are blended back into the photo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from src.restoration import operations as ops

if TYPE_CHECKING:
    from src.restoration.old_photo_model import OldPhotoRestorer

MODEL_NAME = "scratch_unet_v1"


@dataclass(frozen=True)
class StepSpec:
    key: str
    title: str
    description: str
    defaults: dict


STEPS: list[StepSpec] = [
    StepSpec("repair", "Sửa vết xước", "Tìm vết xước, phục chế toàn ảnh và phục hồi khuôn mặt bằng mô hình đã huấn luyện.",
             {"conf": 0.3, "faces": True}),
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


class ModelMissingError(RuntimeError):
    """The repair step needs the pretrained model's weights (scripts/download_old_photo_model.py)."""


def detect_damage(image: np.ndarray, params: dict, old_photo_model: "OldPhotoRestorer | None") -> tuple[np.ndarray, str]:
    """Stage 1: scratch mask (uint8, 255 = scratch) of the U-Net at threshold params["conf"], and its name."""
    if not model_ready(old_photo_model):
        raise ModelMissingError("Scratch model files missing (run scripts/download_old_photo_model.py)")
    return old_photo_model.detect_scratches(image, params.get("conf")), MODEL_NAME


def restore(image: np.ndarray, settings: dict, mask: np.ndarray | None = None, models_dir: str | Path | None = None,
            config_defaults: dict | None = None, progress: Callable[[str], None] | None = None,
            mask_source: str = "given", old_photo_model: "OldPhotoRestorer | None" = None) -> RestorationResult:
    """Run the enabled steps.

    settings: {step_key: params or {}} for the steps to run (missing keys are skipped);
    mask: scratch mask for the repair step (detected by the U-Net when None, see detect_damage);
    mask_source: detector name stored with a given mask;
    old_photo_model: the pretrained model the repair step runs (stages 1-4).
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
                if not model_ready(old_photo_model):
                    raise ModelMissingError("Scratch model files missing (run scripts/download_old_photo_model.py)")
                used_mask, info["detector"] = mask, mask_source
            else:
                used_mask, info["detector"] = detect_damage(current, params, old_photo_model)
            info["masked_ratio"] = round(float(np.count_nonzero(used_mask)) / used_mask.size, 5)
            output, _ = old_photo_model.restore(current, with_scratch=True, mask=used_mask)  # stage 2
            use_faces = bool(params.get("faces", True)) and old_photo_model.settings.face_available
            info["faces"] = 0
            if use_faces:  # stages 3-4
                output, info["faces"] = old_photo_model.enhance_faces(output)
            info["face_enhancement"] = use_faces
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
