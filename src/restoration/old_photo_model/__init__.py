"""Pretrained old-photo restoration of Microsoft's "Bringing Old Photos Back to Life" (stage 1 + 2).

Only the learned models are used (MIT License, see LICENSE in this folder):
  - scratch detection: U-Net that marks scratches/cracks (stage 1 of the original pipeline);
  - global restoration: VAE encoder (old photos) -> latent mapping -> VAE decoder (clean photos).
    Without scratches the "quality" mapping removes noise, blur and fading; with scratches the
    patch-attention mapping also fills the detected scratches from similar parts of the photo.
The face-enhancement stage (separate model plus dlib face detection) is not included.

Weights come from scripts/download_old_photo_model.py (only the inference files are fetched
from the 2 GB release, stored as float16). Torch is imported lazily: without the weights the rest
of the restoration package works as before.

Processing follows Global/detection.py and Global/test.py of the original repository; two changes
for CPU use: the photo is padded instead of resized to the network's size multiple, and photos
larger than ``max_side`` are processed at that size, then scaled back.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WEIGHT_FILES = {
    "vae_a": "VAE_A_quality.pth",            # encoder for old photos (shared by both mappings)
    "vae_b_quality": "VAE_B_quality.pth",    # decoder, no-scratch model
    "vae_b_scratch": "VAE_B_scratch.pth",    # decoder, scratch model
    "mapping_quality": "mapping_quality.pth",
    "mapping_scratch": "mapping_Patch_Attention.pth",
    "detection": "scratch_detection.pth",
}


@dataclass(frozen=True)
class OldPhotoSettings:
    weights_dir: Path
    max_side: int = 1024         # longer side the networks run at (CPU time/memory grow with the area)
    detection_threshold: float = 0.4  # original value
    mask_dilation: int = 3       # original value for the patch-attention model (3x3 kernel, iterations)
    detection_side: int = 256    # shorter side the scratch U-Net runs at (original: 256)
    fill: str = "full"           # full: whole network output (original); blend: output only on the damage
    device: str = "cpu"
    threads: int = 0             # torch CPU threads, 0 = torch default

    @classmethod
    def from_config(cls, config: dict | None, root_dir: Path) -> "OldPhotoSettings | None":
        if not config or not config.get("weights_dir"):
            return None
        folder = Path(config["weights_dir"])
        return cls(weights_dir=folder if folder.is_absolute() else root_dir / folder,
                   max_side=int(config.get("max_side", cls.max_side)),
                   detection_threshold=float(config.get("detection_threshold", cls.detection_threshold)),
                   mask_dilation=int(config.get("mask_dilation", cls.mask_dilation)),
                   detection_side=int(config.get("detection_side", cls.detection_side)),
                   fill=str(config.get("fill", cls.fill)),
                   device=str(config.get("device", cls.device)), threads=int(config.get("threads", cls.threads)))

    def missing_files(self, with_scratch: bool = True) -> list[str]:
        """Files missing for the scratch model (detection + scratch restoration) or the no-scratch model."""
        needed = ["vae_a", "vae_b_scratch", "mapping_scratch", "detection"] if with_scratch else \
            ["vae_a", "vae_b_quality", "mapping_quality"]
        return [WEIGHT_FILES[k] for k in needed if not (self.weights_dir / WEIGHT_FILES[k]).is_file()]

    @property
    def scratch_available(self) -> bool:
        """Scratch detection and restoration: what the dashboard's repair step uses."""
        return not self.missing_files(with_scratch=True)

    @property
    def quality_available(self) -> bool:
        """Optional model for photos without scratches (download with --with-quality)."""
        return not self.missing_files(with_scratch=False)

    @property
    def available(self) -> bool:
        return self.scratch_available or self.quality_available


def _match_colours(source: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Map each channel of ``source`` onto ``target``'s tones (quantile mapping on valid pixels)."""
    out = np.empty_like(source)
    for channel in range(source.shape[2]):
        src = np.sort(source[..., channel][valid])
        dst = np.sort(target[..., channel][valid])
        if src.size < 100:
            return source.copy()
        ranks = np.searchsorted(src, np.arange(256), side="left") / src.size
        lut = np.interp(np.clip(ranks, 0, 1), np.linspace(0, 1, dst.size), dst)
        out[..., channel] = np.clip(lut, 0, 255).astype(np.uint8)[source[..., channel]]
    return out


def blend_into(image: np.ndarray, restored: np.ndarray, mask: np.ndarray, grow: int = 2,
               feather: float = 1.5) -> np.ndarray:
    """Paste ``restored`` into ``image`` only where ``mask`` is set, colour-matched to ``image``.

    The networks change the whole photo (tones, fine texture, resolution when run smaller); this
    keeps every undamaged pixel and uses the network only to fill the damage.
    """
    damage = mask > 0
    if not damage.any():
        return image.copy()
    away = cv2.dilate(damage.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    matched = _match_colours(restored, image, away) if away.sum() > 1000 else restored
    area = cv2.dilate(damage.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                         (2 * grow + 1, 2 * grow + 1)))
    alpha = cv2.GaussianBlur(area.astype(np.float32), (0, 0), feather) if feather > 0 else area.astype(np.float32)
    alpha = np.maximum(alpha, damage.astype(np.float32))[..., None]
    return (image.astype(np.float32) * (1 - alpha) + matched.astype(np.float32) * alpha).round().astype(np.uint8)


def _pad_to(tensor, multiple: int, mode: str = "reflect"):
    import torch.nn.functional as F

    height, width = tensor.shape[-2:]
    pad_h, pad_w = (-height) % multiple, (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor
    if mode == "reflect" and (pad_h >= height or pad_w >= width):
        mode = "replicate"
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)


class OldPhotoRestorer:
    """Loads each network on first use and keeps it; all methods take and return BGR uint8 images."""

    def __init__(self, settings: OldPhotoSettings):
        if not settings.available:
            raise FileNotFoundError(f"Old-photo model files missing in {settings.weights_dir}: "
                                    f"{', '.join(settings.missing_files(True))} "
                                    f"(run scripts/download_old_photo_model.py)")
        import torch

        self.torch = torch
        self.settings = settings
        self.device = torch.device(settings.device)
        if settings.threads > 0:
            torch.set_num_threads(settings.threads)
        self._nets: dict = {}

    # ------------------------------------------------------------------ loading

    def _load(self, key: str):
        if key not in self._nets:
            from src.restoration.old_photo_model import networks

            if key == "detection":
                net = networks.UNet()
            elif key.startswith("vae"):
                net = networks.build_generator()
            else:
                net = networks.build_mapping(with_scratch=key == "mapping_scratch")
            path = self.settings.weights_dir / WEIGHT_FILES[key]
            state = self.torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() for k, v in state.items()})
            self._nets[key] = net.to(self.device).eval()
        return self._nets[key]

    # ------------------------------------------------------------------ helpers

    def _working_size(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        scale = min(1.0, self.settings.max_side / max(height, width))
        if scale >= 1.0:
            return image
        return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        return (tensor - 0.5) / 0.5  # Normalize((0.5,)*3, (0.5,)*3)

    @staticmethod
    def _to_image(tensor, height: int, width: int) -> np.ndarray:
        out = ((tensor[0, :, :height, :width] + 1.0) / 2.0).clamp(0, 1)
        # The original saves with torchvision's save_image(normalize=True): min-max over the image.
        low, high = float(out.min()), float(out.max())
        out = (out - low) / max(high - low, 1e-5)
        rgb = (out.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------ stage 1: scratch detection

    def detect_scratches(self, image: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """uint8 mask (255 = scratch) the size of ``image`` (not dilated)."""
        torch, F = self.torch, self.torch.nn.functional
        threshold = self.settings.detection_threshold if threshold is None else float(threshold)
        short = self.settings.detection_side
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        tensor = ((torch.from_numpy(gray)[None, None] - 0.5) / 0.5).to(self.device)
        height, width = gray.shape
        # The detector runs with the shorter side at `detection_side` px (original: 256), multiple of 16.
        if width < height:
            size = (int(round(height / width * short / 16) * 16), short)
        else:
            size = (short, int(round(width / height * short / 16) * 16))
        with torch.no_grad():
            prob = torch.sigmoid(self._load("detection")(F.interpolate(tensor, size, mode="bilinear")))
        prob = F.interpolate(prob, (height, width), mode="nearest")[0, 0].cpu().numpy()
        return ((prob >= threshold) * 255).astype(np.uint8)

    # ------------------------------------------------------------------ stage 2: global restoration

    def restore(self, image: np.ndarray, with_scratch: bool = True, mask: np.ndarray | None = None,
                threshold: float | None = None, fill: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Restored photo (same size as ``image``) and the scratch mask used (None without scratches).

        with_scratch: also detect (or use ``mask``) and fill scratches; needs the scratch files.
        fill (scratch mode): "full" returns the network's whole output, as the original code does;
        "blend" keeps the photo and uses the output only on the (dilated) scratches, colour-matched
        (measured equal to inpainting on the same mask). Default: settings.fill.
        """
        fill = self.settings.fill if fill is None else fill
        torch = self.torch
        if with_scratch and not self.settings.scratch_available:
            raise FileNotFoundError(f"Scratch model files missing: {', '.join(self.settings.missing_files(True))}")
        if not with_scratch and not self.settings.quality_available:
            raise FileNotFoundError(f"No-scratch model files missing: {', '.join(self.settings.missing_files(False))} "
                                    "(scripts/download_old_photo_model.py --with-quality)")
        original_h, original_w = image.shape[:2]
        work = self._working_size(image)
        height, width = work.shape[:2]
        used_mask = None
        with torch.no_grad():
            if with_scratch:
                if mask is None:
                    used_mask = self.detect_scratches(work, threshold)
                else:
                    used_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                dilated = used_mask
                if self.settings.mask_dilation > 0:
                    dilated = cv2.dilate(used_mask, np.ones((3, 3), np.uint8), iterations=self.settings.mask_dilation)
                holes = work.copy()
                holes[dilated > 0] = 255  # irregular_hole_synthesize: masked pixels become white
                x = _pad_to(self._to_tensor(holes), 32).to(self.device)  # patch attention needs /8 at 1/4 size
                mask_t = torch.from_numpy((dilated > 0).astype(np.float32))[None, None]
                mask_t = _pad_to(mask_t, 32, mode="constant").to(self.device)
                features = self._load("vae_a")(x, flow="enc")
                mapped = self._load("mapping_scratch").inference_forward(features, mask_t)
                out = self._load("vae_b_scratch")(mapped, flow="dec")
            else:
                x = _pad_to(self._to_tensor(work), 4).to(self.device)
                out = self._load("vae_b_quality")(self._load("mapping_quality")(self._load("vae_a")(x, flow="enc")),
                                                   flow="dec")
        result = self._to_image(out, height, width)
        if (height, width) != (original_h, original_w):
            result = cv2.resize(result, (original_w, original_h), interpolation=cv2.INTER_CUBIC)
            if used_mask is not None:
                used_mask = cv2.resize(used_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        if with_scratch and fill == "blend":
            scale = max(1.0, original_w / width)
            result = blend_into(image, result, used_mask, grow=int(round(self.settings.mask_dilation * scale)) + 1)
        return result, used_mask
