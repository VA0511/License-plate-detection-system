"""Pretrained old-photo restoration models, the four stages of the original pipeline.

Only the learned models are used (MIT License, see LICENSE in this folder):
  - stage 1, scratch detection: U-Net that marks scratches/cracks;
  - stage 2, global restoration: VAE encoder (old photos) -> latent mapping -> VAE decoder (clean
    photos). Without scratches the "quality" mapping removes noise, blur and fading; with scratches
    the patch-attention mapping also fills the detected scratches from similar parts of the photo;
  - stage 3, face enhancement: faces found with dlib (frontal detector + 68-point landmarks) are
    aligned to 256 x 256 and restored by a SPADE generator (face_networks.py);
  - stage 4, blending: each restored face is colour-matched to the aligned face, warped back and
    blended into the restored photo with a feathered mask.

Weights come from scripts/download_old_photo_model.py (only the inference files are fetched
from the 2 GB release, stored as float16). Torch is imported lazily: without the weights the rest
of the restoration package works as before.

Two changes for CPU use: the photo is padded instead of resized to the network's size multiple, and photos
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
    "face": "face_enhancement_256.pth",       # stage 3 generator (Setting_9_epoch_100)
}
LANDMARK_FILE = "shape_predictor_68_face_landmarks.dat"  # dlib's 68-point landmark model (stage 3/4)
SCRATCH_KEYS = ("vae_a", "vae_b_scratch", "mapping_scratch", "detection")
QUALITY_KEYS = ("vae_a", "vae_b_quality", "mapping_quality")


@dataclass(frozen=True)
class OldPhotoSettings:
    weights_dir: Path
    max_side: int = 1024         # longer side the networks run at (CPU time/memory grow with the area)
    detection_threshold: float = 0.4  # original value
    mask_dilation: int = 3       # original value for the patch-attention model (3x3 kernel, iterations)
    detection_side: int = 256    # shorter side the scratch U-Net runs at (original: 256)
    face_size: int = 256         # aligned face size of the face model (original, non-HR)
    face_scale: float = 1.3      # target_face_scale of the original alignment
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
                   face_scale=float(config.get("face_scale", cls.face_scale)),
                   device=str(config.get("device", cls.device)), threads=int(config.get("threads", cls.threads)))

    def missing_files(self, with_scratch: bool = True) -> list[str]:
        """Files missing for the scratch model (detection + scratch restoration) or the no-scratch model."""
        needed = SCRATCH_KEYS if with_scratch else QUALITY_KEYS
        return [WEIGHT_FILES[k] for k in needed if not (self.weights_dir / WEIGHT_FILES[k]).is_file()]

    def missing_face_files(self) -> list[str]:
        """Files missing for face enhancement (stage 3/4): the face generator and dlib's landmarks."""
        names = [WEIGHT_FILES["face"], LANDMARK_FILE]
        return [name for name in names if not (self.weights_dir / name).is_file()]

    @property
    def face_available(self) -> bool:
        """Face enhancement needs its weights and the dlib package."""
        if self.missing_face_files():
            return False
        try:
            import dlib  # noqa: F401
        except ImportError:
            return False
        return True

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


def _pad_to(tensor, multiple: int, mode: str = "reflect"):
    import torch.nn.functional as F

    height, width = tensor.shape[-2:]
    pad_h, pad_w = (-height) % multiple, (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor
    if mode == "reflect" and (pad_h >= height or pad_w >= width):
        mode = "replicate"
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)


# ---------------------------------------------------------------------- stage 3/4 helpers (face alignment)

_FACE_POINTS = np.array([196.0, 226.0, 316.0, 226.0, 256.0, 286.0, 220.0, 360.4, 292.0, 360.4],
                        np.float32).reshape(5, 2)  # eyes, nose, mouth corners on a 512 template


def _five_points(landmarks) -> np.ndarray:
    """Eye centres, nose tip and mouth corners from dlib's 68 landmarks (original ``search``)."""
    point = lambda i: (landmarks.part(i).x, landmarks.part(i).y)  # noqa: E731
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = point(36), point(39), point(42), point(45)
    return np.array([[int((x1 + x2) / 2), int((y1 + y2) / 2)], [int((x3 + x4) / 2), int((y3 + y4) / 2)],
                     point(30), point(48), point(54)], np.float64)


def _alignment(landmark: np.ndarray, size: int, scale: float):
    """Similarity transform from the aligned face (size x size) to the photo (original
    ``compute_transformation_matrix``, normalize=False)."""
    from skimage.transform import SimilarityTransform

    standard = _FACE_POINTS / 256.0 - 1.0  # [-1, 1]
    target = (standard * scale + 1) / 2 * size
    affine = SimilarityTransform()
    affine.estimate(target, landmark)
    return affine


def _match_histograms(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-channel histogram matching of ``source`` onto ``reference`` (original ``match_histograms``)."""
    out = np.empty_like(source)
    for channel in range(source.shape[2]):
        src_cdf = np.cumsum(np.bincount(source[..., channel].ravel(), minlength=256)).astype(np.float64)
        ref_cdf = np.cumsum(np.bincount(reference[..., channel].ravel(), minlength=256)).astype(np.float64)
        src_cdf /= src_cdf[-1]
        ref_cdf /= ref_cdf[-1]
        lookup = np.clip(np.searchsorted(ref_cdf, src_cdf, side="left"), 0, 255).astype(np.uint8)
        out[..., channel] = lookup[source[..., channel]]
    return out


def _blur_blend(face: np.ndarray, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Original ``blur_blending_cv2``: eroded, blurred mask; float arrays 0..255 in, 0..255 out."""
    mask = cv2.erode(mask * 255.0, np.ones((9, 9), np.uint8), iterations=3)
    mask = cv2.GaussianBlur(mask, (25, 25), 0) / 255.0
    return np.clip(face * mask + (1 - mask) * image, 0, 255)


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
            elif key == "face":
                from src.restoration.old_photo_model.face_networks import SPADEGenerator

                net = SPADEGenerator(load_size=self.settings.face_size)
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
        threshold = self.settings.detection_threshold if threshold is None else float(threshold)
        return ((self.scratch_probability(image) >= threshold) * 255).astype(np.uint8)

    def scratch_probability(self, image: np.ndarray) -> np.ndarray:
        """float32 scratch probability (0..1) per pixel, the size of ``image``."""
        torch, F = self.torch, self.torch.nn.functional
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
        return F.interpolate(prob, (height, width), mode="nearest")[0, 0].cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------ stage 2: global restoration

    def restore(self, image: np.ndarray, with_scratch: bool = True, mask: np.ndarray | None = None,
                threshold: float | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Restored photo (same size as ``image``) and the scratch mask used (None without scratches).

        with_scratch: also detect (or use ``mask``) and fill scratches; needs the scratch files.
        The network re-renders the whole photo (stage 2); faces are enhanced by ``enhance_faces``.
        """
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
        return result, used_mask

    # ------------------------------------------------------------------ stage 3/4: faces

    def _face_tools(self):
        if "dlib" not in self._nets:
            import dlib

            self._nets["dlib"] = (dlib.get_frontal_face_detector(),
                                  dlib.shape_predictor(str(self.settings.weights_dir / LANDMARK_FILE)))
        return self._nets["dlib"]

    def enhance_faces(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        """Stages 3 and 4 on a restored photo: every face dlib finds is aligned, restored by the face
        generator, colour-matched and blended back. Returns the photo and the number of faces."""
        from skimage.transform import warp

        if not self.settings.face_available:
            raise FileNotFoundError(f"Face model files missing in {self.settings.weights_dir}: "
                                    f"{', '.join(self.settings.missing_face_files()) or 'dlib package'} "
                                    "(run scripts/download_old_photo_model.py)")
        torch = self.torch
        detector, predictor = self._face_tools()
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        faces = detector(rgb)
        if len(faces) == 0:
            return image.copy(), 0
        height, width = rgb.shape[:2]
        size = self.settings.face_size
        generator = self._load("face")
        blended = rgb.astype(np.float64)
        for face in faces:
            landmark = _five_points(predictor(rgb, face))
            affine = _alignment(landmark, size, self.settings.face_scale)
            aligned = warp(rgb, affine, output_shape=(size, size, 3), preserve_range=True)
            forward_mask = warp(np.ones_like(rgb), affine, output_shape=(size, size, 3), order=0, preserve_range=True)
            # stage 3: the original saves the aligned face as 8-bit PNG, reloads it and normalises to -1..1
            face_u8 = np.clip(aligned + 0.5, 0, 255).astype(np.uint8)
            tensor = torch.from_numpy(face_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            with torch.no_grad():
                out = generator(((tensor - 0.5) / 0.5).to(self.device))
            restored = ((out[0].clamp(-1, 1) + 1) / 2 * 255 + 0.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            # stage 4: histogram colour matching, warp back, feathered blending
            restored = _match_histograms(restored, aligned.astype(np.uint8))
            back = warp(restored, affine.inverse, output_shape=(height, width, 3), order=3, preserve_range=True)
            back_mask = warp(forward_mask, affine.inverse, output_shape=(height, width, 3), order=0,
                             preserve_range=True)
            blended = _blur_blend(back.astype(np.float32), blended.astype(np.float32),
                                  back_mask.astype(np.float32)).astype(np.float64)
        result = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR), len(faces)
