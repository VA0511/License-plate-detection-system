"""Build a YOLOv8-seg dataset of synthetic scratches from clean photos (phase 2).

Every clean photo is damaged several times with random ``DegradeParams``; the scratch
mask that ``degrade`` returns becomes the segmentation label, so no hand labelling is
needed. Photos are split into train/valid/test by *group* (one person, one source photo)
before any damage is generated, so variants of the same photo or person never end up
in both training and test data.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from src.restoration.degrade import DegradeParams

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_GROUP_PATTERN = r"^(.*?)_\d{3,}"  # Roboflow face export: "Bui_Anh_Chung_000034_jpg.rf...." -> person


def old_look(image: np.ndarray) -> str | None:
    """'grayscale' or 'sepia' when a photo already looks old, else None.

    Such photos must not be damaged synthetically: their real damage would be unlabelled.
    """
    b, g, r = (image[..., i].astype(np.int16) for i in range(3))
    if (np.abs(b - g).mean() + np.abs(g - r).mean()) / 2 < 4:
        return "grayscale"
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored = hsv[..., 1] > 20
    hues = hsv[..., 0][colored].astype(np.float32) * 2
    # Sepia/aged tint: weakly saturated and almost all colored pixels in the orange-brown range.
    if float(hsv[..., 1].mean()) < 70 and hues.size and np.mean((hues >= 15) & (hues <= 50)) > 0.85:
        return "sepia"
    return None


def group_of(path: Path, pattern: str | None = DEFAULT_GROUP_PATTERN) -> str:
    """Grouping key used for the split: the regex's first group, else the file stem."""
    stem = path.name.split(".rf.")[0]
    if pattern:
        match = re.match(pattern, stem)
        if match:
            return match.group(1)
    return Path(stem).stem


def split_groups(groups: list[str], valid: float, test: float, seed: int) -> dict[str, str]:
    """Assign each group to train/valid/test with the given fractions (by group count)."""
    unique = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = int(round(len(unique) * test))
    n_valid = int(round(len(unique) * valid))
    assignment = {}
    for index, group in enumerate(unique):
        assignment[group] = "test" if index < n_test else "valid" if index < n_test + n_valid else "train"
    return assignment


def random_params(rng: np.random.Generator, seed: int, empty_probability: float = 0.1) -> DegradeParams:
    """Varied damage so the model sees light and heavy scratches on many kinds of photos.

    About ``empty_probability`` of the variants get no scratches at all (empty label), so
    the model also learns that aged-looking photos are not necessarily scratched.
    """
    scratches = 0 if rng.random() < empty_probability else int(rng.integers(2, 31))
    return DegradeParams(
        scratches=scratches,
        noise_sigma=float(rng.uniform(0, 15)),
        blur_sigma=float(rng.uniform(0, 2)),
        fade=float(rng.uniform(0, 0.6)),
        yellow_cast=float(rng.uniform(0, 0.8)),
        grayscale=bool(rng.random() < 0.3),
        jpeg_quality=int(rng.integers(50, 96)),
        seed=int(seed),
    )


def mask_to_polygons(mask: np.ndarray, min_area: float = 8.0, epsilon: float = 1.0) -> list[np.ndarray]:
    """Outer contours of the mask as polygons (N x 2 pixel coordinates), tiny specks dropped."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) >= 3:
            polygons.append(approx)
    return polygons


def yolo_seg_lines(polygons: list[np.ndarray], width: int, height: int, class_id: int = 0) -> list[str]:
    """YOLOv8-seg label lines: 'class x1 y1 x2 y2 ...' with coordinates normalized to 0..1."""
    lines = []
    for polygon in polygons:
        coords = np.clip(polygon.astype(np.float64) / [width, height], 0.0, 1.0).reshape(-1)
        lines.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in coords))
    return lines


def stroke_label_lines(strokes: list, width: int, height: int, class_id: int = 0) -> list[str]:
    """One polygon per scratch stroke (from ``DegradedSample.scratch_strokes``).

    Taking the outer contour of the combined mask instead would fill the area enclosed
    where several scratches cross (a closed triangle became a filled "scratch").
    """
    lines = []
    for points, thickness in strokes:
        mask = np.zeros((height, width), np.uint8)
        cv2.polylines(mask, [np.asarray(points, np.int32)], False, 255, int(thickness), cv2.LINE_8)
        lines.extend(yolo_seg_lines(mask_to_polygons(mask), width, height, class_id))
    return lines


def zip_folder(folder: Path) -> Path:
    """Zip a dataset folder for Colab, storing paths with '/' (Linux unzip needs that) under its name."""
    import zipfile

    archive = folder.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(folder.parent).as_posix())
    return archive


def polygons_to_mask(lines: list[str], width: int, height: int) -> np.ndarray:
    """Inverse of ``yolo_seg_lines`` (used to check labels)."""
    mask = np.zeros((height, width), np.uint8)
    for line in lines:
        values = np.array(line.split()[1:], dtype=np.float64).reshape(-1, 2) * [width, height]
        cv2.fillPoly(mask, [np.round(values).astype(np.int32)], 255)
    return mask
