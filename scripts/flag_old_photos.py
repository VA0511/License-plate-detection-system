"""List images of a dataset that look like genuinely old photos (grayscale or sepia).

Such photos must not be used as "clean" sources for synthetic damage (they are already
damaged, so the generated labels would be wrong), but they are valuable as real old
photos for the final evaluation. The script only writes a CSV for manual review; it
never moves or deletes files.

Example:
    python scripts/flag_old_photos.py data/processed/vn_faces_roboflow
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def classify(image: np.ndarray) -> tuple[str | None, float, float]:
    """Return ('grayscale' | 'sepia' | None, mean saturation, mean hue in degrees)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[..., 1].mean())
    hue = float(hsv[..., 0][hsv[..., 1] > 20].mean()) * 2 if np.any(hsv[..., 1] > 20) else 0.0
    b, g, r = (image[..., i].astype(np.int16) for i in range(3))
    if (np.abs(b - g).mean() + np.abs(g - r).mean()) / 2 < 4:
        return "grayscale", saturation, hue
    # Sepia/aged tint: weakly saturated and almost all colored pixels in the orange-brown range.
    hues = hsv[..., 0][hsv[..., 1] > 20].astype(np.float32) * 2
    if saturation < 70 and hues.size and np.mean((hues >= 15) & (hues <= 50)) > 0.85:
        return "sepia", saturation, hue
    return None, saturation, hue


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="Folder searched recursively for images")
    parser.add_argument("--output", type=Path, help="CSV path (default: <dataset>/old_photo_candidates.csv)")
    args = parser.parse_args()
    output = args.output or args.dataset / "old_photo_candidates.csv"

    rows = []
    for path in sorted(p for p in args.dataset.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable image: {path}", file=sys.stderr)
            continue
        kind, saturation, hue = classify(image)
        if kind:
            rows.append({"image": path.relative_to(args.dataset).as_posix(), "kind": kind,
                         "mean_saturation": round(saturation, 1), "mean_hue_deg": round(hue, 1)})
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "kind", "mean_saturation", "mean_hue_deg"])
        writer.writeheader()
        writer.writerows(rows)
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("grayscale", "sepia")}
    print(f"{len(rows)} candidates ({kinds}) written to {output}")


if __name__ == "__main__":
    main()
