"""Fetch a few (pristine, damaged) pairs from OpenPhoto Restore and add them to the project.

Dataset: joshuachin/openphoto-restore-dataset on Hugging Face (CC BY 4.0; see README_SOURCE.md
written into the output). Only the requested rows are fetched, through the Hugging Face
dataset-viewer rows API; the full 4.4 GB dataset is never downloaded. No masks are shipped,
so the damage mask is recovered from each pair (src/restoration/pair_masks.py).

Output (default data/processed/openphoto_restore/):
    train|valid/images/*.jpg   damaged photos (YOLO inputs)
    train|valid/labels/*.txt   polygons of class 0 `damage`
    pristine/*.jpg             clean originals (for PSNR/SSIM evaluation)
    masks/*.png                recovered masks (for checking and IoU evaluation)
    data.yaml, manifest.csv, README_SOURCE.md

The images must NOT be redistributed or committed: part of the damage comes from a film
overlay whose license forbids redistribution.

Example:
    python scripts/import_openphoto.py --count 40
"""

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.restoration.damage_dataset import yolo_seg_lines, zip_folder  # noqa: E402
from src.restoration.pair_masks import derive_damage_mask, polygons_without_holes  # noqa: E402

DATASET = "joshuachin/openphoto-restore-dataset"
ROWS_API = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "photo-restoration-research-script"

README = """# OpenPhoto Restore (small subset)

- Source: Joshua Chin, "OpenPhoto Restore Dataset", 2025,
  https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset (license: CC BY 4.0).
- Pristine photos: Unsplash (Unsplash License), mostly portraits and photos of people.
- Synthetic damage by the dataset author: cracks from SUT-Crack (CC BY 4.0, Sabouri and Sepidbar, 2023,
  doi:10.17632/gsbmknrhkv.6), tears, scratches and dust from an Enchanted Media film-damage overlay,
  sepia/fading, film grain.
- **Do not redistribute these images or commit them to Git**: the dataset card states that
  redistributing the Enchanted Media overlay assets is forbidden. Credit the dataset and the
  sources above in the report.
- Fetched by `scripts/import_openphoto.py`: split `{split}`, rows {first}-{last} ({rows} pairs);
  train/valid = {counts}.
- Damage masks are NOT part of the dataset: they are recovered from each pristine/damaged pair
  (`src/restoration/pair_masks.py`), so they are approximate labels. One class: `damage`.
"""


def http_get(url: str, attempts: int = 3) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def fetch_rows(split: str, offset: int, count: int) -> list[dict]:
    rows = []
    while len(rows) < count:
        query = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": split,
                                        "offset": offset + len(rows), "length": min(100, count - len(rows))})
        page = json.loads(http_get(f"{ROWS_API}?{query}"))["rows"]
        if not page:
            break
        rows.extend(item["row"] for item in page)
    return rows[:count]


def download_image(cell: dict) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(http_get(cell["src"]), np.uint8), cv2.IMREAD_COLOR)


def relabel(output: Path, sensitivity: float) -> None:
    """Re-derive masks/labels from the pristine and damaged images already on disk."""
    manifest_path = output / "manifest.csv"
    if not manifest_path.is_file():
        sys.exit(f"No import found at {output} (manifest.csv missing).")
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        name = Path(row["image"]).stem
        damaged = cv2.imread(str(output / row["image"]))
        pristine = cv2.imread(str(output / "pristine" / f"{name}.jpg"))
        mask, info = derive_damage_mask(pristine, damaged, sensitivity)
        cv2.imwrite(str(output / "masks" / f"{name}.png"), mask)
        lines = yolo_seg_lines(polygons_without_holes(mask), mask.shape[1], mask.shape[0])
        label = output / row["split"] / "labels" / f"{name}.txt"
        label.write_text("\n".join(lines), encoding="utf-8")
        row.update(polygons=len(lines), **info)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fractions = [float(r["damaged_fraction"]) for r in rows]
    print(f"Relabelled {len(rows)} pairs; damaged area median {np.median(fractions) * 100:.1f}% "
          f"(p90 {np.percentile(fractions, 90) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=40, help="Number of pairs to fetch")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--offset", type=int, default=0, help="First row of the split to fetch")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "processed" / "openphoto_restore")
    parser.add_argument("--valid", type=float, default=0.25, help="Fraction of pairs put in valid/")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--sensitivity", type=float, default=4.0, help="Mask threshold in noise sigmas")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--zip", action="store_true", help="Also write <output>.zip for uploading to Colab")
    parser.add_argument("--relabel", action="store_true",
                        help="Recompute masks and labels of an existing import (no download)")
    args = parser.parse_args()

    if args.relabel:
        relabel(args.output, args.sensitivity)
        if args.zip:
            print(f"Zip for Colab: {zip_folder(args.output)}")
        return
    if args.output.exists() and any(args.output.iterdir()):
        sys.exit(f"{args.output} is not empty; choose another --output or delete it first.")
    rows = fetch_rows(args.split, args.offset, args.count)
    print(f"Fetched metadata of {len(rows)} rows; downloading images...")
    rng = np.random.default_rng(args.seed)
    manifest, counts = [], {"train": 0, "valid": 0}
    for number, row in enumerate(rows):
        pristine, damaged = download_image(row["pristine_image"]), download_image(row["damaged_image"])
        if pristine is None or damaged is None:
            print(f"  row {args.offset + number}: could not decode, skipped")
            continue
        if max(pristine.shape[:2]) > args.max_side:
            scale = args.max_side / max(pristine.shape[:2])
            pristine = cv2.resize(pristine, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if damaged.shape[:2] != pristine.shape[:2]:
            damaged = cv2.resize(damaged, (pristine.shape[1], pristine.shape[0]), interpolation=cv2.INTER_AREA)
        mask, info = derive_damage_mask(pristine, damaged, args.sensitivity)
        split = "valid" if rng.random() < args.valid else "train"
        name = f"op_{args.split}_{args.offset + number:05d}"
        for folder in (f"{split}/images", f"{split}/labels", "pristine", "masks"):
            (args.output / folder).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output / split / "images" / f"{name}.jpg"), damaged, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(args.output / "pristine" / f"{name}.jpg"), pristine, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(args.output / "masks" / f"{name}.png"), mask)
        lines = yolo_seg_lines(polygons_without_holes(mask), mask.shape[1], mask.shape[0])
        (args.output / split / "labels" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split] += 1
        manifest.append({"image": f"{split}/images/{name}.jpg", "dataset_row": f"{args.split}:{args.offset + number}",
                         "split": split, "width": mask.shape[1], "height": mask.shape[0], "polygons": len(lines),
                         **info})
    if not manifest:
        sys.exit("No pairs imported.")
    (args.output / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\n\nnames:\n  0: damage\n", encoding="utf-8")
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.output / "README_SOURCE.md").write_text(README.format(
        split=args.split, first=args.offset, last=args.offset + len(rows) - 1, rows=len(manifest),
        counts=f"{counts['train']}/{counts['valid']}"), encoding="utf-8")
    fractions = [m["damaged_fraction"] for m in manifest]
    size_mb = sum(f.stat().st_size for f in args.output.rglob("*") if f.is_file()) / 1e6
    print(f"Done: {len(manifest)} pairs {counts}, {size_mb:.0f} MB on disk; damaged area per photo median "
          f"{np.median(fractions) * 100:.1f}% (p90 {np.percentile(fractions, 90) * 100:.1f}%) -> {args.output}")
    if args.zip:
        print(f"Zip for Colab: {zip_folder(args.output)}")


if __name__ == "__main__":
    main()
