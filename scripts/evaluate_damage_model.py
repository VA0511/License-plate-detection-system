"""Compare damage detectors (trained models and the classical detector) on (damaged, mask) pairs.

Works on a folder made by scripts/import_openphoto.py: images in <split>/images, reference
masks in masks/. Reports, per detector:
  - mean and median IoU on photos that have damage,
  - share of the image wrongly flagged on photos without damage,
  - time per photo on this machine.
Only evaluate on photos the model was NOT trained on (e.g. a separate import with --offset),
otherwise the numbers are optimistic. Reference masks are recovered from the pairs, so they
are approximate.

Example:
    python scripts/evaluate_damage_model.py --dataset data/processed/openphoto_test \\
        --weights weights/restoration/damage_seg_v1.pt weights/restoration/damage_seg_v2.pt
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.restoration.metrics import mask_iou  # noqa: E402
from src.restoration.operations import detect_scratches  # noqa: E402


def model_detector(weights: Path, conf: float, imgsz: int):
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(image: np.ndarray) -> np.ndarray:
        result = model.predict(image, imgsz=imgsz, conf=conf, verbose=False, retina_masks=True)[0]
        mask = np.zeros(image.shape[:2], np.uint8)
        if result.masks is not None:
            mask[(result.masks.data.cpu().numpy() > 0.5).any(axis=0)] = 255
        return mask

    return detect


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "data" / "processed" / "openphoto_restore")
    parser.add_argument("--split", default="all", help="train, valid or all (all only for a held-out import)")
    parser.add_argument("--weights", type=Path, nargs="*", default=[], help="Trained models to compare")
    parser.add_argument("--no-classical", action="store_true", help="Skip the classical detector")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, help="Per-photo CSV (default: <dataset>/evaluation.csv)")
    args = parser.parse_args()

    with (args.dataset / "manifest.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if args.split == "all" or r["split"] == args.split]
    if not rows:
        sys.exit(f"No photos for split '{args.split}' in {args.dataset}")
    detectors = {} if args.no_classical else {"classical": lambda image: detect_scratches(image, 0.5)}
    for weights in args.weights:
        if not weights.is_file():
            sys.exit(f"Weights not found: {weights}")
        detectors[weights.stem] = model_detector(weights, args.conf, args.imgsz)

    records = []
    for row in rows:
        name = Path(row["image"]).stem
        image = cv2.imread(str(args.dataset / row["image"]))
        truth = cv2.imread(str(args.dataset / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        record = {"image": row["image"], "damaged_fraction": float(np.count_nonzero(truth)) / truth.size}
        for label, detect in detectors.items():
            started = time.perf_counter()
            mask = detect(image)
            record[f"{label}_ms"] = (time.perf_counter() - started) * 1000
            record[f"{label}_iou"] = mask_iou(mask, truth) if truth.any() else ""
            record[f"{label}_flagged"] = float(np.count_nonzero(mask)) / mask.size
        records.append(record)

    damaged = [r for r in records if r["damaged_fraction"] > 0]
    clean = [r for r in records if r["damaged_fraction"] == 0]
    print(f"{len(records)} photos ({len(damaged)} with damage, {len(clean)} without), split '{args.split}'\n")
    print(f"{'detector':24s} {'IoU mean':>9s} {'IoU median':>11s} {'flagged on clean':>17s} {'ms/photo':>9s}")
    for label in detectors:
        ious = [r[f"{label}_iou"] for r in damaged]
        flagged = [r[f"{label}_flagged"] for r in clean]
        print(f"{label:24s} {np.mean(ious) if ious else float('nan'):9.3f} {np.median(ious) if ious else float('nan'):11.3f} "
              f"{(np.mean(flagged) * 100 if flagged else float('nan')):16.2f}% {np.mean([r[f'{label}_ms'] for r in records]):9.0f}")
    output = args.output or args.dataset / "evaluation.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nPer-photo results: {output}")


if __name__ == "__main__":
    main()
