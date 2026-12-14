"""Generate the synthetic scratch-segmentation dataset (YOLOv8-seg) from clean photos.

Steps: collect images from the source folders -> skip photos that already look old
(grayscale/sepia: their real damage would be unlabelled) -> split train/valid/test by
group (person or source photo) -> damage every photo several times with random settings
-> write images, polygon labels, data.yaml, manifest.csv and README_SOURCE.md.
Optionally zips the result for Colab (paths stored with '/' so Linux unzip works).

Example:
    python scripts/make_damage_dataset.py --source data/processed/vn_faces_roboflow --zip
"""

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from flag_old_photos import IMAGE_EXTENSIONS, classify  # noqa: E402
from src.restoration.damage_dataset import (  # noqa: E402
    DEFAULT_GROUP_PATTERN, group_of, random_params, split_groups, stroke_label_lines)
from src.restoration.degrade import degrade  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, nargs="+", required=True, help="Folders of clean photos (searched recursively)")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "processed" / "damage_seg")
    parser.add_argument("--variants", type=int, default=3, help="Damaged versions per clean photo")
    parser.add_argument("--valid", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--max-side", type=int, default=1024, help="Shrink larger photos to this longer side")
    parser.add_argument("--group-pattern", default=DEFAULT_GROUP_PATTERN,
                        help="Regex on the file name; its first group is the split group (default: person name)")
    parser.add_argument("--keep-old-looking", action="store_true", help="Do not skip grayscale/sepia photos")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N photos (quick test)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--zip", action="store_true", help="Also write <output>.zip for uploading to Colab")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        sys.exit(f"{args.output} is not empty; choose another --output or delete it first.")
    photos = sorted({p for folder in args.source for p in folder.rglob("*")
                     if p.suffix.lower() in IMAGE_EXTENSIONS and "damage_seg" not in p.parts})
    if args.limit:
        photos = photos[:args.limit]
    if not photos:
        sys.exit("No images found in the source folders.")

    usable, skipped = [], []
    for path in photos:
        image = cv2.imread(str(path))
        if image is None:
            skipped.append((path, "unreadable"))
            continue
        kind = classify(image)[0]
        if kind and not args.keep_old_looking:
            skipped.append((path, f"looks old ({kind})"))
            continue
        usable.append(path)
    groups = {path: group_of(path, args.group_pattern) for path in usable}
    assignment = split_groups(list(groups.values()), args.valid, args.test, args.seed)

    rng = np.random.default_rng(args.seed)
    manifest, counts, total_labels = [], {"train": 0, "valid": 0, "test": 0}, 0
    for number, path in enumerate(usable):
        image = cv2.imread(str(path))
        if max(image.shape[:2]) > args.max_side:
            scale = args.max_side / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        split = assignment[groups[path]]
        for variant in range(args.variants):
            params = random_params(rng, seed=args.seed * 1_000_000 + number * 100 + variant)
            sample = degrade(image, params)
            name = f"{number:05d}_{variant}"
            image_dir, label_dir = args.output / split / "images", args.output / split / "labels"
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_dir / f"{name}.jpg"), sample.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = stroke_label_lines(sample.scratch_strokes, image.shape[1], image.shape[0])
            (label_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            counts[split] += 1
            total_labels += len(lines)
            manifest.append({"image": f"{split}/images/{name}.jpg", "source": path.as_posix(), "group": groups[path],
                             "split": split, "polygons": len(lines), "params": json.dumps(params.to_dict())})
        if (number + 1) % 100 == 0:
            print(f"  {number + 1}/{len(usable)} photos")

    (args.output / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n\nnames:\n  0: scratch\n", encoding="utf-8")
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "source", "group", "split", "polygons", "params"])
        writer.writeheader()
        writer.writerows(manifest)
    with (args.output / "skipped.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([("source", "reason"), *[(p.as_posix(), r) for p, r in skipped]])
    group_counts = {s: sum(1 for g in set(groups.values()) if assignment[g] == s) for s in counts}
    (args.output / "README_SOURCE.md").write_text(
        "# Synthetic scratch segmentation dataset\n\n"
        f"- Generated by `scripts/make_damage_dataset.py` (seed {args.seed}, {args.variants} variants per photo).\n"
        f"- Clean photo sources: {', '.join(f'`{s.as_posix()}`' for s in args.source)} "
        "(see each source's own README_SOURCE.md for origin and license).\n"
        f"- Photos used: {len(usable)}; skipped: {len(skipped)} (see skipped.csv).\n"
        f"- Split by group (`{args.group_pattern}`): groups train/valid/test = "
        f"{group_counts['train']}/{group_counts['valid']}/{group_counts['test']}; "
        f"images = {counts['train']}/{counts['valid']}/{counts['test']}.\n"
        "- One class: `scratch` (synthetic thin lines). Other damage types (creases, stains, tears) are not "
        "generated yet.\n- manifest.csv lists the source photo and damage parameters of every image.\n",
        encoding="utf-8")
    print(f"Done: {sum(counts.values())} images {counts}, {total_labels} scratch polygons, "
          f"{len(skipped)} photos skipped -> {args.output}")

    if args.zip:
        archive = args.output.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
            for file in sorted(args.output.rglob("*")):
                if file.is_file():
                    zf.write(file, file.relative_to(args.output.parent).as_posix())
        print(f"Zip for Colab: {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
