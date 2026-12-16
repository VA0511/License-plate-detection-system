"""Train the damage segmentation model (YOLOv8-seg).

Reads defaults from the restoration.damage_model section of configs/config.yaml, trains,
then copies best.pt to --output-weights (default: the configured weights path). Run it
on Colab with a GPU (see README).

Examples:
    # first model, synthetic scratches only
    python scripts/train_damage_seg.py --device 0 --batch 16 --epochs 80

    # continue from the current model on synthetic + OpenPhoto, OpenPhoto repeated 20x, gentler learning rate
    # (damage_seg_v2 was made this way from the first model)
    python scripts/train_damage_seg.py --device 0 --batch 16 --epochs 40 --lr0 0.002 \\
        --model weights/restoration/damage_seg_v2.pt \\
        --data data/processed/damage_seg/data.yaml data/processed/openphoto_restore/data.yaml --repeat 1 20 \\
        --name damage_seg_v3 --output-weights weights/restoration/damage_seg_v3.pt
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_device(value):
    if value is None or str(value).lower() == "auto":
        return None
    if str(value).lower() == "cpu":
        return "cpu"
    if str(value).isdigit():
        return int(value)
    return value


def resolve_dataset_yaml(dataset_yaml: Path, output_dir: Path) -> Path:
    """Write a copy of the dataset YAML whose 'path' is absolute.

    Ultralytics resolves a relative 'path' (e.g. 'path: .') against the current working
    directory, not the YAML's folder, so training would fail unless launched from inside
    the dataset folder.
    """
    with dataset_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    root = Path(data.get("path") or ".")
    if not root.is_absolute():
        root = dataset_yaml.parent / root
    data["path"] = str(root.resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = output_dir / f"{dataset_yaml.parent.name}_data.yaml"
    with resolved.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
    return resolved


def combine_datasets(dataset_yamls: list[Path], output_dir: Path, repeats: list[int] | None = None) -> Path:
    """One data YAML training on several datasets: absolute train/val lists, names from the first.

    ``repeats[i]`` lists dataset i's training folder that many times, so a small dataset
    (e.g. 32 OpenPhoto pairs next to ~2000 synthetic images) is seen often enough.
    Validation folders are never repeated.
    """
    repeats = repeats or [1] * len(dataset_yamls)
    if len(repeats) != len(dataset_yamls) or min(repeats) < 1:
        sys.exit("--repeat needs one positive number per --data file.")
    if len(dataset_yamls) == 1 and repeats[0] == 1:
        return resolve_dataset_yaml(dataset_yamls[0], output_dir)
    train, val, names = [], [], None
    for path, repeat in zip(dataset_yamls, repeats):
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        root = Path(data.get("path") or ".")
        root = (path.parent / root if not root.is_absolute() else root).resolve()
        for key, target, times in (("train", train, repeat), ("val", val, 1)):
            entries = data.get(key) or []
            for entry in entries if isinstance(entries, list) else [entries]:
                target.extend([str((root / entry).resolve())] * times)
        if names is None:
            names = data["names"]
        elif len(data["names"]) != len(names):
            sys.exit(f"Datasets have different numbers of classes: {names} vs {data['names']} ({path})")
        elif data["names"] != names:
            # Labels store only class indices, so equal counts are compatible; the name is cosmetic
            # (e.g. an older synthetic dataset still called class 0 "scratch" instead of "damage").
            print(f"WARNING: class names differ ({names} vs {data['names']} in {path}); using {names}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = output_dir / "combined_damage_data.yaml"
    with combined.open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"train": train, "val": val, "names": names}, handle, sort_keys=False, allow_unicode=True)
    return combined


def main():
    with (ROOT_DIR / "configs" / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    settings = config["restoration"]["damage_model"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=[settings["dataset_yaml"]],
                        help="One or more dataset data.yaml files (same class names); they are trained together")
    parser.add_argument("--repeat", type=int, nargs="+", default=None,
                        help="How many times to use each --data file's training images (default 1 each)")
    parser.add_argument("--model", default=settings["base_model"],
                        help="Starting weights: yolov8n-seg.pt for a new model, or a trained .pt to continue")
    parser.add_argument("--lr0", type=float, default=None,
                        help="Initial learning rate; lower (e.g. 0.002) when continuing from a trained model")
    parser.add_argument("--output-weights", default=settings["weights"],
                        help="Where best.pt is copied (use a new name to keep the previous model)")
    parser.add_argument("--epochs", type=int, default=settings["epochs"])
    parser.add_argument("--imgsz", type=int, default=settings["image_size"])
    parser.add_argument("--batch", type=int, default=settings["batch"])
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, ...")
    parser.add_argument("--name", default=settings["run_name"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    from ultralytics import YOLO

    dataset_yamls = [Path(d) if Path(d).is_absolute() else ROOT_DIR / d for d in args.data]
    for dataset_yaml in dataset_yamls:
        if not dataset_yaml.is_file():
            sys.exit(f"Dataset not found: {dataset_yaml}\nGenerate it with scripts/make_damage_dataset.py "
                     "or scripts/import_openphoto.py first.")
    resolved = combine_datasets(dataset_yamls, ROOT_DIR / "runs" / "datasets", args.repeat)

    starting = Path(args.model)
    if starting.suffix == ".pt" and not starting.is_absolute() and (ROOT_DIR / starting).is_file():
        starting = ROOT_DIR / starting
    elif starting.parent != Path(".") and not starting.is_file():
        sys.exit(f"Starting weights not found: {args.model}")
    extra = {"lr0": args.lr0, "optimizer": "SGD"} if args.lr0 is not None else {}  # 'auto' would ignore lr0
    model = YOLO(str(starting))
    model.train(
        data=str(resolved),
        **extra,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=parse_device(args.device),
        workers=args.workers,
        project=str(ROOT_DIR / "runs" / "segment"),
        name=args.name,
        # Thin scratches: avoid augmentations that would blur or cut them away.
        mosaic=1.0, scale=0.3, degrees=0.0, shear=0.0, perspective=0.0, hsv_h=0.0,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"Training finished but best weights were not found: {best}")
    destination = Path(args.output_weights)
    destination = destination if destination.is_absolute() else ROOT_DIR / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Best weights copied to: {destination}")


if __name__ == "__main__":
    main()
