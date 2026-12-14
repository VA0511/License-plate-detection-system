"""Train the scratch segmentation model (YOLOv8-seg) on the synthetic damage dataset.

Reads defaults from the restoration.damage_model section of configs/config.yaml, trains,
then copies best.pt to the configured weights path. Run it on Colab with a GPU
(see README, section "Train mô hình vết xước").

Example:
    python scripts/train_damage_seg.py --device 0 --batch 16 --epochs 80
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


def main():
    with (ROOT_DIR / "configs" / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    settings = config["restoration"]["damage_model"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=settings["dataset_yaml"])
    parser.add_argument("--model", default=settings["base_model"])
    parser.add_argument("--epochs", type=int, default=settings["epochs"])
    parser.add_argument("--imgsz", type=int, default=settings["image_size"])
    parser.add_argument("--batch", type=int, default=settings["batch"])
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, ...")
    parser.add_argument("--name", default=settings["run_name"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    from ultralytics import YOLO

    dataset_yaml = Path(args.data) if Path(args.data).is_absolute() else ROOT_DIR / args.data
    if not dataset_yaml.is_file():
        sys.exit(f"Dataset not found: {dataset_yaml}\nGenerate it with scripts/make_damage_dataset.py first.")
    resolved = resolve_dataset_yaml(dataset_yaml, ROOT_DIR / "runs" / "datasets")

    model = YOLO(args.model)
    model.train(
        data=str(resolved),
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
    destination = ROOT_DIR / settings["weights"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Best weights copied to: {destination}")


if __name__ == "__main__":
    main()
