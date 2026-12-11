"""Fine-tune a YOLOv8 plate detector on the imported Roboflow dataset."""

import argparse
import shutil
import sys
from pathlib import Path

import yaml

try:
    from ultralytics import YOLO
except ModuleNotFoundError as error:
    if error.name != "ultralytics":
        raise
    raise SystemExit(
        "Ultralytics is not installed in this Python environment.\n"
        f"Interpreter: {sys.executable}\n"
        f"Install with: \"{sys.executable}\" -m pip install -r requirements.txt"
    ) from error


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def parse_device(value):
    if value is None or str(value).lower() == "auto":
        return None
    if str(value).lower() == "cpu":
        return "cpu"
    if str(value).isdigit():
        return int(value)
    return value


def resolve_dataset_yaml(dataset_yaml, output_dir):
    """Write a copy of the dataset YAML whose 'path' is absolute.

    Ultralytics resolves a relative 'path' (e.g. Roboflow's 'path: .') against the
    current working directory, not the YAML's folder, so training breaks unless it
    is launched from inside the dataset directory.
    """
    with dataset_yaml.open("r", encoding="utf-8") as yaml_file:
        data = yaml.safe_load(yaml_file)

    dataset_root = Path(data.get("path") or ".")
    if not dataset_root.is_absolute():
        dataset_root = dataset_yaml.parent / dataset_root
    data["path"] = str(dataset_root.resolve())

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = output_dir / f"{dataset_yaml.parent.name}_data.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(data, yaml_file, sort_keys=False, allow_unicode=True)
    return resolved_yaml


def main():
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    settings = config["training"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=settings["plate_epochs"])
    parser.add_argument("--imgsz", type=int, default=settings["plate_image_size"])
    parser.add_argument("--batch", type=int, default=settings["plate_batch"])
    parser.add_argument("--device", default="config", help="config, cpu, 0, or another Ultralytics device value")
    parser.add_argument("--name", default=settings["run_name"])
    parser.add_argument("--model", default=settings["plate_base_model"])
    args = parser.parse_args()

    dataset_yaml = ROOT_DIR / settings["plate_dataset_yaml"]
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {dataset_yaml}")

    resolved_yaml = resolve_dataset_yaml(dataset_yaml, ROOT_DIR / "runs" / "datasets")

    device_value = settings["plate_device"] if args.device == "config" else args.device
    model = YOLO(args.model)
    model.train(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=parse_device(device_value),
        workers=settings["workers"],
        cache=False,
        project=str(ROOT_DIR / "runs" / "detect"),
        name=args.name,
    )

    run_dir = Path(model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training finished but best weights were not found: {best_weights}")

    destination = ROOT_DIR / config["paths"]["plate_model"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, destination)
    print(f"Best weights copied to: {destination}")


if __name__ == "__main__":
    main()
