"""Put a COCO-pretrained YOLO model at the configured vehicle_model path.

COCO already contains the four vehicle classes the project counts (motorcycle, car,
bus, truck), so no extra training is needed for a first working pipeline.
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model name or .pt path (downloaded if needed)")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing vehicle model")
    args = parser.parse_args()

    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    destination = ROOT_DIR / config["paths"]["vehicle_model"]
    if destination.is_file() and not args.force:
        print(f"Vehicle model already exists: {destination} (use --force to replace it)")
        return

    from ultralytics import YOLO

    model = YOLO(args.model)
    names = set(model.names.values())
    missing = [name for name in config["inference"]["vehicle_classes"] if name not in names]
    if missing:
        sys.exit(f"Model {args.model} lacks the configured vehicle classes {missing}.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.ckpt_path, destination)
    print(f"Vehicle model copied to: {destination}")


if __name__ == "__main__":
    main()
