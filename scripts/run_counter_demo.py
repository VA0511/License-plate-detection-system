"""Run steps 1-5 on one source: input -> vehicle detection -> ByteTrack -> line counting
-> plate detection inside each tracked vehicle.

Writes an annotated video to data/outputs/, saves the best plate crop of every
track to data/outputs/plate_crops/<video name>/, and prints the counts by direction
and vehicle class. Drawing here is intentionally basic; the full annotator belongs
to src/visualization (step 7).

Examples:
    python scripts/run_counter_demo.py                       # source from configs/config.yaml
    python scripts/run_counter_demo.py --source data/raw/my_video.mp4 --show
    python scripts/run_counter_demo.py --source data/raw/my_video.mp4 --no-plates
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.counter.line_counter import LineCounter  # noqa: E402
from src.detectors.plate_detector import PlateDetector, VehiclePlateAssociator  # noqa: E402
from src.detectors.vehicle_detector import VehicleDetector  # noqa: E402
from src.input.video_source import VideoSource, VideoSourceError  # noqa: E402
from src.tracker.bytetrack_wrapper import VehicleTracker  # noqa: E402

CLASS_COLORS = {"motorcycle": (0, 200, 255), "car": (0, 220, 0), "bus": (255, 140, 0), "truck": (220, 0, 220)}
PLATE_COLOR = (0, 0, 255)


def draw_overlay(image, vehicles, tracker, counter, plates, associator):
    start = tuple(int(v) for v in counter.line_start)
    end = tuple(int(v) for v in counter.line_end)
    cv2.line(image, start, end, (0, 0, 255), 2)
    for vehicle in vehicles:
        color = CLASS_COLORS.get(vehicle.class_name, (200, 200, 200))
        x1, y1, x2, y2 = (int(v) for v in vehicle.bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"#{vehicle.track_id} {vehicle.class_name}"
        if associator is not None and vehicle.track_id in associator.tracks:
            label += f" plate x{associator.tracks[vehicle.track_id].observations}"
        cv2.putText(image, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        trail = tracker.tracks[vehicle.track_id].trail
        for a, b in zip(trail, list(trail)[1:]):
            cv2.line(image, tuple(int(v) for v in a), tuple(int(v) for v in b), color, 1)
    for plate in plates.values():
        x1, y1, x2, y2 = (int(v) for v in plate.bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), PLATE_COLOR, 2)
    y = 25
    for direction, per_class in counter.counts.items():
        detail = ", ".join(f"{name}: {n}" for name, n in sorted(per_class.items())) or "-"
        cv2.putText(image, f"{direction}: {counter.totals[direction]} ({detail})", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y += 28


def save_best_plates(states, crops_dir: Path) -> int:
    saved = 0
    for state in states:
        best = state.best
        if best is None or best.crop.size == 0:
            continue
        crops_dir.mkdir(parents=True, exist_ok=True)
        name = f"track_{best.track_id:05d}_frame_{best.frame_index}_conf_{best.confidence:.2f}.jpg"
        cv2.imwrite(str(crops_dir / name), best.crop)
        saved += 1
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "config.yaml"))
    parser.add_argument("--source", help="Video file to use instead of input.video_path (switches mode to video)")
    parser.add_argument("--output", default=str(ROOT_DIR / "data" / "outputs" / "counter_demo.mp4"))
    parser.add_argument("--crops-dir", help="Where to save best plate crops (default: data/outputs/plate_crops/<video name>)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many processed frames")
    parser.add_argument("--no-plates", action="store_true", help="Skip plate detection (steps 1-4 only)")
    parser.add_argument("--show", action="store_true", help="Show a live preview window (press q to stop)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with open(args.config, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if args.source:
        config["input"]["mode"] = "video"
        config["input"]["video_path"] = args.source

    try:
        source = VideoSource.from_config(config["input"], ROOT_DIR).open()
    except VideoSourceError as error:
        sys.exit(f"Input error: {error}")
    detector = VehicleDetector.from_config(config, ROOT_DIR)
    tracker = VehicleTracker.from_config(config, detector, ROOT_DIR)
    tracker.reset()
    associator = None
    if not args.no_plates:
        associator = VehiclePlateAssociator.from_config(config, PlateDetector.from_config(config, ROOT_DIR))

    source_name = Path(config["input"].get("video_path") or source.source_id.replace(":", "_")).stem
    crops_dir = Path(args.crops_dir) if args.crops_dir else ROOT_DIR / "data" / "outputs" / "plate_crops" / source_name
    counter = None
    writer = None
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    saved_crops = 0
    started = time.perf_counter()
    try:
        for frame in source:
            if counter is None:
                counter = LineCounter.from_config(config["counting"], frame.width, frame.height,
                                                  minimum_track_age=tracker.minimum_track_age)
                out_fps = (source.fps / source.frame_stride) if source.fps > 0 else 25.0
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                         (frame.width, frame.height))

            update = tracker.update(frame.image, frame.index)
            for event in counter.update(update.vehicles, frame.index, frame.position_seconds):
                logging.info("Counted track #%d %s %s at %.2fs", event.track_id, event.class_name,
                             event.direction, event.position_seconds)
            counter.forget(update.removed_ids)
            plates = {}
            if associator is not None:
                plates = associator.update(frame.image, update.vehicles, frame.index)
                saved_crops += save_best_plates(associator.forget(update.removed_ids), crops_dir)

            annotated = frame.image.copy()
            draw_overlay(annotated, update.vehicles, tracker, counter, plates, associator)
            writer.write(annotated)
            processed += 1
            if args.show:
                cv2.imshow("counter demo", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        source.close()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    if counter is None:
        sys.exit("No frames were read from the source.")
    if associator is not None:
        saved_crops += save_best_plates(associator.forget(list(associator.tracks)), crops_dir)
    print(f"\nProcessed {processed} frames in {elapsed:.1f}s ({processed / elapsed:.1f} FPS, device={detector.device or 'auto'})")
    print(f"Counts: {counter.counts}")
    print(f"Totals: {counter.totals}")
    if associator is not None:
        print(f"Plate crops saved: {saved_crops} -> {crops_dir}")
    print(f"Annotated video: {output_path}")


if __name__ == "__main__":
    main()
