"""Run the full pipeline on one source from the command line.

Steps: input -> vehicle detection -> ByteTrack -> line counting -> plate detection
-> plate OCR with multi-frame voting -> PostgreSQL + evidence images -> annotated video.

Writes the annotated video, records the session in PostgreSQL (unless --no-db) and
prints the counts by direction and vehicle class plus the plate of every counted
vehicle. For the interactive version run: python -m streamlit run app/dashboard.py

Examples:
    python scripts/run_pipeline.py                                # source from configs/config.yaml
    python scripts/run_pipeline.py --source data/raw/my_video.mp4 --show
    python scripts/run_pipeline.py --source data/raw/my_video.mp4 --no-db --no-ocr
"""

import argparse
import logging
import sys
from contextlib import closing
from pathlib import Path

import cv2
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.input.video_source import VideoSource, VideoSourceError  # noqa: E402
from src.pipeline import PipelineOptions, TrafficPipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "config.yaml"))
    parser.add_argument("--source", help="Video file to use instead of input.video_path (switches mode to video)")
    parser.add_argument("--output", default=str(ROOT_DIR / "data" / "outputs" / "pipeline_output.mp4"),
                        help="Annotated video to write")
    parser.add_argument("--crops-dir", help="Also save the best plate crop of every track here (for inspection)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many processed frames")
    parser.add_argument("--no-plates", action="store_true", help="Skip plate detection and OCR")
    parser.add_argument("--no-ocr", action="store_true", help="Detect plates but do not read them")
    parser.add_argument("--no-db", action="store_true", help="Do not record the session in PostgreSQL")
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

    pipeline = TrafficPipeline.load(config, ROOT_DIR, detect_plates=not args.no_plates,
                                    read_plates=not (args.no_plates or args.no_ocr))
    options = PipelineOptions(detect_plates=not args.no_plates, read_plates=not args.no_ocr, record=not args.no_db,
                              max_frames=args.max_frames, crops_dir=Path(args.crops_dir) if args.crops_dir else None)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    out_fps = (source.fps / source.frame_stride) if source.fps > 0 else 25.0

    from src.database.storage import StorageError

    try:
        with closing(pipeline.run(source, options)) as results:
            for result in results:
                for event in result.crossings:
                    logging.info("Counted track #%d %s %s at %.2fs", event.track_id, event.class_name,
                                 event.direction, event.position_seconds)
                if writer is None:
                    height, width = result.annotated.shape[:2]
                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                             (width, height))
                writer.write(result.annotated)
                if args.show:
                    cv2.imshow("traffic pipeline", result.annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except StorageError as error:
        sys.exit(f"Database error: {error}\nFix the connection or run with --no-db.")
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    summary = pipeline.last_summary
    if summary.processed == 0:
        sys.exit("No frames were read from the source.")
    print(f"\nProcessed {summary.processed} frames in {summary.elapsed:.1f}s ({summary.fps:.1f} FPS, "
          f"device={pipeline.vehicle_detector.device or 'auto'}) - {summary.status}")
    print(f"Counts: {summary.counts}")
    print(f"Totals: {summary.totals}")
    if options.crops_dir is not None:
        print(f"Plate crops saved: {summary.saved_crops} -> {options.crops_dir}")
    if pipeline.plate_reader is not None and options.read_plates and options.detect_plates:
        print(f"OCR reads: {summary.ocr_attempts} (crops rejected by quality check: {summary.ocr_rejected})")
        for event in summary.events:
            vote = summary.plate_results.get(event.track_id)
            plate = (f"{vote.text or vote.raw or '-'} [{vote.status}, conf {vote.confidence:.2f}, "
                     f"{vote.observations} reads]") if vote is not None else "- [unread]"
            print(f"  track #{event.track_id} {event.class_name} {event.direction} at "
                  f"{event.position_seconds:.2f}s: {plate}")
    if summary.recorder_stats is not None:
        stats = summary.recorder_stats
        print(f"Database: session {summary.session_id}, {stats.events_recorded} events, "
              f"{stats.plates_updated} plate updates, {stats.failed_writes} failed writes")
        print(f"Evidence and CSV: {summary.session_dir}")
    print(f"Annotated video: {output_path}")


if __name__ == "__main__":
    main()
