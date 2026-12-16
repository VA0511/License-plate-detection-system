"""Compare restoration methods on damaged photos that have a clean original (pristine reference).

Test cases:
  openphoto  real-looking damage (scratches, wavy cracks, dust, blotches, toning) from
             scripts/import_openphoto.py, with the pristine photo and the damage mask;
  synthetic  clean photos damaged by src/restoration/degrade.py (scratches, wavy cracks
             "ripples", dust, grain, blur, fading, yellowing), exact mask known;
  reference  an image whose restored version by the original "Bringing Old Photos Back to Life"
             code is known (left/right halves of a side-by-side figure, --reference).

Metrics, on grayscale after mapping the result's tones onto the pristine photo (quantile
mapping on undamaged pixels), so a remaining sepia tint or fading is not counted as damage:
  damage_err  mean |result - pristine| inside the damage mask (lower = damage removed);
  removed     1 - damage_err(result) / damage_err(input), share of the damage removed;
  clean_err   mean |result - pristine| away from the damage (lower = detail kept);
  ssim        structural similarity with the pristine photo (whole image).
Writes a CSV and, per case, a strip input | methods... | pristine to --output.

Example:
    python scripts/evaluate_restoration.py --sets openphoto synthetic --count 8 \\
        --methods input classical model_1024 model_512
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

from src.restoration.degrade import DegradeParams, degrade  # noqa: E402
from src.restoration.metrics import ssim  # noqa: E402

# ---------------------------------------------------------------------- test cases


def openphoto_cases(folder: Path, count: int, min_damage: float = 0.003):
    rows = list(csv.DictReader((folder / "manifest.csv").open(encoding="utf-8")))
    rows = [r for r in rows if float(r["damaged_fraction"]) >= min_damage]
    rows.sort(key=lambda r: r["image"])
    step = max(1, len(rows) // count) if count else 1
    for row in rows[::step][:count or None]:
        name = Path(row["image"]).stem
        damaged = cv2.imread(str(folder / row["image"]))
        pristine = cv2.imread(str(next((folder / "pristine").glob(name + ".*"))))
        mask = cv2.imread(str(folder / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        yield f"openphoto_{name[-3:]}", damaged, pristine, mask


SYNTHETIC = [  # (label, DegradeParams kwargs)
    ("ripples", dict(scratches=0, cracks=4, dust=0, noise_sigma=3, blur_sigma=0.5, fade=0.15, yellow_cast=0.3)),
    ("scratches", dict(scratches=14, cracks=0, dust=0, noise_sigma=3, blur_sigma=0.5, fade=0.15, yellow_cast=0.3)),
    ("dust_grain", dict(scratches=0, cracks=0, dust=250, noise_sigma=10, blur_sigma=0.8, fade=0.3, yellow_cast=0.5)),
    ("mixed_old", dict(scratches=6, cracks=2, dust=120, noise_sigma=8, blur_sigma=1.0, fade=0.35, yellow_cast=0.6,
                       grayscale=True)),
]


def synthetic_cases(folder: Path, count: int):
    pristine_paths = sorted((folder / "pristine").iterdir())
    for i in range(count):
        label, kwargs = SYNTHETIC[i % len(SYNTHETIC)]
        clean = cv2.imread(str(pristine_paths[(7 * i + 3) % len(pristine_paths)]))
        sample = degrade(clean, DegradeParams(jpeg_quality=85, seed=100 + i, **kwargs))
        reference = sample.clean
        if kwargs.get("grayscale"):
            reference = cv2.cvtColor(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        yield f"synthetic_{i:02d}_{label}", sample.image, reference, sample.scratch_mask


def reference_cases(paths):
    """Side-by-side figure: input on the left, the original code's result on the right."""
    for path in paths:
        figure = cv2.imread(str(path))
        gray = cv2.cvtColor(figure, cv2.COLOR_BGR2GRAY)
        white_columns = np.where((gray > 245).mean(axis=0) > 0.98)[0]
        middle = figure.shape[1] // 2
        gap = white_columns[np.abs(white_columns - middle) < figure.shape[1] // 4]
        if len(gap) == 0:
            raise SystemExit(f"No white gap between the two halves of {path}")
        left = figure[:, : gap.min()]
        right = figure[:, gap.max() + 1:]
        width = min(left.shape[1], right.shape[1])
        left, right = left[:, :width], right[:, -width:]
        yield f"reference_{Path(path).stem}", left, right, np.zeros(left.shape[:2], np.uint8)


# ---------------------------------------------------------------------- metrics


def tone_align(result_gray: np.ndarray, reference_gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Quantile-map result tones onto the reference using only valid (undamaged) pixels."""
    source = np.sort(result_gray[valid].ravel())
    target = np.sort(reference_gray[valid].ravel())
    if source.size < 100:
        return result_gray.astype(np.float32)
    ranks = np.searchsorted(source, np.arange(256), side="left") / source.size
    lut = np.interp(np.clip(ranks, 0, 1), np.linspace(0, 1, target.size), target)
    return lut[result_gray].astype(np.float32)


def evaluate(result: np.ndarray, damaged: np.ndarray, pristine: np.ndarray, mask: np.ndarray) -> dict:
    if result.shape[:2] != pristine.shape[:2]:
        result = cv2.resize(result, (pristine.shape[1], pristine.shape[0]), interpolation=cv2.INTER_AREA)
    ref = cv2.cvtColor(pristine, cv2.COLOR_BGR2GRAY)
    damage = cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    away = cv2.dilate(damage.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    aligned = tone_align(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), ref, away)
    error = np.abs(aligned - ref.astype(np.float32))
    aligned_u8 = np.clip(aligned, 0, 255).astype(np.uint8)
    return {
        "damage_err": float(error[damage].mean()) if damage.any() else float("nan"),
        "clean_err": float(error[away].mean()),
        "ssim": ssim(cv2.cvtColor(aligned_u8, cv2.COLOR_GRAY2BGR), cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)),
    }


# ---------------------------------------------------------------------- methods


def build_methods(names, detect_side=None, detect_threshold=None):
    from src.restoration import operations as ops
    from src.restoration.old_photo_model import OldPhotoRestorer, OldPhotoSettings
    from src.restoration.pipeline import restore

    import dataclasses
    import yaml

    config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
    base = OldPhotoSettings.from_config(config["restoration"]["old_photo_model"], ROOT_DIR)
    if detect_side:
        base = dataclasses.replace(base, detection_side=detect_side)
    if detect_threshold:
        base = dataclasses.replace(base, detection_threshold=detect_threshold)
    restorers = {}

    def restorer(max_side):
        if max_side not in restorers:
            restorers[max_side] = OldPhotoRestorer(dataclasses.replace(base, max_side=max_side))
        return restorers[max_side]

    def model_at(side, fill="full"):
        return lambda image: restorer(side).restore(image, with_scratch=True, fill=fill)[0]

    def denoised(method):
        from src.restoration.analysis import analyze_image

        def run(image):
            result = method(image)
            strength = analyze_image(image).denoise_strength
            return ops.denoise(result, strength)
        return run

    def quality_at(side):
        return lambda image: restorer(side).restore(image, with_scratch=False)[0]

    def classical(image):
        return restore(image, {"repair": {"detector": "classical"}}).final

    def unet_telea(image):
        mask = restorer(1024).detect_scratches(image)  # detection does not depend on max_side
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        return ops.inpaint(image, mask, "telea", 5)

    yolo = {}

    def yolo_model():
        if "model" not in yolo:
            from src.restoration.damage_model import DamageModel, DetectorSettings
            yolo["model"] = DamageModel(DetectorSettings.from_config(config["restoration"]["damage_detector"], ROOT_DIR))
        return yolo["model"]

    def yolo_mask(image):
        return yolo_model().detect(image)

    def grow(mask, size=7):
        return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))

    def yolo_telea(image):
        return ops.inpaint(image, grow(yolo_mask(image), 5), "telea", 5)

    def union_telea(image):
        mask = grow(restorer(1024).detect_scratches(image)) | grow(yolo_mask(image), 5)
        return ops.inpaint(image, mask, "telea", 5)

    def union3_telea(image):
        mask = (grow(restorer(1024).detect_scratches(image)) | grow(yolo_mask(image), 5)
                | ops.detect_scratches(image, 0.5))
        return ops.inpaint(image, mask, "telea", 5)

    def dashboard(image):
        """What the dashboard does by default: suggested steps, default parameters."""
        from src.restoration.analysis import analyze_image
        from src.restoration.pipeline import detect_damage, merged_params

        defaults = config["restoration"]["defaults"]
        mask, source = detect_damage(image, merged_params("repair", None, defaults), restorer(1024), yolo_model())
        analysis = analyze_image(image, config["restoration"]["suggestion_thresholds"],
                                 damage_ratio=float(np.count_nonzero(mask)) / mask.size)
        steps = {key: {} for key in analysis.suggested_steps if key != "upscale"}
        if "denoise" in steps:
            steps["denoise"] = {"strength": analysis.denoise_strength}
        if not steps:
            return image
        return restore(image, steps, mask=mask, mask_source=source, config_defaults=defaults,
                       old_photo_model=restorer(1024), damage_model=yolo_model()).final

    methods = {
        "input": lambda image: image,
        "dashboard": dashboard,
        "yolo_telea": yolo_telea,
        "union_telea": union_telea,
        "union3_telea": union3_telea,
        "classical": classical,
        "unet_telea": unet_telea,
        "quality_1024": quality_at(1024),
    }
    for side in (384, 512, 640, 768, 1024, 4096):
        methods[f"model_{side}"] = model_at(side)
        methods[f"blend_{side}"] = model_at(side, "blend")
        methods[f"blend_{side}_dn"] = denoised(model_at(side, "blend"))
    methods["unet_telea_dn"] = denoised(unet_telea)
    unknown = [n for n in names if n not in methods]
    if unknown:
        raise SystemExit(f"Unknown methods {unknown}; choose from {sorted(methods)}")
    return {n: methods[n] for n in names}


# ---------------------------------------------------------------------- main


def strip(images, height=260):
    tiles = [cv2.resize(im, (max(1, int(im.shape[1] * height / im.shape[0])), height)) for im, _ in images]
    for tile, (_, label) in zip(tiles, images):
        cv2.putText(tile, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(tile, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return np.hstack(tiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=["openphoto", "synthetic"],
                        choices=["openphoto", "synthetic", "reference"])
    parser.add_argument("--openphoto", type=Path, default=ROOT_DIR / "data" / "processed" / "openphoto_test")
    parser.add_argument("--reference", type=Path, nargs="*", default=[])
    parser.add_argument("--count", type=int, default=8, help="Cases per set")
    parser.add_argument("--methods", nargs="+", default=["input", "classical", "model_1024"])
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "outputs" / "evaluation")
    parser.add_argument("--detect-side", type=int, help="Shorter side the scratch detector runs at (default config)")
    parser.add_argument("--detect-threshold", type=float, help="Scratch detector threshold (default config)")
    args = parser.parse_args()

    cases = []
    if "openphoto" in args.sets:
        cases += list(openphoto_cases(args.openphoto, args.count))
    if "synthetic" in args.sets:
        cases += list(synthetic_cases(args.openphoto, args.count))
    if "reference" in args.sets:
        cases += list(reference_cases(args.reference))
    methods = build_methods(args.methods, args.detect_side, args.detect_threshold)
    args.output.mkdir(parents=True, exist_ok=True)

    records = []
    for name, damaged, pristine, mask in cases:
        baseline = evaluate(damaged, damaged, pristine, mask)
        shown = [(damaged, "input")]
        for label, method in methods.items():
            started = time.perf_counter()
            result = method(damaged)
            seconds = time.perf_counter() - started
            scores = evaluate(result, damaged, pristine, mask)
            removed = (1 - scores["damage_err"] / baseline["damage_err"]) if baseline["damage_err"] > 0 else float("nan")
            records.append({"case": name, "method": label, **{k: round(v, 4) for k, v in scores.items()},
                            "removed": round(removed, 4), "seconds": round(seconds, 1)})
            print(f"{name:32s} {label:14s} removed {removed:6.1%}  damage_err {scores['damage_err']:6.2f}  "
                  f"clean_err {scores['clean_err']:5.2f}  ssim {scores['ssim']:.3f}  {seconds:5.1f}s", flush=True)
            if label != "input":
                shown.append((result, label))
        shown.append((pristine, "pristine" if not name.startswith("reference") else "original code"))
        cv2.imwrite(str(args.output / f"{name}.jpg"), strip(shown), [cv2.IMWRITE_JPEG_QUALITY, 90])

    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n{'method':14s} {'removed':>8s} {'damage_err':>10s} {'clean_err':>9s} {'ssim':>6s} {'s/photo':>8s}")
    for label in methods:
        rows = [r for r in records if r["method"] == label]
        damaged_rows = [r for r in rows if not np.isnan(r["removed"])]
        print(f"{label:14s} {np.mean([r['removed'] for r in damaged_rows]) if damaged_rows else float('nan'):8.1%} "
              f"{np.nanmean([r['damage_err'] for r in rows]):10.2f} {np.mean([r['clean_err'] for r in rows]):9.2f} "
              f"{np.mean([r['ssim'] for r in rows]):6.3f} {np.mean([r['seconds'] for r in rows]):8.1f}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
