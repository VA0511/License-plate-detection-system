"""Tests for the photo restoration core (src/restoration)."""

import io
import unittest
from pathlib import Path

import cv2
import numpy as np
import ultralytics

from src.restoration import operations as ops
from src.restoration.hybrid_fill import HybridSettings, hybrid_fill
from src.restoration.analysis import analyze_image, estimate_noise
from src.restoration.degrade import DegradeParams, degrade
from src.restoration.metrics import compare, mask_iou, psnr, ssim
from src.restoration.pipeline import STEP_ORDER, restore

ASSETS = Path(ultralytics.__file__).parent / "assets"


def photo(name="zidane.jpg", side=640):
    image = cv2.imread(str(ASSETS / name))
    scale = side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class LoadImageTest(unittest.TestCase):
    def test_png_with_alpha_is_flattened_on_white(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGBA", (40, 20), (255, 0, 0, 0)).save(buffer, "PNG")
        image, info = ops.load_image(buffer.getvalue())
        self.assertEqual(image.shape, (20, 40, 3))
        self.assertTrue((image == 255).all())  # fully transparent -> white
        self.assertFalse(info["resized"])

    def test_large_image_is_resized_and_grayscale_becomes_bgr(self):
        _, encoded = cv2.imencode(".png", np.full((3000, 1000), 128, np.uint8))
        image, info = ops.load_image(encoded.tobytes(), max_side=1500)
        self.assertEqual(image.shape, (1500, 500, 3))
        self.assertTrue(info["resized"])
        self.assertEqual((info["original_width"], info["original_height"]), (1000, 3000))

    def test_garbage_is_rejected(self):
        with self.assertRaises(ops.ImageLoadError):
            ops.load_image(b"not an image")


class OperationsTest(unittest.TestCase):
    def setUp(self):
        self.clean = photo()

    def test_operations_return_new_images_of_same_size(self):
        for function in (lambda x: ops.denoise(x, 5), ops.white_balance, ops.restore_contrast, ops.sharpen,
                         lambda x: hybrid_fill(x, np.zeros(x.shape[:2], np.uint8), None)):
            original = self.clean.copy()
            output = function(self.clean)
            self.assertEqual(output.shape, self.clean.shape)
            self.assertEqual(output.dtype, np.uint8)
            self.assertTrue((self.clean == original).all())  # input untouched

    def test_scratch_detection_finds_drawn_scratches(self):
        sample = degrade(self.clean, DegradeParams(scratches=10, noise_sigma=0, blur_sigma=0, fade=0, yellow_cast=0,
                                                   jpeg_quality=100, seed=3))
        mask = ops.detect_scratches(sample.image, 0.5) > 0
        truth = sample.scratch_mask > 0
        hits = np.logical_and(mask, truth).sum()
        # The classical detector favours precision over recall but also marks thin real details:
        # measured precision 0.45 (sharp 640 px photo) to 0.82 (blurred 1080 px), recall ~0.3.
        # This only guards against regressions; phase 2 (trained model) is meant to replace it.
        self.assertGreater(hits / max(mask.sum(), 1), 0.3)
        self.assertGreater(hits / truth.sum(), 0.15)
        more_sensitive = ops.detect_scratches(sample.image, 0.9) > 0
        self.assertGreaterEqual(np.logical_and(more_sensitive, truth).sum(), hits)

    def test_repair_fill_removes_scratches(self):
        sample = degrade(self.clean, DegradeParams(scratches=15, noise_sigma=0, blur_sigma=0, fade=0, yellow_cast=0,
                                                   jpeg_quality=100, seed=5))
        repaired = hybrid_fill(sample.image, sample.scratch_mask, None, HybridSettings(grain=0))
        self.assertGreater(psnr(repaired, self.clean), psnr(sample.image, self.clean) + 3)

    def test_denoise_reduces_noise(self):
        rng = np.random.default_rng(0)
        noisy = np.clip(self.clean + rng.normal(0, 15, self.clean.shape), 0, 255).astype(np.uint8)
        self.assertGreater(psnr(ops.denoise(noisy, 10), self.clean), psnr(noisy, self.clean) + 2)

    def test_contrast_stretch_undoes_fading(self):
        faded = (self.clean.astype(np.float32) * 0.6 + 70).astype(np.uint8)
        restored = ops.restore_contrast(faded, clip_limit=0, saturation=1.0)
        self.assertGreater(psnr(restored, self.clean), psnr(faded, self.clean) + 3)

    def test_white_balance_removes_cast_and_keeps_grayscale(self):
        tinted = np.clip(self.clean.astype(np.float32) * [0.7, 0.95, 1.15], 0, 255).astype(np.uint8)
        balanced = ops.white_balance(tinted)
        spread = lambda x: float(np.ptp(x.reshape(-1, 3).mean(axis=0)))  # noqa: E731
        self.assertLess(spread(balanced), spread(tinted))
        gray = cv2.cvtColor(cv2.cvtColor(self.clean, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.assertTrue((ops.white_balance(gray) == gray).all())

    def test_upscale_falls_back_to_lanczos(self):
        output, method = ops.upscale(self.clean, 2, models_dir="does/not/exist")
        self.assertEqual(output.shape[:2], (self.clean.shape[0] * 2, self.clean.shape[1] * 2))
        self.assertEqual(method, "Lanczos x2")
        with self.assertRaises(ValueError):
            ops.upscale(self.clean, 5)


class AnalysisTest(unittest.TestCase):
    def test_noise_estimate_tracks_added_noise(self):
        gray = cv2.cvtColor(photo(side=800), cv2.COLOR_BGR2GRAY)
        rng = np.random.default_rng(1)
        noisy = np.clip(gray + rng.normal(0, 10, gray.shape), 0, 255).astype(np.uint8)
        # A relative scale (low percentile of flat-area residuals), not the exact sigma:
        # what matters is that grain separates clearly from a clean photo.
        clean_level, noisy_level = estimate_noise(gray), estimate_noise(noisy)
        self.assertLess(clean_level, 2.0)
        self.assertGreater(noisy_level, 5.0)
        self.assertGreater(noisy_level, 3 * clean_level)

    def test_damaged_photo_gets_suggestions(self):
        clean = photo(side=1200)
        damaged = degrade(clean, DegradeParams(scratches=25, noise_sigma=12, fade=0.5, yellow_cast=0.6,
                                               jpeg_quality=100, seed=2)).image
        analysis = analyze_image(damaged)
        self.assertTrue({"denoise", "contrast", "white_balance"} <= analysis.suggested_steps, analysis)
        self.assertNotIn("repair", analysis.suggested_steps)  # never suggested from the classical detector
        self.assertGreater(analysis.scratch_ratio, 0)  # but still measured and shown
        self.assertTrue(all(s.reason for s in analysis.suggestions))
        self.assertEqual(analysis.to_dict()["width"], damaged.shape[1])

    def test_repair_suggested_from_trained_detectors(self):
        image = photo(side=600)
        self.assertIn("repair", analyze_image(image, damage_ratio=0.035).suggested_steps)
        quiet = analyze_image(image, damage_ratio=0.011)
        self.assertNotIn("repair", quiet.suggested_steps)
        self.assertEqual(quiet.scratch_ratio, 0.011)

    def test_small_grayscale_photo(self):
        gray = cv2.cvtColor(cv2.cvtColor(photo(side=500), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        analysis = analyze_image(gray)
        self.assertTrue(analysis.grayscale)
        self.assertEqual(analysis.color_cast, 0.0)
        self.assertIn("upscale", analysis.suggested_steps)
        self.assertNotIn("white_balance", analysis.suggested_steps)

    def test_sepia_photo_keeps_its_tone(self):
        # Toned monochrome: white balance would turn it gray, so it is not suggested, with a note.
        lab = cv2.cvtColor(photo(side=800), cv2.COLOR_BGR2LAB)
        lab[..., 1], lab[..., 2] = 128 + 2, 128 + 14  # one brownish tint everywhere, like the user's sepia photo
        sepia = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        analysis = analyze_image(sepia)
        self.assertFalse(analysis.grayscale)
        self.assertTrue(analysis.toned, analysis)
        self.assertNotIn("white_balance", analysis.suggested_steps)
        self.assertTrue(any("sepia" in note for note in analysis.notes))
        self.assertIn("notes", analysis.to_dict())

    def test_color_photo_with_cast_is_not_toned(self):
        tinted = np.clip(photo(side=800).astype(np.float32) * (0.75, 0.95, 1.1), 0, 255).astype(np.uint8)
        analysis = analyze_image(tinted)
        self.assertFalse(analysis.toned, analysis)
        self.assertIn("white_balance", analysis.suggested_steps)

    def test_denoise_strength_follows_noise(self):
        from src.restoration.analysis import recommended_denoise_strength

        self.assertEqual(recommended_denoise_strength(6.47), 10.5)  # the strength that removed grain best
        self.assertEqual(recommended_denoise_strength(0.5), 3.0)
        self.assertEqual(recommended_denoise_strength(30), 20.0)
        clean = photo(side=800)
        noisy = degrade(clean, DegradeParams(scratches=0, noise_sigma=8, blur_sigma=0, fade=0, yellow_cast=0,
                                             jpeg_quality=95, seed=4)).image
        analysis = analyze_image(noisy)
        self.assertGreater(analysis.denoise_strength, 5.0)
        self.assertIn(f"{analysis.denoise_strength:g}", next(s.reason for s in analysis.suggestions
                                                            if s.step == "denoise"))
        weak, recommended = ops.denoise(noisy, 5.0), ops.denoise(noisy, analysis.denoise_strength)
        self.assertGreater(ssim(recommended, clean), ssim(weak, clean))


class DegradeTest(unittest.TestCase):
    def test_cracks_and_dust_are_masked_and_off_by_default(self):
        clean = photo(side=640)
        plain = degrade(clean, DegradeParams(scratches=0, noise_sigma=0, jpeg_quality=100, seed=5))
        self.assertEqual(int(np.count_nonzero(plain.scratch_mask)), 0)  # defaults add no cracks or dust
        damaged = degrade(clean, DegradeParams(scratches=0, cracks=3, dust=80, noise_sigma=0, blur_sigma=0, fade=0,
                                               yellow_cast=0, jpeg_quality=100, seed=5))
        mask = damaged.scratch_mask > 0
        self.assertGreater(mask.mean(), 0.003)
        changed = np.abs(damaged.image.astype(int) - clean.astype(int)).max(axis=2) > 30
        self.assertGreater((changed & mask).sum() / max(1, changed.sum()), 0.9)  # damage lies inside the mask
        again = degrade(clean, damaged.params)
        self.assertTrue((again.image == damaged.image).all())  # reproducible


class PipelineAndMetricsTest(unittest.TestCase):
    def test_steps_run_in_fixed_order_with_timings(self):
        image = photo()
        result = restore(image, {"sharpen": {}, "repair": {"sensitivity": 0.6}, "contrast": {}})
        self.assertEqual([s.key for s in result.steps], ["repair", "contrast", "sharpen"])
        self.assertEqual([s.key for s in result.steps], [k for k in STEP_ORDER if k in ("repair", "contrast", "sharpen")])
        self.assertTrue(all(s.milliseconds >= 0 for s in result.steps))
        self.assertIsNotNone(result.mask)
        self.assertIn("masked_ratio", result.settings()["repair"])
        self.assertTrue((result.original == image).all())

    def test_upscale_changes_size_and_metrics_compare_at_reference_size(self):
        image = photo(side=320)
        result = restore(image, {"upscale": {"factor": 2}})
        self.assertEqual(result.final.shape[:2], (image.shape[0] * 2, image.shape[1] * 2))
        self.assertGreater(psnr(result.final, image), 25)  # resized back for comparison
        self.assertIn("method", result.settings()["upscale"])

    def test_restoring_synthetic_damage_improves_quality(self):
        clean = photo(side=800)
        sample = degrade(clean, DegradeParams(seed=4))
        steps = {"repair": {}, "denoise": {"strength": 5}, "white_balance": {}, "contrast": {"clip_limit": 0}}
        result = restore(sample.image, steps)
        metrics = compare(sample.image, result.final, clean)
        # Gains vary per photo (measured +0.7 to +2.9 dB); the >= 2 dB target is an average over a test set.
        self.assertGreater(metrics["psnr_gain"], 0.3, metrics)
        self.assertGreater(metrics["ssim_gain"], 0.05, metrics)

    def test_metrics_basics(self):
        image = photo(side=200)
        self.assertEqual(psnr(image, image), 100.0)
        self.assertAlmostEqual(ssim(image, image), 1.0, places=6)
        mask = np.zeros((10, 10), np.uint8)
        mask[2:5, 2:5] = 255
        self.assertEqual(mask_iou(mask, mask), 1.0)
        self.assertEqual(mask_iou(np.zeros_like(mask), np.zeros_like(mask)), 1.0)
        self.assertAlmostEqual(mask_iou(mask, np.roll(mask, 3, axis=1)), 0.0)

    def test_unknown_step_rejected(self):
        with self.assertRaises(ValueError):
            restore(photo(side=100), {"colorize": {}})

    def test_degrade_is_reproducible(self):
        clean = photo(side=300)
        a, b = degrade(clean, DegradeParams(seed=9)), degrade(clean, DegradeParams(seed=9))
        self.assertTrue((a.image == b.image).all())
        self.assertTrue((a.scratch_mask == b.scratch_mask).all())
        self.assertFalse((degrade(clean, DegradeParams(seed=10)).image == a.image).all())


if __name__ == "__main__":
    unittest.main()
