"""Trained damage detector in the repair step (src/restoration/damage_model.py, pipeline.detect_damage)."""

import unittest
from pathlib import Path

import numpy as np
import yaml

from src.restoration.damage_model import DamageModel, DetectorSettings
from src.restoration.degrade import DegradeParams, degrade
from src.restoration.metrics import mask_iou
from src.restoration.pipeline import detect_damage, restore

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
DETECTOR = DetectorSettings.from_config(CONFIG["restoration"].get("damage_detector"), ROOT_DIR)


def photo(seed=0, size=(480, 640)):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size[0], 0:size[1]]
    base = (np.sin(x / 40.0) * 50 + np.cos(y / 55.0) * 40 + 120)[..., None] + rng.normal(0, 3, size + (3,))
    return np.clip(base, 0, 255).astype(np.uint8)


class FakeModel:
    name = "fake_v9"

    def __init__(self):
        self.calls = []

    def detect(self, image, conf=None):
        self.calls.append(conf)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[10:20, 10:200] = 255
        return mask


class DetectDamageTest(unittest.TestCase):
    def test_model_is_used_with_its_threshold(self):
        model = FakeModel()
        mask, source = detect_damage(photo(), {"detector": "model", "conf": 0.4, "sensitivity": 0.5}, model)
        self.assertEqual(source, "fake_v9")
        self.assertEqual(model.calls, [0.4])
        self.assertEqual(int(np.count_nonzero(mask)), 10 * 190)

    def test_classical_when_chosen_or_no_model(self):
        model = FakeModel()
        _, source = detect_damage(photo(), {"detector": "classical", "sensitivity": 0.5}, model)
        self.assertEqual(source, "classical")
        self.assertEqual(model.calls, [])
        _, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5}, None)
        self.assertEqual(source, "classical")

    def test_unknown_detector_rejected(self):
        with self.assertRaises(ValueError):
            detect_damage(photo(), {"detector": "magic", "sensitivity": 0.5})

    def test_restore_records_detector(self):
        result = restore(photo(), {"repair": {"detector": "model"}}, damage_model=FakeModel())
        self.assertEqual(result.settings()["repair"]["detector"], "fake_v9")
        self.assertAlmostEqual(result.settings()["repair"]["masked_ratio"], 1900 / (480 * 640), places=5)
        given = np.zeros((480, 640), np.uint8)
        result = restore(photo(), {"repair": {}}, mask=given, mask_source="preview_model")
        self.assertEqual(result.settings()["repair"]["detector"], "preview_model")


class DetectorSettingsTest(unittest.TestCase):
    def test_from_config(self):
        settings = DetectorSettings.from_config({"weights": "weights/x.pt", "conf": 0.3, "max_det": 500}, ROOT_DIR)
        self.assertEqual(settings.weights, ROOT_DIR / "weights" / "x.pt")
        self.assertEqual((settings.conf, settings.max_det, settings.imgsz), (0.3, 500, 640))
        self.assertFalse(settings.available)
        self.assertIsNone(DetectorSettings.from_config(None, ROOT_DIR))
        with self.assertRaises(FileNotFoundError):
            DamageModel(settings)

    def test_config_points_to_its_own_file(self):
        # A new training run writes damage_model.weights; it must not replace the model the dashboard uses.
        self.assertNotEqual(DETECTOR.weights, ROOT_DIR / CONFIG["restoration"]["damage_model"]["weights"])
        self.assertGreater(DETECTOR.max_det, 300)


@unittest.skipUnless(DETECTOR is not None and DETECTOR.available, "trained damage model not present")
class TrainedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DamageModel(DETECTOR)

    def test_finds_synthetic_scratches(self):
        sample = degrade(photo(3, (640, 640)), DegradeParams(scratches=12, noise_sigma=0, blur_sigma=0, fade=0,
                                                             yellow_cast=0, jpeg_quality=100, seed=3))
        mask = self.model.detect(sample.image)
        self.assertEqual(mask.shape, sample.image.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreater(mask_iou(mask, sample.scratch_mask), 0.2)

    def test_clean_photo_mostly_untouched(self):
        mask = self.model.detect(photo(5))
        self.assertLess(np.count_nonzero(mask) / mask.size, 0.01)


if __name__ == "__main__":
    unittest.main()
