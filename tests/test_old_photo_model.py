"""Scratch U-Net + restoration network (src/restoration/old_photo_model) in the pipeline."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from src.restoration.old_photo_model import WEIGHT_FILES, OldPhotoRestorer, OldPhotoSettings, _pad_to
from src.restoration.old_photo_model.networks import UNet, build_generator, build_mapping
from src.restoration.pipeline import MODEL_NAME, STEP_ORDER, detect_damage, restore

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
SETTINGS = OldPhotoSettings.from_config(CONFIG["restoration"].get("old_photo_model"), ROOT_DIR)


def photo(size=(200, 300)):
    y, x = np.mgrid[0:size[0], 0:size[1]]
    base = (np.sin(x / 25.0) * 60 + np.cos(y / 30.0) * 40 + 120)[..., None] * np.array([0.8, 0.95, 1.1])
    return np.clip(base, 0, 255).astype(np.uint8)


class FakeRestorer:
    def __init__(self, scratch_available=True):
        self.settings = type("S", (), {"scratch_available": scratch_available, "detection_threshold": 0.4})()
        self.calls = []

    def scratch_probability(self, image):
        probability = np.zeros(image.shape[:2], np.float32)
        probability[50:52, 20:120] = 0.9
        return probability

    def detect_scratches(self, image, threshold=None):
        return ((self.scratch_probability(image) >= (threshold or 0.4)) * 255).astype(np.uint8)

    def restore(self, image, with_scratch=True, mask=None, threshold=None):
        self.calls.append((with_scratch, mask is not None))
        used = (mask if mask is not None else self.detect_scratches(image)) if with_scratch else None
        return 255 - image, used


class NetworksTest(unittest.TestCase):
    def test_architectures_match_the_released_sizes(self):
        # parameter counts of the released files (float32 bytes / 4)
        count = lambda net: sum(p.numel() for p in net.parameters())  # noqa: E731
        self.assertAlmostEqual(count(build_mapping(False)) * 4 / 1e6, 144.5, delta=0.5)
        self.assertAlmostEqual(count(build_mapping(True)) * 4 / 1e6, 295.6, delta=0.5)
        self.assertLess(count(build_generator()) * 4 / 1e6, 3.6)
        self.assertGreater(count(UNet()), 30e6)

    def test_pad_to_multiple(self):
        tensor = torch.zeros(1, 3, 101, 70)
        self.assertEqual(tuple(_pad_to(tensor, 32).shape[-2:]), (128, 96))
        self.assertEqual(tuple(_pad_to(torch.zeros(1, 1, 10, 6), 32, mode="constant").shape[-2:]), (32, 32))

    def test_settings(self):
        self.assertIsNone(OldPhotoSettings.from_config(None, ROOT_DIR))
        with tempfile.TemporaryDirectory() as folder:
            settings = OldPhotoSettings.from_config({"weights_dir": folder, "max_side": 512}, ROOT_DIR)
            self.assertEqual(settings.max_side, 512)
            self.assertFalse(settings.available)
            self.assertEqual(len(settings.missing_files(True)), 4)  # scratch model: what the dashboard needs
            self.assertEqual(len(settings.missing_files(False)), 3)  # optional no-scratch model
            self.assertLessEqual(len(set(settings.missing_files(True) + settings.missing_files(False))),
                                 len(WEIGHT_FILES))
            with self.assertRaises(FileNotFoundError):
                OldPhotoRestorer(settings)


class FakeYolo:
    name = "damage_seg_v2"

    def detect(self, image, conf=None):
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[150:152, 40:200] = 255
        return mask


class PipelineTest(unittest.TestCase):
    def test_same_steps_as_before(self):
        self.assertEqual(STEP_ORDER, ["repair", "denoise", "white_balance", "contrast", "sharpen", "upscale"])

    def test_model_detector_unites_both_models(self):
        mask, source = detect_damage(photo(), {"detector": "model", "conf": 0.3, "sensitivity": 0.5, "filter": False},
                                     FakeRestorer(), FakeYolo())
        self.assertEqual(source, f"{MODEL_NAME}+damage_seg_v2")
        self.assertTrue(mask[51, 60] and mask[151, 60])  # both models' damage
        self.assertTrue(mask[48, 60] and mask[153, 60])  # grown around each
        only_ms, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5, "filter": False},
                                        FakeRestorer())
        self.assertEqual(source, MODEL_NAME)
        self.assertFalse(only_ms[151, 60])
        _, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5}, None, FakeYolo())
        self.assertEqual(source, "damage_seg_v2")

    def test_default_fill_is_hybrid(self):
        fake = FakeRestorer()
        image = photo()
        result = restore(image, {"contrast": {}, "repair": {"filter": False}}, old_photo_model=fake,
                         damage_model=FakeYolo())
        self.assertEqual([s.key for s in result.steps], ["repair", "contrast"])
        self.assertEqual(fake.calls, [(True, True)])  # network run once, on the detected mask
        info = result.settings()["repair"]
        self.assertEqual((info["fill"], info["network"], info["radius"], info["conf"]), ("hybrid", True, 5, 0.3))
        self.assertGreater(info["masked_ratio"], 0)
        repaired = result.steps[0].image
        far = result.mask == 0
        far = cv2.erode(far.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        self.assertTrue((repaired[far] == image[far]).all())  # the network's whole output is not used
        self.assertFalse((repaired == image).all())

    def test_hybrid_fill_without_network_inpaints(self):
        result = restore(photo(), {"repair": {}}, old_photo_model=None, damage_model=FakeYolo())
        info = result.settings()["repair"]
        self.assertEqual((info["fill"], info["network"]), ("hybrid", False))
        with self.assertRaises(ValueError):  # the old fill methods are gone
            restore(photo(), {"repair": {"method": "telea"}}, damage_model=FakeYolo())

    def test_preview_mask_is_reused(self):
        mask, source = detect_damage(photo(), {"detector": "model", "conf": 0.4, "sensitivity": 0.5}, FakeRestorer())
        fake = FakeRestorer()
        result = restore(photo(), {"repair": {}}, mask=mask, mask_source=source, old_photo_model=fake)
        self.assertEqual(result.settings()["repair"]["detector"], MODEL_NAME)
        self.assertTrue((result.mask == mask).all())

    def test_classical_detector(self):
        result = restore(photo(), {"repair": {"detector": "classical"}}, old_photo_model=FakeRestorer(),
                         damage_model=FakeYolo())
        self.assertEqual(result.settings()["repair"]["detector"], "classical")

    def test_without_trained_models_falls_back_to_classical(self):
        for model in (None, FakeRestorer(scratch_available=False)):
            _, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5}, model)
            self.assertEqual(source, "classical")
            result = restore(photo(), {"repair": {}}, old_photo_model=model)
            self.assertEqual(result.settings()["repair"]["detector"], "classical")

    def test_unknown_detector_or_fill_rejected(self):
        with self.assertRaises(ValueError):
            detect_damage(photo(), {"detector": "magic", "sensitivity": 0.5})
        with self.assertRaises(ValueError):
            restore(photo(), {"repair": {"detector": "classical", "method": "magic"}})


@unittest.skipUnless(SETTINGS is not None and SETTINGS.available, "old-photo model weights not downloaded")
class PretrainedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.restorer = OldPhotoRestorer(SETTINGS)

    def test_weights_load_into_the_ported_networks(self):
        for key in ("vae_a", "vae_b_scratch", "mapping_scratch", "detection"):
            self.assertIsNotNone(self.restorer._load(key))

    @unittest.skipUnless(SETTINGS is not None and SETTINGS.quality_available, "optional no-scratch model not downloaded")
    def test_quality_restore_keeps_size_and_content(self):
        image = photo()
        noisy = np.clip(image + np.random.default_rng(0).normal(0, 12, image.shape), 0, 255).astype(np.uint8)
        out, mask = self.restorer.restore(noisy, with_scratch=False)
        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertIsNone(mask)
        correlation = np.corrcoef(out.astype(float).ravel(), image.astype(float).ravel())[0, 1]
        self.assertGreater(correlation, 0.8)  # same picture, not a hallucinated one
        self.assertLess(np.std(out.astype(float) - noisy.astype(float)), 40)

    @unittest.skipUnless(SETTINGS is not None and SETTINGS.scratch_available, "scratch model not downloaded")
    def test_scratch_restore_fills_a_white_line(self):
        image = photo((256, 320))
        damaged = image.copy()
        damaged[120:124, 30:290] = 250
        mask = self.restorer.detect_scratches(damaged)
        self.assertEqual(mask.shape, image.shape[:2])
        out, used = self.restorer.restore(damaged, with_scratch=True)
        self.assertEqual(out.shape, image.shape)
        self.assertIsNotNone(used)
        line = (slice(120, 124), slice(40, 280))
        self.assertLess(np.abs(out[line].astype(float) - image[line]).mean(),
                        np.abs(damaged[line].astype(float) - image[line]).mean())


if __name__ == "__main__":
    unittest.main()
