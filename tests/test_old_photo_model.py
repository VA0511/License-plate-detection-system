"""Pretrained "Bringing Old Photos Back to Life" model (src/restoration/old_photo_model) in the pipeline."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from src.restoration.old_photo_model import WEIGHT_FILES, OldPhotoRestorer, OldPhotoSettings, _pad_to, blend_into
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
        self.settings = type("S", (), {"scratch_available": scratch_available})()
        self.calls = []

    def detect_scratches(self, image, threshold=None):
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[50:52, 20:120] = 255
        return mask

    def restore(self, image, with_scratch=True, mask=None, threshold=None, fill=None):
        self.calls.append((with_scratch, mask is not None, fill))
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
        mask, source = detect_damage(photo(), {"detector": "model", "conf": 0.3, "sensitivity": 0.5},
                                     FakeRestorer(), FakeYolo())
        self.assertEqual(source, f"{MODEL_NAME}+damage_seg_v2")
        self.assertTrue(mask[51, 60] and mask[151, 60])  # both models' damage
        self.assertTrue(mask[48, 60] and mask[153, 60])  # grown around each
        only_ms, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5}, FakeRestorer())
        self.assertEqual(source, MODEL_NAME)
        self.assertFalse(only_ms[151, 60])
        _, source = detect_damage(photo(), {"detector": "model", "sensitivity": 0.5}, None, FakeYolo())
        self.assertEqual(source, "damage_seg_v2")

    def test_default_fill_is_inpainting(self):
        fake = FakeRestorer()
        result = restore(photo(), {"contrast": {}, "repair": {}}, old_photo_model=fake, damage_model=FakeYolo())
        self.assertEqual([s.key for s in result.steps], ["repair", "contrast"])
        self.assertEqual(fake.calls, [])  # the network is not run
        info = result.settings()["repair"]
        self.assertEqual((info["fill"], info["radius"], info["conf"]), ("telea", 5, 0.3))
        self.assertGreater(info["masked_ratio"], 0)
        self.assertFalse((result.steps[0].image == photo()).all())

    def test_network_fill(self):
        fake = FakeRestorer()
        result = restore(photo(), {"repair": {"method": "model"}}, old_photo_model=fake)
        self.assertEqual(fake.calls, [(True, True, "full")])  # whole network output, with the detected mask
        self.assertEqual(result.settings()["repair"]["fill"], "model")
        self.assertTrue((result.steps[0].image == 255 - photo()).all())
        # without the network files the same request inpaints
        result = restore(photo(), {"repair": {"method": "model"}}, old_photo_model=None, damage_model=FakeYolo())
        self.assertEqual(result.settings()["repair"]["fill"], "telea")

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

    def test_blend_keeps_undamaged_pixels(self):
        image = photo()
        restored = np.clip(image.astype(int) + 40, 0, 255).astype(np.uint8)  # brighter everywhere
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[100:104, 50:250] = 255
        out = blend_into(image, restored, mask)
        self.assertTrue((out[:80] == image[:80]).all())  # far from the damage: untouched
        # inside, the restored pixels are colour-matched back to the photo (no +40 jump)
        self.assertLess(np.abs(out[101, 60:240].astype(int) - image[101, 60:240]).mean(), 20)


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
