"""Damage masks recovered from (pristine, damaged) pairs and hole-free polygons."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.restoration.damage_dataset import polygons_to_mask, yolo_seg_lines
from src.restoration.metrics import mask_iou
from src.restoration.pair_masks import derive_damage_mask, polygons_without_holes

ROOT_DIR = Path(__file__).resolve().parents[1]


def scene(seed=0):
    rng = np.random.default_rng(seed)
    image = cv2.resize(rng.integers(40, 220, (24, 32, 3), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(image, (0, 0), 3)


def age(image, rng):
    """Global, non-linear aging (no local damage): grayscale, sepia, faded, gamma, grain."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    toned = (gray ** 0.7) * 0.75 + 0.15  # non-linear curve + fading
    sepia = np.stack([toned * 0.82, toned * 0.95, toned * 1.05], axis=2) * 255
    return np.clip(sepia + rng.normal(0, 3, sepia.shape[:2])[..., None], 0, 255).astype(np.uint8)


class PairMaskTest(unittest.TestCase):
    def test_global_aging_alone_gives_empty_mask(self):
        pristine = scene()
        mask, info = derive_damage_mask(pristine, age(pristine, np.random.default_rng(1)))
        self.assertLess(info["damaged_fraction"], 0.002)

    def test_local_crack_and_dust_are_found(self):
        pristine = scene(2)
        damaged = age(pristine, np.random.default_rng(3))
        truth = np.zeros(pristine.shape[:2], np.uint8)
        crack = np.array([(30, 40), (200, 160), (330, 150), (600, 420)], np.int32)
        cv2.polylines(damaged, [crack], False, (235, 235, 225), 4, cv2.LINE_AA)
        cv2.polylines(truth, [crack], False, 255, 4)
        for x, y in ((100, 400), (500, 80), (420, 300)):
            cv2.circle(damaged, (x, y), 4, (20, 20, 20), -1)
            cv2.circle(truth, (x, y), 4, 255, -1)
        mask, _ = derive_damage_mask(pristine, damaged)
        self.assertGreater(mask_iou(mask, truth), 0.5)
        self.assertGreater(np.logical_and(mask > 0, truth > 0).sum() / (truth > 0).sum(), 0.8)  # recall

    def test_closed_crack_loop_is_not_filled(self):
        mask = np.zeros((300, 300), np.uint8)
        cv2.circle(mask, (150, 150), 100, 255, 4)  # a ring: the outer contour would fill the disc
        polygons = polygons_without_holes(mask)
        rebuilt = polygons_to_mask(yolo_seg_lines(polygons, 300, 300), 300, 300)
        self.assertEqual(rebuilt[150, 150], 0)  # centre of the ring stays unlabelled
        self.assertGreater(mask_iou(rebuilt, mask), 0.85)


class CombineDatasetsTest(unittest.TestCase):
    def test_combined_yaml_lists_both_datasets(self):
        sys.path.insert(0, str(ROOT_DIR / "scripts"))
        from train_damage_seg import combine_datasets

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("a", "b"):
                (tmp / name).mkdir()
                (tmp / name / "data.yaml").write_text(
                    "path: .\ntrain: train/images\nval: valid/images\nnames:\n  0: damage\n", encoding="utf-8")
            combined = yaml.safe_load(combine_datasets([tmp / "a" / "data.yaml", tmp / "b" / "data.yaml"],
                                                       tmp / "out").read_text(encoding="utf-8"))
            self.assertEqual(len(combined["train"]), 2)
            self.assertTrue(all(Path(p).is_absolute() for p in combined["train"] + combined["val"]))
            self.assertEqual(combined["names"], {0: "damage"})
            # Same number of classes, different name (old "scratch" export): accepted, first names kept.
            (tmp / "b" / "data.yaml").write_text("path: .\ntrain: t\nval: v\nnames:\n  0: scratch\n", encoding="utf-8")
            renamed = yaml.safe_load(combine_datasets([tmp / "a" / "data.yaml", tmp / "b" / "data.yaml"],
                                                      tmp / "out").read_text(encoding="utf-8"))
            self.assertEqual(renamed["names"], {0: "damage"})
            # A different number of classes is a real mismatch.
            (tmp / "b" / "data.yaml").write_text("path: .\ntrain: t\nval: v\nnames:\n  0: a\n  1: b\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                combine_datasets([tmp / "a" / "data.yaml", tmp / "b" / "data.yaml"], tmp / "out")
            # --repeat lists a training folder several times, never the validation folder.
            (tmp / "b" / "data.yaml").write_text("path: .\ntrain: t\nval: v\nnames:\n  0: damage\n", encoding="utf-8")
            repeated = yaml.safe_load(combine_datasets([tmp / "a" / "data.yaml", tmp / "b" / "data.yaml"],
                                                       tmp / "out", [1, 3]).read_text(encoding="utf-8"))
            self.assertEqual((len(repeated["train"]), len(repeated["val"])), (4, 2))


if __name__ == "__main__":
    unittest.main()
