import unittest
from pathlib import Path

import numpy as np

from src.restoration.damage_dataset import (
    group_of, mask_to_polygons, polygons_to_mask, random_params, split_groups, stroke_label_lines, yolo_seg_lines)
from src.restoration.degrade import DegradeParams, degrade
from src.restoration.metrics import mask_iou


class DamageDatasetTest(unittest.TestCase):
    def test_group_is_person_name_for_roboflow_face_files(self):
        self.assertEqual(group_of(Path("Bui_Anh_Chung_000034_jpg.rf.c532e461bc61.jpg")), "Bui_Anh_Chung")
        self.assertEqual(group_of(Path("Nguyen_Duy_-nha_tho-_000008_jpg.rf.ab.jpg")), "Nguyen_Duy_-nha_tho-")
        self.assertEqual(group_of(Path("family_photo.png")), "family_photo")  # no match -> file stem
        self.assertEqual(group_of(Path("x_000001.jpg"), pattern=None), "x_000001")

    def test_split_keeps_each_group_in_one_split(self):
        groups = [f"person_{i}" for i in range(40)]
        assignment = split_groups(groups * 3, valid=0.15, test=0.15, seed=1)
        self.assertEqual(set(assignment), set(groups))
        counts = {s: sum(1 for v in assignment.values() if v == s) for s in ("train", "valid", "test")}
        self.assertEqual(counts, {"train": 28, "valid": 6, "test": 6})
        self.assertEqual(assignment, split_groups(groups, 0.15, 0.15, 1))  # reproducible

    def test_random_params_vary_and_some_have_no_scratches(self):
        rng = np.random.default_rng(0)
        params = [random_params(rng, seed=i) for i in range(200)]
        self.assertTrue(10 <= sum(p.scratches == 0 for p in params) <= 35)
        self.assertGreater(len({p.jpeg_quality for p in params}), 20)
        self.assertTrue(any(p.grayscale for p in params) and not all(p.grayscale for p in params))

    def test_stroke_labels_match_the_drawn_scratches(self):
        clean = np.full((200, 300, 3), 120, np.uint8)
        sample = degrade(clean, DegradeParams(scratches=15, noise_sigma=0, blur_sigma=0, fade=0, yellow_cast=0,
                                              jpeg_quality=100, seed=3))
        lines = stroke_label_lines(sample.scratch_strokes, 300, 200)
        self.assertGreaterEqual(len(lines), 15)
        self.assertTrue(all(line.startswith("0 ") for line in lines))
        values = np.array([float(v) for line in lines for v in line.split()[1:]])
        self.assertTrue(((values >= 0) & (values <= 1)).all())
        self.assertGreater(mask_iou(polygons_to_mask(lines, 300, 200), sample.scratch_mask), 0.8)

    def test_crossing_scratches_do_not_fill_the_enclosed_area(self):
        # Three strokes forming a triangle: the union's outer contour would fill its inside.
        triangle = [(np.array([(50, 150), (150, 30)]), 3), (np.array([(150, 30), (250, 150)]), 3),
                    (np.array([(250, 150), (50, 150)]), 3)]
        per_stroke = polygons_to_mask(stroke_label_lines(triangle, 300, 200), 300, 200)
        self.assertEqual(per_stroke[110, 150], 0)  # inside of the triangle stays unlabelled
        union = np.zeros((200, 300), np.uint8)
        for points, thickness in triangle:
            import cv2
            cv2.polylines(union, [points.astype(np.int32)], False, 255, thickness)
        filled = polygons_to_mask(yolo_seg_lines(mask_to_polygons(union), 300, 200), 300, 200)
        self.assertEqual(filled[110, 150], 255)  # the old union approach did fill it


if __name__ == "__main__":
    unittest.main()
