"""RestorationStorage tests in a throw-away PostgreSQL schema (needs ALPR_TEST_DATABASE_URL or ALPR_DATABASE_URL)."""

import csv
import io
import os
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql

from src.restoration.pipeline import restore
from src.restoration.storage import RestorationStorage

TEST_URL = os.environ.get("ALPR_TEST_DATABASE_URL") or os.environ.get("ALPR_DATABASE_URL")


@unittest.skipUnless(TEST_URL, "set ALPR_TEST_DATABASE_URL or ALPR_DATABASE_URL to run PostgreSQL tests")
class RestorationStorageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        root = Path(self.tmp.name)
        self.storage = RestorationStorage(TEST_URL, root / "outputs", root, schema=self.schema)
        rng = np.random.default_rng(0)
        self.image = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)

    def tearDown(self):
        self.storage.close()
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.tmp.cleanup()

    def test_save_read_export_delete(self):
        result = restore(self.image, {"repair": {}, "upscale": {"factor": 2}})
        metrics = {"psnr_before": 20.0, "psnr_after": 23.5, "psnr_gain": 3.5, "ssim_before": 0.5,
                   "ssim_after": 0.7, "ssim_gain": 0.2, "mask_iou": 0.3}
        job_id = self.storage.save_job("ảnh cũ.jpg", self.image, result, {"sharpness": 10.0},
                                       synthetic={"seed": 1}, metrics=metrics, clean=self.image, device="test")
        job = self.storage.job(job_id)
        self.assertEqual((job["source_name"], job["width"], job["output_width"]), ("ảnh cũ.jpg", 80, 160))
        self.assertEqual(list(job["steps"]), ["repair", "upscale"])
        self.assertEqual(set(job["step_ms"]), {"repair", "upscale"})
        self.assertEqual(job["metrics"]["psnr_gain"], 3.5)
        self.assertFalse(Path(job["job_dir"]).is_absolute())

        files = self.storage.files(job)
        self.assertTrue(files.original.is_file() and files.result.is_file())
        self.assertIsNotNone(files.mask)
        self.assertIsNotNone(files.clean)

        rows = list(csv.DictReader(io.StringIO(self.storage.export_csv().decode("utf-8-sig"))))
        self.assertEqual((rows[0]["source_name"], rows[0]["psnr_gain"], rows[0]["steps"]),
                         ("ảnh cũ.jpg", "3.5", "repair > upscale"))

        self.assertTrue(self.storage.delete_job(job_id))
        self.assertIsNone(self.storage.job(job_id))
        self.assertFalse(files.original.parent.exists())  # images deleted too
        self.assertFalse(self.storage.delete_job(job_id))

    def test_job_without_mask_or_metrics(self):
        result = restore(self.image, {"sharpen": {}})
        job = self.storage.job(self.storage.save_job("a.png", self.image, result, {}))
        self.assertIsNone(job["metrics"])
        self.assertIsNone(self.storage.files(job).mask)


if __name__ == "__main__":
    unittest.main()
