"""Photo restoration dashboard tests with Streamlit's AppTest (no browser).

History tests use a throw-away PostgreSQL schema through a temporary config (ALPR_CONFIG).
"""

import os
import tempfile
import unittest
import uuid
from pathlib import Path

import psycopg
import yaml
from psycopg import sql
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
APP = str(ROOT_DIR / "app" / "dashboard.py")
CONFIG = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
TEST_URL = os.environ.get("ALPR_TEST_DATABASE_URL") or os.environ.get("ALPR_DATABASE_URL")


def button(at, label):
    return next(b for b in at.button if b.label == label)


def image_captions(at):
    return [img.caption for element in at.get("image") for img in element.proto.imgs]


OLD_PHOTO_DIR = ROOT_DIR / CONFIG["restoration"]["old_photo_model"]["weights_dir"]
MODEL_READY = all((OLD_PHOTO_DIR / name).is_file() for name in
                  ("VAE_A_quality.pth", "VAE_B_scratch.pth", "mapping_Patch_Attention.pth", "scratch_detection.pth"))


class RestorationDashboardTest(unittest.TestCase):
    def setUp(self):
        self.saved = os.environ.get("ALPR_CONFIG")
        self.tmp = tempfile.TemporaryDirectory()
        self.write_config()

    def write_config(self, old_photo_dir=None, detector_weights=None):
        config = yaml.safe_load(yaml.safe_dump(CONFIG))
        config["database"]["url_env"] = "ALPR_DASHBOARD_NO_DB"  # not set: no history in these tests
        if detector_weights is not None:
            config["restoration"]["damage_detector"]["weights"] = str(detector_weights)
        if old_photo_dir is not None:
            config["restoration"]["old_photo_model"]["weights_dir"] = str(old_photo_dir)
        path = Path(self.tmp.name) / "config.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        os.environ["ALPR_CONFIG"] = str(path)

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("ALPR_CONFIG", None)
        else:
            os.environ["ALPR_CONFIG"] = self.saved
        self.tmp.cleanup()

    def start(self):
        at = AppTest.from_file(APP, default_timeout=300)
        at.run()
        at.sidebar.radio[0].set_value("Ảnh mẫu").run()
        return at

    def test_sample_photo_is_analyzed(self):
        at = self.start()
        self.assertEqual(at.exception, [])
        self.assertEqual([t.label for t in at.tabs][:2], ["Phục chế ảnh", "Lịch sử"])
        labels = {m.label for m in at.metric}
        self.assertTrue({"Độ nét", "Nhiễu", "Loại ảnh", "Dải sáng", "Lệch màu", "Vết xước"} <= labels)
        self.assertTrue({c.label for c in at.checkbox} >= {"Sửa vết xước", "Khử nhiễu", "Làm nét"})
        self.assertTrue(any("ALPR_DATABASE_URL" in i.value for i in at.info))  # history tab without database

    def test_evaluation_mode_restores_and_reports_metrics(self):
        at = self.start()
        next(t for t in at.sidebar.toggle if t.label == "Tạo hư hỏng giả lập").set_value(True).run()
        for label in ("Sửa vết xước", "Khử nhiễu", "Cân bằng trắng", "Khôi phục tương phản"):
            next(c for c in at.checkbox if c.label == label).check()
        at.run()
        self.assertEqual(at.exception, [])
        button(at, "Phục chế").click().run()
        self.assertEqual(at.exception, [])
        self.assertTrue(any("Xong trong" in s.value for s in at.success))
        metrics = {m.label: m for m in at.metric}
        self.assertIn("PSNR (dB)", metrics)
        self.assertIn("SSIM", metrics)
        self.assertTrue(float(metrics["SSIM"].delta) > 0)  # restoration improved structure
        self.assertEqual([b.label for b in at.get("download_button")][:1], ["Tải ảnh đã phục chế (PNG)"])

    def test_same_steps_as_before(self):
        at = self.start()
        steps = [c.label for c in at.checkbox if c.key and c.key.startswith("use_")]
        self.assertEqual(steps, ["Sửa vết xước", "Khử nhiễu", "Cân bằng trắng", "Khôi phục tương phản", "Làm nét",
                                 "Tăng độ phân giải"])

    @unittest.skipUnless(MODEL_READY, "pretrained old-photo model not downloaded")
    def test_repair_uses_pretrained_model_by_default(self):
        at = self.start()
        next(t for t in at.sidebar.toggle if t.label == "Tạo hư hỏng giả lập").set_value(True).run()
        next(c for c in at.checkbox if c.label == "Sửa vết xước").check()
        at.run()
        self.assertEqual(at.exception, [])
        detector = next(r for r in at.radio if r.label == "Cách tìm vết hỏng")
        self.assertEqual(detector.value, "model")
        self.assertTrue(detector.options[0].startswith("Mô hình đã huấn luyện (U-Net"))
        self.assertFalse(any(r.label == "Phương pháp vá" for r in at.radio))  # one fill: the hybrid
        self.assertTrue(next(c for c in at.checkbox if c.key == "p_filter").value)  # filter on by default
        self.assertIn("Hạt ảnh trong vùng vá", {s.label for s in at.slider})
        self.assertTrue(any("mô hình U-Net" in c and "IoU" in c for c in image_captions(at)))
        button(at, "Phục chế").click().run()
        self.assertEqual(at.exception, [])
        self.assertTrue(any("detector=scratch_unet_v1" in c.value and "fill=hybrid" in c.value
                            for c in at.caption))
        self.assertIn("IoU vết xước", {m.label for m in at.metric})

        detector.set_value("classical").run()
        self.assertEqual(at.exception, [])
        self.assertTrue(any("cổ điển" in c for c in image_captions(at)))
        self.assertIn("Độ nhạy phát hiện", {s.label for s in at.slider})

    def test_missing_model_falls_back_to_classical(self):
        self.write_config(old_photo_dir=Path(self.tmp.name) / "no_weights", detector_weights=Path(self.tmp.name) / "x.pt")
        at = self.start()
        next(c for c in at.checkbox if c.label == "Sửa vết xước").check()
        at.run()
        self.assertEqual(at.exception, [])
        detector = next(r for r in at.radio if r.label == "Cách tìm vết hỏng")
        self.assertEqual(detector.value, "classical")
        self.assertTrue(any("scratch_detection.pth" in c.value for c in at.caption))
        self.assertTrue(any("cổ điển" in c for c in image_captions(at)))

    def test_no_step_selected_warns(self):
        at = self.start()
        for box in at.checkbox:
            if box.value:
                box.uncheck()
        at.run()
        self.assertTrue(any("Chưa chọn bước nào" in w.value for w in at.warning))


@unittest.skipUnless(TEST_URL, "needs PostgreSQL")
class RestorationDashboardHistoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        config = yaml.safe_load(yaml.safe_dump(CONFIG))
        config["database"].update(schema=self.schema, url_env="ALPR_RESTORE_TEST_URL")
        config["restoration"]["output_dir"] = str(Path(self.tmp.name) / "restoration")
        path = Path(self.tmp.name) / "config.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        self.saved = {k: os.environ.get(k) for k in ("ALPR_CONFIG", "ALPR_RESTORE_TEST_URL")}
        os.environ.update(ALPR_CONFIG=str(path), ALPR_RESTORE_TEST_URL=TEST_URL)

    def tearDown(self):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.tmp.cleanup()

    def test_restore_saves_to_history_then_delete(self):
        at = AppTest.from_file(APP, default_timeout=300).run()
        at.sidebar.radio[0].set_value("Ảnh mẫu").run()
        next(c for c in at.checkbox if c.label == "Làm nét").check()
        at.run()
        button(at, "Phục chế").click().run()
        self.assertEqual(at.exception, [])
        self.assertTrue(any("đã lưu thành lượt #1" in s.value for s in at.success))
        self.assertTrue(list((Path(self.tmp.name) / "restoration").glob("job_00001/result.png")))

        labels = [b.label for b in at.get("download_button")]
        self.assertIn("Tải CSV lịch sử", labels)
        button(at, "Xóa lượt #1").click().run()
        self.assertEqual(at.exception, [])
        self.assertTrue(any("Chưa có lượt phục chế nào" in i.value for i in at.info))
        self.assertFalse((Path(self.tmp.name) / "restoration" / "job_00001").exists())


if __name__ == "__main__":
    unittest.main()
