"""Dashboard tests with Streamlit's AppTest (no browser).

The processing/history tests use a throw-away PostgreSQL schema and a temporary
config (via ALPR_CONFIG), so real data is never touched.
"""

import os
import shutil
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
MODELS_READY = (ROOT_DIR / CONFIG["paths"]["vehicle_model"]).is_file()


class DashboardSmokeTest(unittest.TestCase):
    def test_page_renders_without_errors(self):
        at = AppTest.from_file(APP, default_timeout=300).run()
        self.assertEqual(at.exception, [])
        self.assertEqual([t.label for t in at.tabs], ["Xử lý video", "Lịch sử & báo cáo"])
        self.assertEqual(at.sidebar.radio[0].options, ["File video", "Tải video lên", "Webcam", "RTSP"])
        self.assertEqual(len(at.slider), 4)


@unittest.skipUnless(TEST_URL and MODELS_READY, "needs PostgreSQL and the vehicle model")
class DashboardRunTest(unittest.TestCase):
    def setUp(self):
        from tests.test_integration_counter import make_moving_bus_video

        self.tmp = tempfile.TemporaryDirectory()
        self.schema = f"alpr_test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        # The dashboard lists videos under data/raw/; use a uniquely named sub-folder and remove it afterwards.
        self.video_dir = ROOT_DIR / "data" / "raw" / f"_dashboard_test_{uuid.uuid4().hex[:6]}"
        self.video_dir.mkdir(parents=True)
        self.video = self.video_dir / "bus.mp4"
        make_moving_bus_video(self.video)
        config = yaml.safe_load(yaml.safe_dump(CONFIG))
        config["database"].update(schema=self.schema, url_env="ALPR_DASHBOARD_TEST_URL")
        config["paths"]["output_dir"] = str(Path(self.tmp.name) / "outputs")
        config_path = Path(self.tmp.name) / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        self.saved_env = {k: os.environ.get(k) for k in ("ALPR_CONFIG", "ALPR_DASHBOARD_TEST_URL")}
        os.environ.update(ALPR_CONFIG=str(config_path), ALPR_DASHBOARD_TEST_URL=TEST_URL)

    def tearDown(self):
        for key, value in self.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.video_dir, ignore_errors=True)
        with psycopg.connect(TEST_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.tmp.cleanup()

    def test_process_video_then_see_it_in_history(self):
        at = AppTest.from_file(APP, default_timeout=900).run()
        self.assertEqual(at.exception, [])
        at.sidebar.selectbox[0].select(self.video).run()
        self.assertEqual(at.exception, [])
        for box in at.sidebar.checkbox:  # keep the test fast: no plate detection / OCR
            if box.label in ("Tìm biển số", "Đọc biển số (OCR)"):
                box.uncheck()
        at.run()
        record = next(b for b in at.sidebar.checkbox if b.label == "Lưu vào database")
        self.assertTrue(record.value)

        next(b for b in at.button if b.label == "Bắt đầu").click().run()
        self.assertEqual(at.exception, [])
        success = " ".join(s.value for s in at.success)
        self.assertIn("Hoàn tất", success)
        self.assertIn("tổng 1 xe", success)
        self.assertIn("phiên #1", success)

        # History tab: the run is listed with its statistics and events.
        self.assertTrue(any("Thống kê phiên #1" in s.value for s in at.subheader))
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics.get("Tổng số xe"), "1")
        self.assertEqual(metrics.get(CONFIG["counting"]["direction_positive"]), "1")
        self.assertEqual([b.label for b in at.get("download_button")][:2], ["Tải CSV sự kiện", "Tải CSV thống kê"])


if __name__ == "__main__":
    unittest.main()
