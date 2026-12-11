"""Streamlit dashboard for the VN ALPR traffic counter (FR-01, FR-02, FR-04, FR-09, FR-11, FR-12).

Run from the project folder:
    python -m streamlit run app/dashboard.py
(set ALPR_CONFIG to use a config file other than configs/config.yaml)

Tab "Xử lý video": choose a source (file, upload, webcam, RTSP), place the counting
line on a preview frame, start/stop processing and watch the annotated video with
live counts and the latest crossings.
Tab "Lịch sử & báo cáo": past sessions from PostgreSQL, counts per direction and
vehicle class, the events with their plates and evidence images, CSV download.
"""

from __future__ import annotations

import copy
import csv
import io
import os
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src  # noqa: E402,F401  (sets thread settings before torch/paddle are imported)

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from src.input.video_source import VideoSource, VideoSourceError  # noqa: E402
from src.visualization.annotator import Annotator  # noqa: E402

# Another config file (e.g. one per camera) can be chosen with the ALPR_CONFIG environment variable.
CONFIG_PATH = Path(os.environ.get("ALPR_CONFIG") or ROOT_DIR / "configs" / "config.yaml")
RAW_DIR = ROOT_DIR / "data" / "raw"
UPLOAD_DIR = RAW_DIR / "uploads"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov")
# Categorical slots 1-2 of the validated chart palette: positive direction, negative direction.
DIRECTION_COLORS = ["#257de0", "#f47230"]
STATUS_LABELS = {"confirmed": "Chắc chắn", "uncertain": "Chưa chắc", "unread": "Không đọc được",
                 "pending": "Đang chờ"}
SESSION_STATUS = {"running": "Đang chạy", "completed": "Hoàn tất", "stopped": "Đã dừng", "failed": "Lỗi"}


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@st.cache_resource(show_spinner="Đang nạp mô hình (lần đầu có thể mất khoảng 30 giây)...")
def get_pipeline():
    """Load the models once per dashboard process; plate/OCR models only if available."""
    import importlib.util

    from src.pipeline import TrafficPipeline

    config = load_config()
    detect_plates = (ROOT_DIR / config["paths"]["plate_model"]).is_file()
    read_plates = detect_plates and importlib.util.find_spec("paddleocr") is not None
    return TrafficPipeline.load(config, ROOT_DIR, detect_plates=detect_plates, read_plates=read_plates)


def database_configured(config: dict) -> bool:
    return bool(os.environ.get(config.get("database", {}).get("url_env", "ALPR_DATABASE_URL")))


# ---------------------------------------------------------------------- source selection


def choose_source(config: dict) -> tuple[dict | None, str | None]:
    """Sidebar controls; returns (input config for this run, preview key) or (None, None)."""
    st.sidebar.header("Nguồn đầu vào")
    mode = st.sidebar.radio("Loại nguồn", ["File video", "Tải video lên", "Webcam", "RTSP"], label_visibility="collapsed")
    input_config = copy.deepcopy(config["input"])
    if mode == "File video":
        files = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        if not files:
            st.sidebar.info("Chưa có video trong data/raw/. Hãy chép video vào đó hoặc dùng mục Tải video lên.")
            return None, None
        choice = st.sidebar.selectbox("Video", files, format_func=lambda p: p.relative_to(RAW_DIR).as_posix())
        input_config.update(mode="video", video_path=str(choice))
        return input_config, f"video:{choice}"
    if mode == "Tải video lên":
        upload = st.sidebar.file_uploader("Chọn video", type=[e.lstrip(".") for e in VIDEO_EXTENSIONS])
        if upload is None:
            return None, None
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / Path(upload.name).name
        if not target.is_file() or target.stat().st_size != upload.size:
            target.write_bytes(upload.getbuffer())
        st.sidebar.caption(f"Đã lưu vào data/raw/uploads/{target.name}")
        input_config.update(mode="video", video_path=str(target))
        return input_config, f"video:{target}"
    if mode == "Webcam":
        index = st.sidebar.number_input("Số thứ tự webcam", 0, 10, int(config["input"].get("device_index", 0)))
        input_config.update(mode="webcam", device_index=int(index))
        return input_config, f"webcam:{index}"
    env_name = config["input"].get("rtsp_url_env", "ALPR_RTSP_URL")
    if not os.environ.get(env_name):
        st.sidebar.warning(f"Chưa đặt biến môi trường {env_name} chứa URL RTSP.")
        return None, None
    st.sidebar.caption(f"Đọc URL RTSP từ biến môi trường {env_name}.")
    input_config.update(mode="rtsp")
    return input_config, f"rtsp:{env_name}"


def grab_preview(input_config: dict):
    """First frame of the source (BGR) or None."""
    try:
        with VideoSource.from_config({**input_config, "frame_stride": 1}, ROOT_DIR) as source:
            for frame in source:
                return frame.image
    except VideoSourceError as error:
        st.error(f"Không mở được nguồn: {error}")
    return None


# ---------------------------------------------------------------------- tab: processing


def counting_line_controls(config: dict) -> dict:
    counting = copy.deepcopy(config["counting"])
    st.subheader("Vạch đếm")
    st.caption("Tọa độ tính theo tỉ lệ khung hình (0 = trái/trên, 1 = phải/dưới). Xe đi theo chiều mũi tên "
               "của nhãn nào thì được đếm vào chiều đó.")
    c1, c2, c3, c4 = st.columns(4)
    x1 = c1.slider("Đầu vạch - x", 0.0, 1.0, float(counting["line_start"][0]), 0.01)
    y1 = c2.slider("Đầu vạch - y", 0.0, 1.0, float(counting["line_start"][1]), 0.01)
    x2 = c3.slider("Cuối vạch - x", 0.0, 1.0, float(counting["line_end"][0]), 0.01)
    y2 = c4.slider("Cuối vạch - y", 0.0, 1.0, float(counting["line_end"][1]), 0.01)
    d1, d2 = st.columns(2)
    positive = d1.text_input("Tên chiều theo mũi tên đầu tiên", counting.get("direction_positive", "inbound"))
    negative = d2.text_input("Tên chiều ngược lại", counting.get("direction_negative", "outbound"))
    counting.update(line_start=[x1, y1], line_end=[x2, y2],
                    direction_positive=positive.strip() or "inbound", direction_negative=negative.strip() or "outbound")
    return counting


def processing_tab(config: dict, input_config: dict | None, preview_key: str | None) -> None:
    counting = counting_line_controls(config)
    if counting["line_start"] == counting["line_end"]:
        st.error("Đầu vạch và cuối vạch phải khác nhau.")
        return
    if counting["direction_positive"] == counting["direction_negative"]:
        st.error("Hai chiều đếm phải có tên khác nhau.")
        return

    if input_config is None:
        st.info("Chọn nguồn đầu vào ở thanh bên trái.")
        return

    previews = st.session_state.setdefault("previews", {})
    if preview_key not in previews and input_config["mode"] == "video":
        previews[preview_key] = grab_preview(input_config)
    if input_config["mode"] != "video" and st.button("Lấy khung hình xem trước"):
        previews[preview_key] = grab_preview(input_config)
    preview = previews.get(preview_key)

    st.sidebar.header("Xử lý")
    pipeline = get_pipeline()
    can_plates = pipeline.plate_detector is not None
    can_ocr = pipeline.plate_reader is not None
    detect_plates = st.sidebar.checkbox("Tìm biển số", value=can_plates, disabled=not can_plates,
                                        help=None if can_plates else "Chưa có weights/plate_yolo.pt")
    read_plates = st.sidebar.checkbox("Đọc biển số (OCR)", value=can_ocr and detect_plates,
                                      disabled=not (can_ocr and detect_plates),
                                      help=None if can_ocr else "Chưa cài PaddleOCR")
    db_ok = database_configured(config)
    record = st.sidebar.checkbox("Lưu vào database", value=db_ok, disabled=not db_ok,
                                 help=None if db_ok else "Chưa đặt biến môi trường ALPR_DATABASE_URL")
    stride = st.sidebar.number_input("Xử lý 1 trên N khung hình", 1, 10, int(config["input"].get("frame_stride", 1)),
                                     help="Tăng lên để chạy nhanh hơn trên máy yếu (có thể bỏ sót xe nhanh).")
    max_frames = st.sidebar.number_input("Dừng sau số khung hình (0 = hết video)", 0, 1_000_000, 0, step=100)

    if preview is not None:
        height, width = preview.shape[:2]
        line_preview = Annotator(
            (counting["line_start"][0] * width, counting["line_start"][1] * height),
            (counting["line_end"][0] * width, counting["line_end"][1] * height),
            counting["direction_positive"], counting["direction_negative"],
        ).draw_line_preview(preview)
        video_slot = st.empty()
        video_slot.image(cv2.cvtColor(line_preview, cv2.COLOR_BGR2RGB), caption="Xem trước vạch đếm", width="stretch")
    else:
        video_slot = st.empty()

    start_col, stop_col, _ = st.columns([1, 1, 4])
    start = start_col.button("Bắt đầu", type="primary", width="stretch")
    stop_col.button("Dừng", width="stretch", help="Dừng xử lý; phiên được lưu với trạng thái Đã dừng.")
    metrics_slot = st.empty()
    events_slot = st.empty()

    if start:
        run_config = copy.deepcopy(config)
        run_config["counting"] = counting
        run_config["input"] = {**input_config, "frame_stride": int(stride)}
        run_pipeline(pipeline, run_config, detect_plates, read_plates, record, int(max_frames) or None,
                     video_slot, metrics_slot, events_slot)
    elif pipeline.last_summary is not None:
        show_summary(pipeline.last_summary)


def run_pipeline(pipeline, run_config, detect_plates, read_plates, record, max_frames,
                 video_slot, metrics_slot, events_slot) -> None:
    from src.database.storage import StorageError
    from src.pipeline import PipelineOptions

    try:
        source = VideoSource.from_config(run_config["input"], ROOT_DIR)
    except VideoSourceError as error:
        st.error(f"Lỗi nguồn đầu vào: {error}")
        return
    options = PipelineOptions(detect_plates=detect_plates, read_plates=read_plates, record=record,
                              max_frames=max_frames)
    positive = run_config["counting"]["direction_positive"]
    negative = run_config["counting"]["direction_negative"]
    recent: list[dict] = []
    try:
        with closing(pipeline.run(source, options, run_config)) as results:
            for result in results:
                video_slot.image(cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB), width="stretch")
                for event in result.crossings:
                    vote = result.plate_votes.get(event.track_id)
                    recent.insert(0, {
                        "Thời điểm (s)": round(event.position_seconds, 1), "Track": event.track_id,
                        "Loại xe": event.class_name, "Chiều": event.direction,
                        "Biển số (tạm)": (vote.text if vote is not None and vote.text else "-"),
                    })
                with metrics_slot.container():
                    cols = st.columns(4)
                    cols[0].metric(positive, result.totals.get(positive, 0))
                    cols[1].metric(negative, result.totals.get(negative, 0))
                    cols[2].metric("Tổng", sum(result.totals.values()))
                    cols[3].metric("FPS xử lý", f"{result.fps:.1f}")
                if result.crossings:
                    events_slot.dataframe(pd.DataFrame(recent[:15]), hide_index=True, width="stretch")
    except StorageError as error:
        st.error(f"Lỗi database: {error}. Bỏ chọn 'Lưu vào database' để chạy không lưu.")
        return
    except VideoSourceError as error:
        st.error(f"Lỗi nguồn đầu vào: {error}")
    if pipeline.last_summary is not None:
        show_summary(pipeline.last_summary)


def show_summary(summary) -> None:
    status = SESSION_STATUS.get(summary.status, summary.status)
    text = (f"**Lần chạy gần nhất:** {status} - {summary.processed} khung hình, {summary.fps:.1f} FPS, "
            f"tổng {sum(summary.totals.values())} xe.")
    if summary.session_id is not None:
        text += f" Đã lưu thành phiên #{summary.session_id} (xem tab Lịch sử & báo cáo)."
    (st.error if summary.status == "failed" else st.success)(text + (f" Lỗi: {summary.error}" if
                                                                      summary.status == "failed" else ""))
    rows = []
    for event in summary.events:
        vote = summary.plate_results.get(event.track_id)
        rows.append({"Thời điểm (s)": round(event.position_seconds, 1), "Track": event.track_id,
                     "Loại xe": event.class_name, "Chiều": event.direction,
                     "Biển số": vote.text if vote is not None and vote.text else "-",
                     "Trạng thái biển": STATUS_LABELS.get(vote.status, vote.status) if vote is not None
                     else STATUS_LABELS["unread"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------- tab: history


def rows_to_csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def history_tab(config: dict) -> None:
    from src.database.storage import EventStorage, StorageError

    if not database_configured(config):
        st.info("Chưa đặt biến môi trường ALPR_DATABASE_URL nên chưa xem được lịch sử. Xem hướng dẫn trong README.")
        return
    try:
        storage = EventStorage.from_config(config)
    except StorageError as error:
        st.error(f"Không kết nối được database: {error}")
        return
    try:
        sessions = storage.sessions()
        if not sessions:
            st.info("Chưa có phiên xử lý nào được lưu.")
            return
        session_table = pd.DataFrame([{
            "Phiên": s["id"], "Nguồn": Path(s["source_id"]).name if s["source_id"] else "-",
            "Bắt đầu": s["started_at"], "Trạng thái": SESSION_STATUS.get(s["status"], s["status"]),
            "Số xe": s["event_count"], "Khung hình": s["frames_processed"],
            "FPS": round(s["processing_fps"], 2) if s["processing_fps"] is not None else None,
            "Thiết bị": s["device"],
        } for s in sessions])
        st.subheader("Các phiên xử lý")
        st.dataframe(session_table, hide_index=True, width="stretch")

        session_id = st.selectbox("Chọn phiên", [s["id"] for s in sessions],
                                  format_func=lambda i: f"#{i} - " + str(session_table.loc[
                                      session_table["Phiên"] == i, "Nguồn"].iloc[0]))
        session_config = storage.session_config(session_id) or {}
        counting = session_config.get("counting", {})
        directions = [counting.get("direction_positive"), counting.get("direction_negative")]
        stats = storage.statistics(session_id)
        events = storage.events(session_id)

        st.subheader(f"Thống kê phiên #{session_id}")
        totals = {d: sum(r["vehicles"] for r in stats if r["direction"] == d) for d in directions if d}
        confirmed = sum(r["plates_confirmed"] for r in stats)
        total = sum(r["vehicles"] for r in stats)
        cols = st.columns(len(totals) + 2)
        for col, (direction, value) in zip(cols, totals.items()):
            col.metric(direction, value)
        cols[len(totals)].metric("Tổng số xe", total)
        cols[len(totals) + 1].metric("Biển đọc chắc chắn", f"{confirmed}/{total}" if total else "0")

        if stats:
            frame = pd.DataFrame(stats)
            chart = frame.pivot_table(index="vehicle_class", columns="direction", values="vehicles",
                                      aggfunc="sum", fill_value=0)
            ordered = [d for d in directions if d in chart.columns] + [c for c in chart.columns if c not in directions]
            chart = chart[ordered]
            left, right = st.columns([3, 2])
            left.bar_chart(chart, y=ordered, color=DIRECTION_COLORS[:len(ordered)] if len(ordered) <= 2 else None,
                           stack=False, x_label="Loại xe", y_label="Số xe")
            right.dataframe(frame.rename(columns={
                "direction": "Chiều", "vehicle_class": "Loại xe", "vehicles": "Số xe",
                "plates_confirmed": "Biển chắc chắn", "plates_uncertain": "Biển chưa chắc",
                "plates_unread": "Không đọc được"}), hide_index=True, width="stretch")

        st.subheader("Sự kiện")
        event_table = pd.DataFrame([{
            "ID": e["id"], "Thời điểm": e["occurred_at"], "Giây trong video": round(e["position_seconds"], 1),
            "Track": e["track_id"], "Loại xe": e["vehicle_class"], "Chiều": e["direction"],
            "Biển số": e["plate_text"] or "-", "Trạng thái biển": STATUS_LABELS.get(e["plate_status"], e["plate_status"]),
            "OCR gốc": e["plate_raw"] or "", "Độ tin cậy": e["plate_confidence"], "Số lần đọc": e["plate_observations"],
        } for e in events])
        if events:
            st.dataframe(event_table, hide_index=True, width="stretch")
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("Tải CSV sự kiện", rows_to_csv(events), f"events_session_{session_id}.csv", "text/csv",
                           width="stretch")
        d2.download_button("Tải CSV thống kê", rows_to_csv(stats), f"statistics_session_{session_id}.csv",
                           "text/csv", width="stretch")

        if events:
            st.subheader("Ảnh đối chứng")
            event_id = st.selectbox("Sự kiện", [e["id"] for e in events], format_func=lambda i: next(
                f"#{e['id']} - track {e['track_id']} {e['vehicle_class']} {e['direction']} - {e['plate_text'] or '-'}"
                for e in events if e["id"] == i))
            chosen = next(e for e in events if e["id"] == event_id)
            img_left, img_right = st.columns([3, 1])
            for column, key, caption in ((img_left, "frame_image_path", "Khung hình lúc qua vạch"),
                                         (img_right, "plate_crop_path", "Biển số rõ nhất")):
                path = chosen[key]
                if path and (ROOT_DIR / path if not Path(path).is_absolute() else Path(path)).is_file():
                    column.image(str(ROOT_DIR / path if not Path(path).is_absolute() else path), caption=caption,
                                 width="stretch")
                else:
                    column.caption(f"{caption}: không có ảnh.")

        with st.expander("Cấu hình đã dùng cho phiên này"):
            st.json(session_config, expanded=False)
    finally:
        storage.close()


# ---------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="VN ALPR Traffic Counter", layout="wide")
    st.title("Nhận diện biển số và đếm lưu lượng giao thông")
    config = load_config()
    input_config, preview_key = choose_source(config)
    run_tab, report_tab = st.tabs(["Xử lý video", "Lịch sử & báo cáo"])
    with run_tab:
        processing_tab(config, input_config, preview_key)
    with report_tab:
        history_tab(config)


main()
