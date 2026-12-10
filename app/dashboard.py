from pathlib import Path

import streamlit as st
import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"

st.set_page_config(page_title="VN ALPR Traffic Counter", layout="wide")
st.title("Nhận diện biển số và đếm lưu lượng giao thông")
st.caption("Bộ khung giao diện — pipeline video sẽ được bổ sung ở các bước tiếp theo.")

with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

left, right = st.columns(2)
with left:
    st.subheader("Nguồn đầu vào")
    st.write(f"Chế độ: `{config['input']['mode']}`")
    st.write(f"Video: `{config['input']['video_path']}`")
    st.info("Chưa có module đọc video/camera trong bộ khung hiện tại.")

with right:
    st.subheader("Trọng số mô hình")
    for label, config_key in (
        ("Phát hiện phương tiện", "vehicle_model"),
        ("Phát hiện biển số", "plate_model"),
    ):
        model_path = ROOT_DIR / config["paths"][config_key]
        status = "Đã có" if model_path.is_file() else "Chưa có"
        configured_path = config["paths"][config_key]
        st.write(f"{label}: **{status}** — `{configured_path}`")

st.subheader("Bộ đếm")
st.json(
    {
        "line_start": config["counting"]["line_start"],
        "line_end": config["counting"]["line_end"],
        "direction_positive": config["counting"]["direction_positive"],
        "direction_negative": config["counting"]["direction_negative"],
    }
)

with st.expander("Xem cấu hình đầy đủ"):
    st.code(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), language="yaml")
