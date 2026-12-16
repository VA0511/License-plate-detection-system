"""Streamlit dashboard for old-photo analysis and restoration (docs/restoration-requirements.md).

Run from the project folder:
    python -m streamlit run app/dashboard.py
(set ALPR_CONFIG to use a config file other than configs/config.yaml)

Tab "Phục chế ảnh": upload a photo (or use a sample), see the analysis and the
suggested steps, adjust each step, preview the damage mask (trained model or classical
detector), restore, compare
before/after and every intermediate step, download the result. Evaluation mode
damages a clean photo in a controlled way and reports PSNR/SSIM against it.
Tab "Lịch sử": saved restorations from PostgreSQL, with download, delete and CSV export.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from src.restoration import operations as ops  # noqa: E402
from src.restoration.analysis import analyze_image  # noqa: E402
from src.restoration.damage_model import DamageModel, DetectorSettings  # noqa: E402
from src.restoration.degrade import DegradeParams, degrade  # noqa: E402
from src.restoration.metrics import compare, mask_iou  # noqa: E402
from src.restoration.old_photo_model import OldPhotoRestorer, OldPhotoSettings  # noqa: E402
from src.restoration.pipeline import MODEL_NAME, STEPS, detect_damage, merged_params, model_ready, restore  # noqa: E402,E501

CONFIG_PATH = Path(os.environ.get("ALPR_CONFIG") or ROOT_DIR / "configs" / "config.yaml")
SAMPLE_DIRS = [ROOT_DIR / "data" / "samples"]


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def restoration_config(config: dict) -> dict:
    settings = config.get("restoration", {})
    models_dir = Path(settings.get("models_dir", "weights/restoration"))
    return {
        "max_input_side": int(settings.get("max_input_side", 1600)),
        "models_dir": models_dir if models_dir.is_absolute() else ROOT_DIR / models_dir,
        "thresholds": settings.get("suggestion_thresholds", {}),
        "defaults": settings.get("defaults", {}),
        "old_photo": OldPhotoSettings.from_config(settings.get("old_photo_model"), ROOT_DIR),
        "detector": DetectorSettings.from_config(settings.get("damage_detector"), ROOT_DIR),
    }


@st.cache_resource(show_spinner="Đang tải mô hình phục chế...")
def load_old_photo_model(old_photo: OldPhotoSettings, files: tuple) -> OldPhotoRestorer:
    """One restorer per settings and set of weight files (files: names + mtimes, so new files reload it)."""
    return OldPhotoRestorer(old_photo)


def old_photo_model(settings: dict) -> OldPhotoRestorer | None:
    old_photo = settings["old_photo"]
    if old_photo is None or not old_photo.available:
        return None
    files = tuple(sorted((p.name, p.stat().st_mtime) for p in old_photo.weights_dir.glob("*.pth")))
    try:
        return load_old_photo_model(old_photo, files)
    except Exception as error:
        st.warning(f"Không tải được mô hình phục chế: {error}. Dùng bộ phát hiện cổ điển.")
        return None


@st.cache_resource(show_spinner="Đang tải mô hình phát hiện vết hỏng...")
def load_damage_model(detector: DetectorSettings, modified: float) -> DamageModel:
    return DamageModel(detector)


def damage_model(settings: dict) -> DamageModel | None:
    """Our own trained detector (damage_seg_v2), used together with the Microsoft scratch U-Net."""
    detector = settings["detector"]
    if detector is None or not detector.available:
        return None
    try:
        return load_damage_model(detector, detector.weights.stat().st_mtime)
    except Exception as error:
        st.warning(f"Không tải được mô hình {detector.weights.name}: {error}")
        return None


@st.cache_data(max_entries=16, show_spinner="Đang tìm vết hỏng...")
def damage_mask(image: np.ndarray, detection: tuple, _old_model, _yolo, models_key: tuple):
    """Damage mask + detector name, cached per photo and detection settings (reruns stay fast)."""
    return detect_damage(image, dict(detection), _old_model, _yolo)


def detection_key(params: dict) -> tuple:
    return tuple((k, params.get(k)) for k in ("detector", "conf", "sensitivity"))


def models_key(model, yolo) -> tuple:
    return (model.settings if model else None, yolo.settings if yolo else None)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def sample_images() -> list[Path]:
    import ultralytics

    found = [p for folder in SAMPLE_DIRS if folder.is_dir() for p in sorted(folder.iterdir())
             if p.suffix.lower() in ops.SUPPORTED_EXTENSIONS]
    assets = Path(ultralytics.__file__).parent / "assets"  # always available: bus.jpg, zidane.jpg
    return found + sorted(assets.glob("*.jpg"))


def database_url_set(config: dict) -> bool:
    return bool(os.environ.get(config.get("database", {}).get("url_env", "ALPR_DATABASE_URL")))


# ---------------------------------------------------------------------- input


def choose_input(config: dict, settings: dict):
    """Sidebar: returns (image, name, info, clean_reference, synthetic_params) or Nones."""
    st.sidebar.header("Ảnh đầu vào")
    source = st.sidebar.radio("Nguồn ảnh", ["Tải ảnh lên", "Ảnh mẫu"], label_visibility="collapsed")
    data, name = None, None
    if source == "Tải ảnh lên":
        upload = st.sidebar.file_uploader("Chọn ảnh", type=[e.lstrip(".") for e in ops.SUPPORTED_EXTENSIONS])
        if upload is not None:
            data, name = upload.getvalue(), upload.name
    else:
        samples = sample_images()
        choice = st.sidebar.selectbox("Ảnh mẫu", samples, format_func=lambda p: p.name)
        if choice is not None:
            data, name = choice.read_bytes(), choice.name
    if data is None:
        return None, None, None, None, None
    try:
        image, info = ops.load_image(data, settings["max_input_side"])
    except ops.ImageLoadError as error:
        st.sidebar.error(str(error))
        return None, None, None, None, None
    if info["resized"]:
        st.sidebar.caption(f"Ảnh {info['original_width']}x{info['original_height']} được thu nhỏ còn "
                           f"{info['width']}x{info['height']} để xử lý (max_input_side).")

    st.sidebar.header("Chế độ đánh giá")
    synthetic = st.sidebar.toggle("Tạo hư hỏng giả lập", help="Làm hỏng ảnh này có kiểm soát rồi phục chế, "
                                                               "so với ảnh gốc bằng PSNR/SSIM.")
    if not synthetic:
        return image, name, info, None, None
    params = DegradeParams(
        scratches=st.sidebar.slider("Số vết xước", 0, 40, 12),
        noise_sigma=st.sidebar.slider("Nhiễu hạt", 0.0, 25.0, 8.0, 0.5),
        blur_sigma=st.sidebar.slider("Mờ", 0.0, 3.0, 1.0, 0.1),
        fade=st.sidebar.slider("Phai màu", 0.0, 0.8, 0.35, 0.05),
        yellow_cast=st.sidebar.slider("Ố vàng", 0.0, 1.0, 0.3, 0.05),
        grayscale=st.sidebar.checkbox("Ảnh đen trắng"),
        jpeg_quality=st.sidebar.slider("Chất lượng JPEG", 20, 100, 70, 5),
        seed=int(st.sidebar.number_input("Hạt giống ngẫu nhiên", 0, 10_000, 0)),
    )
    sample = degrade(image, params)
    clean = sample.clean
    if params.grayscale:  # compare against the grayscale version of the clean photo
        clean = cv2.cvtColor(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    st.session_state["synthetic_mask"] = sample.scratch_mask
    return sample.image, f"{name} (giả lập)", info, clean, params


# ---------------------------------------------------------------------- restoration tab


def step_controls(analysis, settings: dict, model: OldPhotoRestorer | None, yolo: DamageModel | None) -> dict:
    """Checkbox + parameters for every step; suggested steps start enabled.

    model: the pretrained old-photo model behind the repair step's "model" option (None: classical only).
    """
    chosen = {}
    for spec in STEPS:
        params = merged_params(spec.key, None, settings["defaults"])
        enabled = st.checkbox(spec.title, value=spec.key in analysis.suggested_steps, key=f"use_{spec.key}",
                              help=spec.description)
        if not enabled:
            continue
        with st.expander(f"Tham số: {spec.title}"):
            if spec.key == "repair":
                trained = model_ready(model) or yolo is not None
                options = ["model", "classical"] if trained else ["classical"]
                names = (["Microsoft"] if model_ready(model) else []) + ([yolo.name] if yolo else [])
                labels = {"model": f"Mô hình đã huấn luyện ({' + '.join(names)})", "classical": "Cổ điển (lọc trung vị)"}
                current = params.get("detector", "model")
                params["detector"] = st.radio("Cách tìm vết hỏng", options, horizontal=True, key="p_detector",
                                              index=options.index(current) if current in options else 0,
                                              format_func=labels.get)
                if not model_ready(model):
                    old_photo = settings["old_photo"]
                    missing = ", ".join(old_photo.missing_files(True)) if old_photo else "restoration.old_photo_model"
                    st.caption(f"Chưa có mô hình ({missing})"
                               + (f" nên chỉ dùng {yolo.name}." if yolo else " nên dùng bộ phát hiện cổ điển."))
                if params["detector"] == "model":
                    params["conf"] = st.slider("Ngưỡng tin cậy", 0.05, 0.9, float(params.get("conf", 0.3)), 0.05,
                                               key="p_conf", help="Thấp hơn: bắt thêm vết mờ/bụi nhỏ nhưng dễ vá nhầm.")
                else:
                    params["sensitivity"] = st.slider("Độ nhạy phát hiện", 0.0, 1.0, float(params["sensitivity"]),
                                                      0.05, key="p_sens",
                                                      help="Cao hơn: bắt được vết mờ hơn nhưng dễ nhầm chi tiết ảnh.")
                methods = ["telea", "ns"] + (["model"] if model_ready(model) else [])
                params["method"] = st.radio(
                    "Phương pháp vá", methods, horizontal=True, key="p_method",
                    index=methods.index(params["method"]) if params["method"] in methods else 0,
                    format_func=lambda m: {"telea": "Telea", "ns": "Navier-Stokes",
                                           "model": "Mạng Microsoft (chậm)"}[m],
                    help="Telea/Navier-Stokes: vá từ vùng xung quanh, vài giây. Mạng Microsoft: dựng lại cả ảnh "
                         "(lấp vết hỏng, giảm nhiễu), khoảng 1-2 phút trên CPU.")
                params["radius"] = st.slider("Bán kính vá (px)", 1, 10, int(params["radius"]), key="p_radius",
                                             disabled=params["method"] == "model")
            elif spec.key == "denoise":
                if spec.key in analysis.suggested_steps:  # start from the strength that fits the measured noise
                    params["strength"] = analysis.denoise_strength
                params["strength"] = st.slider("Mức khử nhiễu", 1.0, 20.0, float(params["strength"]), 0.5,
                                               key=f"p_dn_{params['strength']}",
                                               help="Nên khoảng 1,6 x mức nhiễu đo được; thấp quá thì còn hạt.")
            elif spec.key == "white_balance":
                if analysis.toned:
                    st.caption("Ảnh có tông sepia: cân bằng trắng sẽ làm ảnh thành đen trắng.")
                params["strength"] = st.slider("Mức cân bằng", 0.0, 1.0, float(params["strength"]), 0.05, key="p_wb")
            elif spec.key == "contrast":
                params["stretch"] = st.checkbox("Kéo giãn dải sáng", value=bool(params["stretch"]), key="p_stretch")
                params["clip_limit"] = st.slider("Tương phản cục bộ (CLAHE, 0 = tắt)", 0.0, 4.0,
                                                 float(params["clip_limit"]), 0.1, key="p_clahe")
                params["saturation"] = st.slider("Độ bão hòa màu", 0.5, 2.0, float(params["saturation"]), 0.05,
                                                 key="p_sat")
            elif spec.key == "sharpen":
                params["amount"] = st.slider("Mức làm nét", 0.0, 2.0, float(params["amount"]), 0.05, key="p_amount")
                params["sigma"] = st.slider("Bán kính làm nét", 0.5, 3.0, float(params["sigma"]), 0.1, key="p_sigma")
            elif spec.key == "upscale":
                params["factor"] = st.radio("Hệ số phóng to", [2, 3, 4], horizontal=True, key="p_factor",
                                            index=[2, 3, 4].index(int(params["factor"])))
                model = ops.superres_model_path(settings["models_dir"], params["factor"])
                st.caption("Dùng mô hình FSRCNN." if model.is_file() else
                           f"Chưa có {model.name} trong {settings['models_dir'].name}/ nên dùng nội suy Lanczos.")
        chosen[spec.key] = params
    return chosen


def mask_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[mask > 0] = (0, 0, 255)
    return cv2.addWeighted(overlay, 0.6, image, 0.4, 0)


def restoration_tab(config: dict, settings: dict) -> None:
    image, name, info, clean, synthetic = choose_input(config, settings)
    record = st.sidebar.toggle("Lưu vào lịch sử", value=database_url_set(config), disabled=not database_url_set(config),
                               help=None if database_url_set(config) else "Chưa đặt biến môi trường ALPR_DATABASE_URL")
    st.sidebar.caption(f"Xử lý trên máy {platform.node()}")
    if image is None:
        st.info("Tải một ảnh lên hoặc chọn ảnh mẫu ở thanh bên trái.")
        return

    model, yolo = old_photo_model(settings), damage_model(settings)
    default_repair = merged_params("repair", None, settings["defaults"])
    damage_ratio = None
    if model_ready(model) or yolo is not None:  # the trained detectors decide whether to suggest repair
        default_mask, _ = damage_mask(image, detection_key({**default_repair, "detector": "model"}), model, yolo,
                                      models_key(model, yolo))
        damage_ratio = float(np.count_nonzero(default_mask)) / default_mask.size
    analysis = analyze_image(image, settings["thresholds"], damage_ratio=damage_ratio)
    left, right = st.columns([3, 2])
    left.image(bgr_to_rgb(image), caption=f"{name} - {image.shape[1]}x{image.shape[0]}", width="stretch")
    with right:
        st.subheader("Phân tích ảnh")
        c1, c2, c3 = st.columns(3)
        c1.metric("Độ nét", f"{analysis.sharpness:.0f}")
        c2.metric("Nhiễu", f"{analysis.noise_sigma:.1f}")
        c3.metric("Loại ảnh", "Đen trắng" if analysis.grayscale else "Màu")
        c4, c5, c6 = st.columns(3)
        c4.metric("Dải sáng", f"{analysis.lightness_range:.0f}")
        c5.metric("Lệch màu", f"{analysis.color_cast:.1f}")
        c6.metric("Vết xước", f"{analysis.scratch_ratio * 100:.2f}%")
        if analysis.suggestions:
            st.markdown("**Gợi ý:**\n" + "\n".join(f"- {s.reason}" for s in analysis.suggestions))
        else:
            st.markdown("**Không phát hiện vấn đề rõ rệt.** Bạn vẫn có thể bật các bước bên dưới.")
        for note in analysis.notes:
            st.caption(note)

    st.subheader("Các bước phục chế")
    chosen = step_controls(analysis, settings, model, yolo)
    mask, mask_source = None, "given"
    if "repair" in chosen:
        mask, mask_source = damage_mask(image, detection_key(chosen["repair"]), model, yolo, models_key(model, yolo))
        source = "cổ điển" if mask_source == "classical" else "mô hình " + mask_source.replace(MODEL_NAME, "Microsoft")
        caption = f"Vùng sẽ được vá (đỏ, {source}): {np.count_nonzero(mask) / mask.size * 100:.2f}% ảnh"
        if clean is not None:
            caption += f" - IoU với vết xước thật: {mask_iou(mask, st.session_state['synthetic_mask']):.2f}"
        st.image(bgr_to_rgb(mask_overlay(image, mask)), caption=caption, width="stretch")

    if not chosen:
        st.warning("Chưa chọn bước nào.")
        return
    if st.button("Phục chế", type="primary"):
        progress = st.progress(0.0, text="Đang phục chế...")
        keys = list(chosen)
        result = restore(image, chosen, mask=mask, mask_source=mask_source, models_dir=settings["models_dir"],
                         old_photo_model=model, damage_model=yolo,
                         progress=lambda key: progress.progress(keys.index(key) / len(keys),
                                                                text=f"Đang chạy: {key}"))
        progress.empty()
        metrics = None
        if clean is not None:
            metrics = compare(image, result.final, clean)
            if result.mask is not None:
                metrics["mask_iou"] = round(mask_iou(result.mask, st.session_state["synthetic_mask"]), 4)
        job_id = None
        if record:
            job_id = save_to_history(config, name, image, result, analysis, synthetic, metrics, clean)
        st.session_state["last_result"] = (hashlib.sha1(image.tobytes()).hexdigest(), result, metrics, job_id)

    last = st.session_state.get("last_result")
    if last is not None and last[0] == hashlib.sha1(image.tobytes()).hexdigest():
        show_result(image, *last[1:], clean=clean)


def show_result(image: np.ndarray, result, metrics: dict | None, job_id: int | None, clean=None) -> None:
    st.subheader("Kết quả")
    summary = f"Xong trong {result.total_milliseconds / 1000:.2f} giây - {result.final.shape[1]}x{result.final.shape[0]}"
    if job_id is not None:
        summary += f" - đã lưu thành lượt #{job_id}"
    st.success(summary)
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("PSNR (dB)", f"{metrics['psnr_after']:.2f}", f"{metrics['psnr_gain']:+.2f}")
        m2.metric("SSIM", f"{metrics['ssim_after']:.3f}", f"{metrics['ssim_gain']:+.3f}")
        if "mask_iou" in metrics:
            m3.metric("IoU vết xước", f"{metrics['mask_iou']:.2f}")
    before, after = st.columns(2)
    before.image(bgr_to_rgb(image), caption="Trước", width="stretch")
    after.image(bgr_to_rgb(result.final), caption="Sau", width="stretch")
    if clean is not None:
        st.image(bgr_to_rgb(clean), caption="Ảnh gốc chưa hỏng (để so sánh)", width="stretch")
    st.download_button("Tải ảnh đã phục chế (PNG)", ops.encode_png(result.final), "phuc_che.png", "image/png")

    titles = {spec.key: spec.title for spec in STEPS}
    tabs = st.tabs([f"{titles[s.key]} ({s.milliseconds:.0f} ms)" for s in result.steps])
    previous = image
    for tab, step in zip(tabs, result.steps):
        with tab:
            a, b = st.columns(2)
            a.image(bgr_to_rgb(previous), caption="Trước bước này", width="stretch")
            b.image(bgr_to_rgb(step.image), caption="Sau bước này", width="stretch")
            st.caption(", ".join(f"{k}={v}" for k, v in {**step.params, **step.info}.items()))
        previous = step.image


def save_to_history(config, name, image, result, analysis, synthetic, metrics, clean) -> int | None:
    from src.restoration.storage import StorageError
    from src.restoration.storage import RestorationStorage

    try:
        with RestorationStorage.from_config(config, ROOT_DIR) as storage:
            return storage.save_job(name, image, result, analysis.to_dict(),
                                    synthetic.to_dict() if synthetic else None, metrics, clean,
                                    device=platform.node())
    except (StorageError, OSError) as error:
        st.error(f"Không lưu được vào lịch sử: {error}")
        return None


# ---------------------------------------------------------------------- history tab


def history_tab(config: dict) -> None:
    from src.restoration.storage import StorageError
    from src.restoration.storage import RestorationStorage

    if not database_url_set(config):
        st.info("Chưa đặt biến môi trường ALPR_DATABASE_URL nên chưa có lịch sử. Xem hướng dẫn trong README.")
        return
    try:
        storage = RestorationStorage.from_config(config, ROOT_DIR)
    except StorageError as error:
        st.error(f"Không kết nối được database: {error}")
        return
    with storage:
        jobs = storage.jobs()
        if not jobs:
            st.info("Chưa có lượt phục chế nào được lưu.")
            return
        table = pd.DataFrame([{
            "Lượt": j["id"], "Thời điểm": j["created_at"], "Ảnh": j["source_name"],
            "Kích thước": f"{j['width']}x{j['height']}", "Các bước": " > ".join(j["steps"]),
            "Thời gian (s)": round(j["total_ms"] / 1000, 2),
            "PSNR +dB": (j["metrics"] or {}).get("psnr_gain"), "SSIM +": (j["metrics"] or {}).get("ssim_gain"),
        } for j in jobs])
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Tải CSV lịch sử", storage.export_csv(), "lich_su_phuc_che.csv", "text/csv")

        job_id = st.selectbox("Xem lượt", [j["id"] for j in jobs],
                              format_func=lambda i: f"#{i} - " + next(j["source_name"] for j in jobs if j["id"] == i))
        job = storage.job(job_id)
        files = storage.files(job)
        a, b = st.columns(2)
        for column, path, caption in ((a, files.original, "Trước"), (b, files.result, "Sau")):
            if path.is_file():
                column.image(str(path), caption=caption, width="stretch")
            else:
                column.caption(f"{caption}: không tìm thấy ảnh ({path}).")
        if files.result.is_file():
            st.download_button("Tải ảnh kết quả", files.result.read_bytes(), f"phuc_che_{job_id}.png", "image/png")
        with st.expander("Chi tiết: phân tích, các bước, chỉ số"):
            st.json({"analysis": job["analysis"], "steps": job["steps"], "step_ms": job["step_ms"],
                     "metrics": job["metrics"], "synthetic": job["synthetic"]}, expanded=False)
        if st.button(f"Xóa lượt #{job_id}", help="Xóa bản ghi và các ảnh của lượt này."):
            storage.delete_job(job_id)
            st.success(f"Đã xóa lượt #{job_id}.")
            st.rerun()


# ---------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="Phục chế ảnh cũ", layout="wide")
    st.title("Phân tích và phục chế ảnh cũ")
    config = load_config()
    settings = restoration_config(config)
    restore_tab, history = st.tabs(["Phục chế ảnh", "Lịch sử"])
    with restore_tab:
        restoration_tab(config, settings)
    with history:
        history_tab(config)


main()
