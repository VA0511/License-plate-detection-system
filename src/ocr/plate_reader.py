"""OCR engine adapter for license-plate crops (FR-06).

``PaddlePlateReader`` runs PaddleOCR's text detection and text recognition models
separately instead of the all-in-one ``PaddleOCR`` pipeline, because each model
needs its own CPU setting: on PaddlePaddle 3.3 the oneDNN (MKLDNN) accelerator
crashes the detection model but makes recognition ~5x faster. If a model fails
with oneDNN enabled, it is reloaded without it automatically.

Reading steps for one plate crop:
1. ``prepare_crop`` (upscale small crops, add a border);
2. detect text boxes; group them into rows (two rows for a two-line plate);
3. recognize every box in one batch; join the pieces of each row left to right.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from src.ocr.preprocessor import crop_text_region, group_lines, prepare_crop

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlateReading:
    lines: tuple[str, ...]
    """Recognized text per row, top to bottom."""
    line_scores: tuple[float, ...]
    confidence: float
    """Confidence of the weakest row (0 when nothing was read)."""

    @property
    def raw(self) -> str:
        return " / ".join(self.lines)


EMPTY_READING = PlateReading((), (), 0.0)


class PlateReader(Protocol):
    def read(self, crop: np.ndarray) -> PlateReading: ...


def resolve_paddle_device(value) -> str | None:
    """Map the project's inference.device to a PaddlePaddle device string (None = Paddle's default)."""
    if value is None or str(value).lower() == "auto":
        return None
    if str(value).lower() == "cpu":
        return "cpu"
    if str(value).isdigit():
        return f"gpu:{value}"
    return str(value).replace("cuda", "gpu")


def _torch_threads() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.get_num_threads()


def _restore_torch_threads(threads: int | None) -> None:
    if threads is None:
        return
    import torch

    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)


def _warmup_image() -> np.ndarray:
    image = np.full((48, 180, 3), 235, dtype=np.uint8)
    cv2.putText(image, "51F-123.45", (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return image


class PaddlePlateReader:
    """Read plate text with PaddleOCR detection + recognition models."""

    def __init__(
        self,
        detection_model: str = "PP-OCRv5_mobile_det",
        recognition_model: str = "en_PP-OCRv5_mobile_rec",
        device: str | None = None,
        detection_enable_mkldnn: bool = False,
        recognition_enable_mkldnn: bool = True,
        minimum_piece_score: float = 0.3,
    ) -> None:
        # Skip PaddleX's online model-source check on every start (models are cached after the first download).
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        torch_threads = _torch_threads()
        from paddleocr import TextDetection, TextRecognition

        self.device = device
        self.minimum_piece_score = float(minimum_piece_score)
        warmup = _warmup_image()
        self.detector, self.detection_mkldnn = self._load(TextDetection, detection_model, detection_enable_mkldnn, warmup)
        self.recognizer, self.recognition_mkldnn = self._load(TextRecognition, recognition_model,
                                                              recognition_enable_mkldnn, warmup)
        # Loading Paddle drops PyTorch to 1 CPU thread, which slows the YOLO models ~1.5x; restore it.
        _restore_torch_threads(torch_threads)

    @classmethod
    def from_config(cls, config: dict) -> "PaddlePlateReader":
        ocr = config.get("ocr", {})
        engine = ocr.get("engine", "paddleocr")
        if engine != "paddleocr":
            raise ValueError(f"Unsupported OCR engine '{engine}'; only 'paddleocr' is implemented.")
        return cls(
            detection_model=ocr.get("text_detection_model", "PP-OCRv5_mobile_det"),
            recognition_model=ocr.get("text_recognition_model", "en_PP-OCRv5_mobile_rec"),
            device=resolve_paddle_device(config.get("inference", {}).get("device")),
            detection_enable_mkldnn=ocr.get("detection_enable_mkldnn", False),
            recognition_enable_mkldnn=ocr.get("recognition_enable_mkldnn", True),
            minimum_piece_score=ocr.get("minimum_piece_score", 0.3),
        )

    def _load(self, model_class, model_name: str, enable_mkldnn: bool, warmup: np.ndarray):
        """Create a model and run it once; retry without oneDNN if that crashes."""
        model = model_class(model_name=model_name, device=self.device, enable_mkldnn=enable_mkldnn)
        try:
            list(model.predict(warmup))
            return model, enable_mkldnn
        except (NotImplementedError, RuntimeError) as error:
            if not enable_mkldnn:
                raise
            LOGGER.warning("%s failed with oneDNN enabled (%s); reloading without oneDNN.", model_name,
                           str(error).splitlines()[0][:120])
            model = model_class(model_name=model_name, device=self.device, enable_mkldnn=False)
            list(model.predict(warmup))
            return model, False

    def read(self, crop: np.ndarray) -> PlateReading:
        if crop is None or crop.size == 0:
            return EMPTY_READING
        image = prepare_crop(crop)
        detection = list(self.detector.predict(image))[0]
        boxes = [np.asarray(b) for b in detection["dt_polys"]]

        if boxes:
            pieces = [crop_text_region(image, box) for box in boxes]
            rows = group_lines(boxes)
        else:  # nothing detected: try the whole crop as a single line
            pieces, rows = [image], [[0]]

        recognized = list(self.recognizer.predict(pieces, batch_size=len(pieces)))
        texts = [(r["rec_text"], float(r["rec_score"])) for r in recognized]

        lines, scores = [], []
        for row in rows:
            kept = [texts[i] for i in row if texts[i][0].strip() and texts[i][1] >= self.minimum_piece_score]
            if kept:
                lines.append(" ".join(text for text, _ in kept))
                scores.append(sum(score for _, score in kept) / len(kept))
        if not lines:
            return EMPTY_READING
        return PlateReading(tuple(lines), tuple(scores), min(scores))
