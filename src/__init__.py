"""Core modules for the VN ALPR traffic counting system."""

import os

# PyTorch (YOLO) and PaddlePaddle (OCR) run in one process and each keeps an OpenMP
# thread pool. By default idle OpenMP threads spin on the CPU, so after every OCR read
# Paddle's threads slow YOLO down by ~1.6x (and vice versa). Making idle threads sleep
# fixes that. These must be set before torch/paddle are imported, which happens lazily
# inside the detectors and the OCR reader; values already set by the user are kept.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
