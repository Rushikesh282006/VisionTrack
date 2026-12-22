"""
VisionTrack - Model Optimization & Deployment Module (Phase 5)
==============================================================
ONNX export, structural/numerical parity validation, configurable inference
backends (PyTorch / ONNX Runtime), and latency/FPS/memory benchmarking.
"""

from src.deployment.inference_backend import (
    ONNXDetector,
    benchmark_backends,
    create_inference_backend,
    letterbox_image,
    resolve_onnx_providers,
    save_benchmark_report,
)
from src.deployment.onnx_export import export_yolo_to_onnx, validate_onnx_parity

__all__ = [
    "ONNXDetector",
    "benchmark_backends",
    "create_inference_backend",
    "export_yolo_to_onnx",
    "letterbox_image",
    "resolve_onnx_providers",
    "save_benchmark_report",
    "validate_onnx_parity",
]
