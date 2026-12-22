"""
VisionTrack - Configurable Inference Backend & Benchmarking (Phase 5)
=====================================================================
Provides a standalone `ONNXDetector` (pure OpenCV + ONNX Runtime, zero PyTorch
runtime dependency), a backend factory (`pytorch` / `onnx`), and real latency,
FPS, model-size, and memory benchmarking.
"""

import ast
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from src.detection import Detection, DetectionResult, YOLODetector
from src.evaluation.detection_metrics import (
    benchmark_detector_latency,
    measure_model_size_mb,
)
from src.utils import Timer, setup_logger, validate_image_path

logger = setup_logger("InferenceBackend")


def letterbox_image(
    image_bgr: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """
    Resizes an image while preserving aspect ratio and pads to `new_shape` (h, w).

    Returns:
        (padded_bgr, scale_ratio, (pad_w, pad_h))
    """
    orig_h, orig_w = image_bgr.shape[:2]
    target_h, target_w = new_shape

    ratio = min(target_h / max(orig_h, 1), target_w / max(orig_w, 1))
    unpad_w = int(round(orig_w * ratio))
    unpad_h = int(round(orig_h * ratio))

    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (orig_w, orig_h) != (unpad_w, unpad_h):
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


def resolve_onnx_providers(device: str = "cpu") -> list[str]:
    """
    Selects available ONNX Runtime execution providers without assuming GPU support.
    Falls back cleanly to `CPUExecutionProvider` when CUDA is unavailable.
    """
    available = ort.get_available_providers()
    wants_cuda = str(device).lower() not in {"cpu", ""}
    if wants_cuda and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if wants_cuda and "CUDAExecutionProvider" not in available:
        logger.warning(
            f"Requested device '{device}' for ONNX Runtime, but CUDAExecutionProvider "
            f"is unavailable (available={available}). Falling back to CPUExecutionProvider."
        )
    return ["CPUExecutionProvider"]


class ONNXDetector:
    """
    Standalone ONNX Runtime object detector matching `YOLODetector.predict(...)`.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cpu",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: Optional[list[str]] = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.providers = providers or resolve_onnx_providers(device)
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.class_names = self._load_class_names()

    def _load_class_names(self) -> dict[int, str]:
        """Reads embedded class-id -> name map from ONNX model metadata if present."""
        meta = self.session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass
        return {0: "car", 1: "truck", 2: "bus", 3: "pedestrian", 4: "cyclist"}

    def _preprocess(
        self, image_bgr: np.ndarray, imgsz: int = 640
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """
        Letterboxes, converts BGR -> RGB, normalizes to [0, 1], and packs NCHW float32.

        Returns:
            (input_tensor, scale_ratio, (pad_w, pad_h))
        """
        padded, ratio, (pad_w, pad_h) = letterbox_image(image_bgr, (imgsz, imgsz))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1) / 255.0
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32)
        
        return np.ascontiguousarray(tensor), ratio, (pad_w, pad_h)

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
        conf_threshold: float,
    ) -> list[Detection]:
        """
        Decodes YOLO ONNX output `(1, 4 + num_classes, N)` (or end2end `(1, N, 6)`),
        applies confidence filtering + `cv2.dnn.NMSBoxes`, and un-letterboxes boxes
        back into `(orig_h, orig_w)` pixel coordinates.
        """
        orig_h, orig_w = orig_shape
        pad_w, pad_h = pad

        preds = np.squeeze(raw_output, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        cls_scores = preds[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        confidences = cls_scores[np.arange(len(preds)), class_ids]

        mask = confidences >= conf_threshold
        if not np.any(mask):
            return []

        cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        x1 = (cx - bw / 2.0 - pad_w) / ratio
        y1 = (cy - bh / 2.0 - pad_h) / ratio
        w_orig = bw / ratio
        h_orig = bh / ratio

        nms_boxes = [[float(x), float(y), float(w), float(h)] for x, y, w, h in zip(x1, y1, w_orig, h_orig)]
        nms_scores = [float(s) for s in confidences]
        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []

        detections: list[Detection] = []
        for idx in np.array(indices).flatten():
            i = int(idx)
            bx1 = float(np.clip(x1[i], 0.0, orig_w))
            by1 = float(np.clip(y1[i], 0.0, orig_h))
            bx2 = float(np.clip(x1[i] + w_orig[i], 0.0, orig_w))
            by2 = float(np.clip(y1[i] + h_orig[i], 0.0, orig_h))
            cls_id = int(class_ids[i])
            cls_name = self.class_names.get(cls_id, f"class_{cls_id}")
            detections.append(
                Detection(
                    box=(bx1, by1, bx2, by2),
                    confidence=float(confidences[i]),
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        return detections


    def predict(
        self,
        image_source: Union[str, Path, np.ndarray],
        imgsz: int = 640,
        return_annotated: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> DetectionResult:
        """Runs ONNX Runtime inference on an image file path or BGR numpy array."""
        if isinstance(image_source, (str, Path)):
            resolved = validate_image_path(image_source)
            image_bgr = cv2.imread(str(resolved))
            if image_bgr is None:
                raise ValueError(f"Failed to read image at: {resolved}")
        else:
            image_bgr = image_source

        orig_h, orig_w = image_bgr.shape[:2]
        active_conf = conf_threshold if conf_threshold is not None else self.conf_threshold

        with Timer() as timer:
            input_tensor, ratio, pad = self._preprocess(image_bgr, imgsz=imgsz)
            raw_output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
            detections = self._postprocess(
                raw_output=raw_output,
                orig_shape=(orig_h, orig_w),
                ratio=ratio,
                pad=pad,
                conf_threshold=active_conf,
            )

        annotated = None
        if return_annotated:
            annotated = image_bgr.copy()
            for det in detections:
                x1, y1, x2, y2 = [int(round(v)) for v in det.box]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    f"{det.class_name} {det.confidence:.2f}",
                    (x1, max(y1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

        return DetectionResult(
            detections=detections,
            inference_time_ms=timer.elapsed * 1000.0,
            orig_shape=(orig_h, orig_w),
            annotated_image=annotated,
        )


def create_inference_backend(
    backend: Optional[str] = None,
    model_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Union[YOLODetector, ONNXDetector]:
    """
    Factory constructing a configured detector backend (`pytorch` or `onnx`).
    Reads `VISIONTRACK_BACKEND` env var when `backend` is omitted (defaults to `pytorch`).
    """
    selected = (backend or os.getenv("VISIONTRACK_BACKEND", "pytorch")).strip().lower()
    if selected == "onnx":
        target = Path(model_path) if model_path is not None else Path("models/yolo26n.onnx")
        return ONNXDetector(
            model_path=target,
            device=device,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    if selected in {"pytorch", "pt", "torch"}:
        target = Path(model_path) if model_path is not None else Path("models/yolo26n.pt")
        return YOLODetector(
            model_path=target,
            device=device,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    raise ValueError(f"Unsupported inference backend '{selected}'. Choose 'pytorch' or 'onnx'.")


def benchmark_backends(
    pt_model_path: Union[str, Path],
    onnx_model_path: Union[str, Path],
    image_source: Union[str, Path, np.ndarray],
    imgsz: int = 640,
    device: str = "cpu",
    warmup_runs: int = 3,
    timed_runs: int = 15,
) -> dict[str, Any]:
    """
    Benchmarks PyTorch (`YOLODetector`) vs ONNX Runtime (`ONNXDetector`) on identical
    inputs, recording mean & P95 latency, FPS, file size (MB), and process RSS delta.
    """
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    
    pt_det = YOLODetector(model_path=pt_model_path, device=device)
    pt_stats = benchmark_detector_latency(pt_det, image_source, imgsz=imgsz, warmup_runs=warmup_runs, timed_runs= timed_runs)
    pt_rss_mb = round(proc.memory_info().rss / (1024*1024),2)
    onnx_det = ONNXDetector(model_path=onnx_model_path, device=device)
    onnx_stats = benchmark_detector_latency(onnx_det, image_source, imgsz=imgsz, warmup_runs=warmup_runs, timed_runs= timed_runs)
    onnx_rss_mb = round(proc.memory_info().rss / (1024*1024),2)
    speedup = round(pt_stats["mean_ms"] / max(onnx_stats["mean_ms"], 1e-6),3)

    return {
    "device": device,
    "imgsz": imgsz,
    "providers": onnx_det.providers,
    "rss_baseline_mb": round(rss_before_mb, 2),
    "pytorch": {**pt_stats, "model_size_mb": measure_model_size_mb(pt_model_path), "rss_mb": pt_rss_mb},
    "onnx": {**onnx_stats, "model_size_mb": measure_model_size_mb(onnx_model_path), "rss_mb": onnx_rss_mb},
    "speedup_factor": speedup,  
    }       

def save_benchmark_report(report: dict[str, Any], json_path: Union[str, Path]) -> Path:
    """Writes backend benchmark metrics to a JSON file."""
    out = Path(json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return out
