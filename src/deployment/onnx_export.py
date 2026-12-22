"""
VisionTrack - YOLO to ONNX Exporter & Parity Validator (Phase 5)
==================================================================
Exports PyTorch YOLO checkpoints to ONNX with structural graph verification
and numerical bounding-box parity checking against PyTorch predictions.
"""

from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional, Union

import onnx
import onnxruntime as ort
from ultralytics import YOLO

from src.detection import YOLODetector
from src.evaluation.detection_metrics import compute_iou, measure_model_size_mb
from src.utils import setup_logger

logger = setup_logger("ONNXExport")


def export_yolo_to_onnx(
    model_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = False,
    dynamic: bool = False,
) -> dict[str, Any]:
    """
    Exports a `.pt` YOLO checkpoint to `.onnx`, validates the ONNX graph with
    `onnx.checker.check_model`, and inspects ONNX Runtime tensor metadata.

    Returns:
        dict with `onnx_path`, `pt_size_mb`, `onnx_size_mb`, `opset`, `imgsz`,
        `input_shape`, `output_shape`, and `providers_available`.
    """
    src_path = Path(model_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"PyTorch model weights not found: {src_path}")

    target_path = (
        Path(output_path).resolve()
        if output_path is not None
        else src_path.with_suffix(".onnx")
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Export inside a temporary copy directory so Ultralytics never pollutes `models/`
    # with an extra `.onnx` next to the source `.pt` when custom `output_path` is given.
    with tempfile.TemporaryDirectory(prefix="vt_onnx_export_") as tmpdir:
        tmp_pt = Path(tmpdir) / src_path.name
        shutil.copy2(src_path, tmp_pt)

        model = YOLO(str(tmp_pt))
        exported = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=dynamic,
        )
        copied_path = Path(shutil.copy2(exported, target_path))
        onnx_model = onnx.load(str(copied_path))
        onnx.checker.check_model(onnx_model)
        sess = ort.InferenceSession(str(copied_path), providers=["CPUExecutionProvider"])
        input_shape = sess.get_inputs()[0].shape
        output_shape = sess.get_outputs()[0].shape

        return {
            "onnx_path": str(copied_path),
            "pt_size_mb": measure_model_size_mb(src_path),
            "onnx_size_mb": measure_model_size_mb(copied_path),
            "opset": opset,
            "imgsz": imgsz,
            "input_shape": list(input_shape),
            "output_shape": list(output_shape),
            "providers_available": ort.get_available_providers(),
        }


def validate_onnx_parity(
    pt_model_path: Union[str, Path],
    onnx_model_path: Union[str, Path],
    image_source: Union[str, Path],
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    min_match_rate: float = 0.75,
    device: str = "cpu",
) -> dict[str, Any]:
    """
    Compares PyTorch `YOLODetector` vs `ONNXDetector` predictions on the same image
    to ensure exported weights preserve bounding boxes and confidence scores.
    """
    # Will be completed in Task 14 once `ONNXDetector` is implemented.
    from src.deployment.inference_backend import ONNXDetector

    pt_detector = YOLODetector(model_path=pt_model_path, device=device, conf_threshold=conf_threshold)
    onnx_detector = ONNXDetector(model_path=onnx_model_path, device=device, conf_threshold=conf_threshold)

    pt_res = pt_detector.predict(image_source, imgsz=imgsz, return_annotated=False, conf_threshold=conf_threshold)
    onnx_res = onnx_detector.predict(image_source, imgsz=imgsz, return_annotated=False, conf_threshold=conf_threshold)

    pt_dets = pt_res.detections
    onnx_dets = onnx_res.detections

    used_onnx: set[int] = set()
    matched_ious: list[float] = []
    conf_diffs: list[float] = []

    for p in pt_dets:
        best_j = -1
        best_iou = -1.0
        for j, o in enumerate(onnx_dets):
            if j in used_onnx:
                continue
            if o.class_id == p.class_id:
                iou = compute_iou(p.box, o.box)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            used_onnx.add(best_j)
            matched_ious.append(best_iou)
            conf_diffs.append(abs(p.confidence - onnx_dets[best_j].confidence))

    pt_count = len(pt_dets)
    onnx_count = len(onnx_dets)
    matched_count = len(matched_ious)
    denom = max(pt_count, 1)
    match_rate = 1.0 if (pt_count == 0 and onnx_count == 0) else round(matched_count / denom, 4)
    mean_iou = round(sum(matched_ious) / len(matched_ious), 4) if matched_ious else 0.0
    max_conf_diff = round(max(conf_diffs), 4) if conf_diffs else 0.0
    passed = match_rate >= min_match_rate

    return {
        "pt_count": pt_count,
        "onnx_count": onnx_count,
        "matched_count": matched_count,
        "match_rate": match_rate,
        "mean_iou": mean_iou,
        "max_conf_diff": max_conf_diff,
        "passed": passed,
    }