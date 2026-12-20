"""
VisionTrack - Detection Evaluation & Benchmarking Module
========================================================
Metrics, confusion matrices, loss-curve parsing, latency benchmarking, and
pretrained-vs-finetuned comparison utilities.
"""

from src.evaluation.detection_metrics import (
    COCO_TO_KITTI_CLASS_MAP,
    KITTI_CLASS_NAMES,
    DetectionSample,
    EvaluationReport,
    benchmark_detector_latency,
    compare_detection_models,
    compute_ap_from_pr,
    compute_detection_confusion_matrix,
    evaluate_coco_baseline_on_yolo_dataset,
    evaluate_predictions,
    evaluate_yolo_checkpoint,
    measure_model_size_mb,
    parse_training_losses,
    save_evaluation_report,
)

from src.evaluation.tracking_metrics import (
    TrackingEvalReport,
    evaluate_tracking_sequence,
)

__all__ = [
    "COCO_TO_KITTI_CLASS_MAP",
    "KITTI_CLASS_NAMES",
    "DetectionSample",
    "EvaluationReport",
    "benchmark_detector_latency",
    "compare_detection_models",
    "compute_ap_from_pr",
    "compute_detection_confusion_matrix",
    "evaluate_coco_baseline_on_yolo_dataset",
    "evaluate_predictions",
    "evaluate_yolo_checkpoint",
    "measure_model_size_mb",
    "parse_training_losses",
    "save_evaluation_report",
    "TrackingEvalReport",
    "evaluate_tracking_sequence",
]
