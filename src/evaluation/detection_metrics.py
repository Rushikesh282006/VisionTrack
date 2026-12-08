"""
VisionTrack - Detection Evaluation Metrics & Benchmarking
=========================================================
Provides deterministic ground-truth vs prediction metrics (AP@50, mAP@50:95,
Precision, Recall, Confusion Matrix), Ultralytics checkpoint validation,
loss-curve extraction, model footprint measurement, and latency profiling.
"""

from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO
import yaml

from src.dataset.visualize import yolo_to_pixel_bbox
from src.detection import YOLODetector
from src.training.metrics import compute_iou
from src.utils import setup_logger

logger = setup_logger("DetectionMetrics")

KITTI_CLASS_NAMES: dict[int, str] = {
    0: "car",
    1: "truck",
    2: "bus",
    3: "pedestrian",
    4: "cyclist",
}

# Maps 80-class COCO indices -> 5-class KITTI ontology for apples-to-apples baseline eval.
# Note: KITTI "Tram" was mapped to class 2 ("bus") in dataset.yaml, while COCO bus is class 5.
COCO_TO_KITTI_CLASS_MAP: dict[int, int] = {
    2: 0,  # COCO car -> KITTI car
    7: 1,  # COCO truck -> KITTI truck
    5: 2,  # COCO bus -> KITTI bus
    0: 3,  # COCO person -> KITTI pedestrian
    1: 4,  # COCO bicycle -> KITTI cyclist
}


@dataclass
class DetectionSample:
    """Single image ground-truth & prediction container for standalone evaluation."""

    image_id: str
    gt_boxes: list[tuple[float, float, float, float]]
    gt_classes: list[int]
    pred_boxes: list[tuple[float, float, float, float]]
    pred_classes: list[int]
    pred_scores: list[float]


@dataclass
class EvaluationReport:
    """Comprehensive evaluation and performance benchmark record for a detector."""

    model_name: str
    model_path: str
    dataset_split: str
    precision: float
    recall: float
    map50: float
    map50_95: float
    per_class_ap50: dict[str, float] = field(default_factory=dict)
    per_class_ap50_95: dict[str, float] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    confusion_labels: list[str] = field(default_factory=list)
    model_size_mb: float = 0.0
    latency_mean_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    throughput_fps: Optional[float] = None
    final_losses: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Computes Average Precision (all-point interpolation, COCO/VOC-2010 standard)
    from sorted recall and precision arrays.
    """
    if recalls.size == 0 or precisions.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))

    # Enforce monotonically decreasing precision envelope from right to left
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    # Sum rectangular area at every recall step
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def _evaluate_class_ap_at_iou(
    samples: list[DetectionSample],
    class_id: int,
    iou_threshold: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates sorted predictions for a single class at `iou_threshold`.
    Returns (ap, recalls, precisions, scores).
    """
    gt_by_image: dict[str, list[tuple[float, float, float, float]]] = {}
    matched_gt: dict[str, list[bool]] = {}
    total_gts = 0

    preds: list[tuple[str, float, tuple[float, float, float, float]]] = []

    for s in samples:
        cls_gts = [b for b, c in zip(s.gt_boxes, s.gt_classes) if c == class_id]
        gt_by_image[s.image_id] = cls_gts
        matched_gt[s.image_id] = [False] * len(cls_gts)
        total_gts += len(cls_gts)

        for b, c, sc in zip(s.pred_boxes, s.pred_classes, s.pred_scores):
            if c == class_id:
                preds.append((s.image_id, float(sc), b))

    if total_gts == 0 or not preds:
        return 0.0, np.array([]), np.array([]), np.array([])

    # Sort descending by confidence
    preds.sort(key=lambda x: x[1], reverse=True)
    tp = np.zeros(len(preds), dtype=np.float64)
    fp = np.zeros(len(preds), dtype=np.float64)
    scores = np.array([p[1] for p in preds], dtype=np.float64)

    for idx, (img_id, _score, p_box) in enumerate(preds):
        gts = gt_by_image.get(img_id, [])
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, g_box in enumerate(gts):
            iou_val = compute_iou(p_box, g_box)
            if iou_val > best_iou:
                best_iou = iou_val
                best_gt_idx = g_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0 and not matched_gt[img_id][best_gt_idx]:
            tp[idx] = 1.0
            matched_gt[img_id][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(total_gts, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    ap = compute_ap_from_pr(recalls, precisions)
    return ap, recalls, precisions, scores


def compute_detection_confusion_matrix(
    samples: list[DetectionSample],
    class_names: dict[int, str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> tuple[list[list[int]], list[str]]:
    """
    Computes an (N+1) x (N+1) detection confusion matrix where the final row/col
    represents `background` (false positives and missed ground truths).
    Rows = predicted class (plus background FN), Columns = ground truth class (plus background FP),
    matching Ultralytics confusion matrix convention.
    """
    sorted_ids = sorted(class_names.keys())
    id_to_idx = {cid: idx for idx, cid in enumerate(sorted_ids)}
    bg_idx = len(sorted_ids)
    matrix = np.zeros((bg_idx + 1, bg_idx + 1), dtype=int)

    for s in samples:
        filtered = [
            (b, c, sc)
            for b, c, sc in zip(s.pred_boxes, s.pred_classes, s.pred_scores)
            if sc >= conf_threshold and c in id_to_idx
        ]
        filtered.sort(key=lambda x: x[2], reverse=True)

        gt_valid = [(b, c) for b, c in zip(s.gt_boxes, s.gt_classes) if c in id_to_idx]
        gt_matched = [False] * len(gt_valid)

        for p_box, p_cls, _sc in filtered:
            best_iou = 0.0
            best_g = -1
            for g_idx, (g_box, _g_cls) in enumerate(gt_valid):
                if gt_matched[g_idx]:
                    continue
                val = compute_iou(p_box, g_box)
                if val > best_iou:
                    best_iou = val
                    best_g = g_idx

            p_i = id_to_idx[p_cls]
            if best_iou >= iou_threshold and best_g >= 0:
                gt_matched[best_g] = True
                g_i = id_to_idx[gt_valid[best_g][1]]
                matrix[p_i, g_i] += 1
            else:
                # Predicted object with no matching ground truth -> FP in background column
                matrix[p_i, bg_idx] += 1

        # Unmatched ground truths -> FN in background row
        for g_idx, (_g_box, g_cls) in enumerate(gt_valid):
            if not gt_matched[g_idx]:
                g_i = id_to_idx[g_cls]
                matrix[bg_idx, g_i] += 1

    labels = [class_names[cid] for cid in sorted_ids] + ["background"]
    return matrix.tolist(), labels


def evaluate_predictions(
    samples: list[DetectionSample],
    class_names: Optional[dict[int, str]] = None,
    conf_threshold: float = 0.25,
    model_name: str = "custom",
    model_path: str = "",
    dataset_split: str = "val",
) -> EvaluationReport:
    """
    Computes mAP@50, mAP@50:95, Precision, Recall, per-class AP, and confusion matrix
    from ground-truth and predicted `DetectionSample` records.
    """
    names = class_names or KITTI_CLASS_NAMES
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]

    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}
    precisions_at_50: list[float] = []
    recalls_at_50: list[float] = []

    present_classes = {c for s in samples for c in s.gt_classes if c in names}
    for cid in sorted(present_classes):
        cname = names[cid]
        aps_across_ious: list[float] = []

        ap50, rec50, prec50, scores50 = _evaluate_class_ap_at_iou(samples, cid, 0.50)
        per_class_ap50[cname] = round(ap50, 4)
        aps_across_ious.append(ap50)

        # Precision & recall at operating confidence threshold (IoU=0.50)
        if scores50.size > 0:
            keep = scores50 >= conf_threshold
            if np.any(keep):
                last_idx = int(np.where(keep)[0][-1])
                precisions_at_50.append(float(prec50[last_idx]))
                recalls_at_50.append(float(rec50[last_idx]))
            else:
                precisions_at_50.append(0.0)
                recalls_at_50.append(0.0)
        else:
            precisions_at_50.append(0.0)
            recalls_at_50.append(0.0)

        for thr in iou_thresholds[1:]:
            ap_t, _, _, _ = _evaluate_class_ap_at_iou(samples, cid, thr)
            aps_across_ious.append(ap_t)

        per_class_ap50_95[cname] = round(float(np.mean(aps_across_ious)), 4)

    map50 = round(float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0, 4)
    map50_95 = round(float(np.mean(list(per_class_ap50_95.values()))) if per_class_ap50_95 else 0.0, 4)
    mean_prec = round(float(np.mean(precisions_at_50)) if precisions_at_50 else 0.0, 4)
    mean_rec = round(float(np.mean(recalls_at_50)) if recalls_at_50 else 0.0, 4)

    cm, cm_labels = compute_detection_confusion_matrix(
        samples, class_names=names, conf_threshold=conf_threshold, iou_threshold=0.50
    )

    return EvaluationReport(
        model_name=model_name,
        model_path=model_path,
        dataset_split=dataset_split,
        precision=mean_prec,
        recall=mean_rec,
        map50=map50,
        map50_95=map50_95,
        per_class_ap50=per_class_ap50,
        per_class_ap50_95=per_class_ap50_95,
        confusion_matrix=cm,
        confusion_labels=cm_labels,
        model_size_mb=measure_model_size_mb(model_path) if model_path else 0.0,
    )


def measure_model_size_mb(model_path: Union[str, Path]) -> float:
    """Returns model checkpoint file size in megabytes (0.0 if not on local disk)."""
    path = Path(model_path)
    if path.exists() and path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    return 0.0


def benchmark_detector_latency(
    detector: YOLODetector,
    image_source: Union[str, Path, np.ndarray],
    imgsz: int = 640,
    warmup_runs: int = 2,
    timed_runs: int = 10,
) -> dict[str, float]:
    """Measures mean, P95, min, max inference latency (ms) and effective FPS."""
    for _ in range(max(warmup_runs, 0)):
        _ = detector.predict(image_source, imgsz=imgsz, return_annotated=False)

    latencies: list[float] = []
    for _ in range(max(timed_runs, 1)):
        res = detector.predict(image_source, imgsz=imgsz, return_annotated=False)
        latencies.append(float(res.inference_time_ms))

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)

    return {
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "fps": round(fps, 2),
    }


def parse_training_losses(results_csv: Union[str, Path]) -> dict[str, float]:
    """Extracts final-epoch training & validation losses from Ultralytics `results.csv`."""
    csv_path = Path(results_csv)
    if not csv_path.exists():
        return {}

    last_row: Optional[dict[str, str]] = None
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            last_row = row

    if not last_row:
        return {}

    losses: dict[str, float] = {}
    for raw_k, raw_v in last_row.items():
        if raw_k is None or raw_v is None:
            continue
        k = raw_k.strip()
        if "loss" in k.lower():
            try:
                losses[k] = round(float(str(raw_v).strip()), 5)
            except ValueError:
                continue
    return losses


def evaluate_yolo_checkpoint(
    model_path: Union[str, Path],
    data_yaml: Union[str, Path],
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    conf: float = 0.001,
    iou: float = 0.6,
    benchmark_image: Optional[Union[str, Path]] = None,
    results_csv: Optional[Union[str, Path]] = None,
    model_name: Optional[str] = None,
) -> EvaluationReport:
    """
    Runs Ultralytics `YOLO.val()` on a dataset split and extracts full detection
    metrics, per-class AP, confusion matrix, artifact size, and optional latency.
    """
    model_str = str(model_path)
    model = YOLO(model_str)
    val_res = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        conf=conf,
        iou=iou,
        verbose=False,
    )

    names_map = {int(k): str(v) for k, v in model.names.items()}
    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}

    ap_cls_idx = getattr(val_res, "ap_class_index", None)
    box_metrics = getattr(val_res, "box", None)
    if ap_cls_idx is not None and box_metrics is not None:
        ap50_arr = getattr(box_metrics, "ap50", [])
        ap_arr = getattr(box_metrics, "ap", [])
        for idx, cid in enumerate(ap_cls_idx):
            cname = names_map.get(int(cid), f"class_{int(cid)}")
            if idx < len(ap50_arr):
                per_class_ap50[cname] = round(float(ap50_arr[idx]), 4)
            if idx < len(ap_arr):
                per_class_ap50_95[cname] = round(float(ap_arr[idx]), 4)

    cm_list: list[list[int]] = []
    cm_labels: list[str] = []
    cm_obj = getattr(val_res, "confusion_matrix", None)
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        cm_list = np.asarray(cm_obj.matrix, dtype=int).tolist()
        cm_labels = [names_map[k] for k in sorted(names_map.keys())] + ["background"]

    latency_stats: dict[str, float] = {}
    if benchmark_image is not None and Path(benchmark_image).exists():
        detector = YOLODetector(model_path=model_path, device=device)
        latency_stats = benchmark_detector_latency(detector, benchmark_image, imgsz=imgsz)

    losses = parse_training_losses(results_csv) if results_csv else {}

    return EvaluationReport(
        model_name=model_name or Path(model_str).stem,
        model_path=model_str,
        dataset_split=split,
        precision=round(float(getattr(box_metrics, "mp", 0.0)), 4),
        recall=round(float(getattr(box_metrics, "mr", 0.0)), 4),
        map50=round(float(getattr(box_metrics, "map50", 0.0)), 4),
        map50_95=round(float(getattr(box_metrics, "map", 0.0)), 4),
        per_class_ap50=per_class_ap50,
        per_class_ap50_95=per_class_ap50_95,
        confusion_matrix=cm_list,
        confusion_labels=cm_labels,
        model_size_mb=measure_model_size_mb(model_path),
        latency_mean_ms=latency_stats.get("mean_ms"),
        latency_p95_ms=latency_stats.get("p95_ms"),
        throughput_fps=latency_stats.get("fps"),
        final_losses=losses,
    )


def evaluate_coco_baseline_on_yolo_dataset(
    model_path: Union[str, Path],
    data_yaml: Union[str, Path],
    split: str = "val",
    imgsz: int = 640,
    device: str = "cpu",
    eval_conf: float = 0.01,
    operating_conf: float = 0.25,
    class_map: Optional[dict[int, int]] = None,
    max_images: Optional[int] = None,
    benchmark_image: Optional[Union[str, Path]] = None,
    model_name: Optional[str] = None,
) -> EvaluationReport:
    """
    Evaluates an 80-class COCO pretrained checkpoint fairly against a 5-class KITTI
    YOLO split by remapping COCO class IDs via `class_map` (e.g. COCO car=2 -> KITTI car=0).
    """
    yaml_path = Path(data_yaml)
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_root = Path(data_cfg.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (Path.cwd() / dataset_root).resolve()

    img_dir = (dataset_root / data_cfg[split]).resolve()
    lbl_dir = (dataset_root / "labels" / split).resolve()
    target_names = {int(k): str(v) for k, v in data_cfg.get("names", KITTI_CLASS_NAMES).items()}
    active_map = class_map or COCO_TO_KITTI_CLASS_MAP

    image_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if max_images is not None:
        image_files = image_files[:max_images]

    detector = YOLODetector(model_path=model_path, device=device, conf_threshold=eval_conf)
    samples: list[DetectionSample] = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes: list[tuple[float, float, float, float]] = []
        gt_classes: list[int] = []
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                px_box = yolo_to_pixel_bbox((xc, yc, bw, bh), w, h)
                gt_boxes.append(tuple(float(v) for v in px_box))
                gt_classes.append(cid)

        det_res = detector.predict(img, imgsz=imgsz, return_annotated=False, conf_threshold=eval_conf)
        pred_boxes: list[tuple[float, float, float, float]] = []
        pred_classes: list[int] = []
        pred_scores: list[float] = []
        for det in det_res.detections:
            if det.class_id in active_map:
                pred_boxes.append(det.box)
                pred_classes.append(active_map[det.class_id])
                pred_scores.append(det.confidence)

        samples.append(
            DetectionSample(
                image_id=img_path.stem,
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                pred_boxes=pred_boxes,
                pred_classes=pred_classes,
                pred_scores=pred_scores,
            )
        )

    report = evaluate_predictions(
        samples=samples,
        class_names=target_names,
        conf_threshold=operating_conf,
        model_name=model_name or f"{Path(str(model_path)).stem}_coco_mapped",
        model_path=str(model_path),
        dataset_split=split,
    )

    if benchmark_image is not None and Path(benchmark_image).exists():
        lat = benchmark_detector_latency(detector, benchmark_image, imgsz=imgsz)
        report.latency_mean_ms = lat["mean_ms"]
        report.latency_p95_ms = lat["p95_ms"]
        report.throughput_fps = lat["fps"]

    return report


def compare_detection_models(
    baseline: EvaluationReport,
    finetuned: EvaluationReport,
) -> dict[str, Any]:
    """Computes metric deltas between a pretrained baseline and a fine-tuned model."""
    deltas = {
        "precision_delta": round(finetuned.precision - baseline.precision, 4),
        "recall_delta": round(finetuned.recall - baseline.recall, 4),
        "map50_delta": round(finetuned.map50 - baseline.map50, 4),
        "map50_95_delta": round(finetuned.map50_95 - baseline.map50_95, 4),
    }
    if baseline.latency_mean_ms is not None and finetuned.latency_mean_ms is not None:
        deltas["latency_mean_ms_delta"] = round(
            finetuned.latency_mean_ms - baseline.latency_mean_ms, 2
        )

    per_class_delta: dict[str, dict[str, float]] = {}
    all_classes = sorted(set(baseline.per_class_ap50.keys()) | set(finetuned.per_class_ap50.keys()))
    for cname in all_classes:
        b50 = baseline.per_class_ap50.get(cname, 0.0)
        f50 = finetuned.per_class_ap50.get(cname, 0.0)
        per_class_delta[cname] = {
            "baseline_ap50": b50,
            "finetuned_ap50": f50,
            "ap50_delta": round(f50 - b50, 4),
        }

    return {
        "baseline": baseline.to_dict(),
        "finetuned": finetuned.to_dict(),
        "deltas": deltas,
        "per_class_comparison": per_class_delta,
    }


def save_evaluation_report(
    report_or_comparison: Union[EvaluationReport, dict[str, Any]],
    json_path: Union[str, Path],
    markdown_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Persists evaluation metrics or model comparison as JSON and optional Markdown."""
    payload = (
        report_or_comparison.to_dict()
        if isinstance(report_or_comparison, EvaluationReport)
        else report_or_comparison
    )

    out_json = Path(json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if markdown_path is not None:
        out_md = Path(markdown_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        if "baseline" in payload and "finetuned" in payload:
            b = payload["baseline"]
            f = payload["finetuned"]
            d = payload["deltas"]
            lines = [
                "# VisionTrack — Pretrained vs Fine-Tuned Model Evaluation",
                "",
                "| Metric | Pretrained Baseline | Fine-Tuned Custom | Delta |",
                "|---|---:|---:|---:|",
                f"| **mAP@50** | {b['map50']:.4f} | {f['map50']:.4f} | {d['map50_delta']:+.4f} |",
                f"| **mAP@50:95** | {b['map50_95']:.4f} | {f['map50_95']:.4f} | {d['map50_95_delta']:+.4f} |",
                f"| **Precision** | {b['precision']:.4f} | {f['precision']:.4f} | {d['precision_delta']:+.4f} |",
                f"| **Recall** | {b['recall']:.4f} | {f['recall']:.4f} | {d['recall_delta']:+.4f} |",
                f"| **Model Size (MB)** | {b['model_size_mb']:.2f} | {f['model_size_mb']:.2f} | - |",
                "",
                "## Per-Class AP@50 Comparison",
                "",
                "| Class | Baseline AP@50 | Fine-Tuned AP@50 | Delta |",
                "|---|---:|---:|---:|",
            ]
            for cname, vals in payload.get("per_class_comparison", {}).items():
                lines.append(
                    f"| `{cname}` | {vals['baseline_ap50']:.4f} | {vals['finetuned_ap50']:.4f} | {vals['ap50_delta']:+.4f} |"
                )
            out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            lines = [
                f"# VisionTrack — Detection Evaluation ({payload.get('model_name', 'model')})",
                "",
                f"- **Split**: `{payload.get('dataset_split', 'val')}`",
                f"- **mAP@50**: `{payload.get('map50', 0.0):.4f}`",
                f"- **mAP@50:95**: `{payload.get('map50_95', 0.0):.4f}`",
                f"- **Precision**: `{payload.get('precision', 0.0):.4f}`",
                f"- **Recall**: `{payload.get('recall', 0.0):.4f}`",
                f"- **Model Size (MB)**: `{payload.get('model_size_mb', 0.0):.2f}`",
            ]
            out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return out_json
