"""
Unit tests for VisionTrack Phase 1 Evaluation & MLflow Experiment Tracking.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "true")

import mlflow

from src.evaluation import (
    COCO_TO_KITTI_CLASS_MAP,
    KITTI_CLASS_NAMES,
    DetectionSample,
    EvaluationReport,
    compare_detection_models,
    evaluate_predictions,
    parse_training_losses,
    save_evaluation_report,
)
from src.training import ExperimentTracker, flatten_params


class TestPhase1EvaluationAndTracking(unittest.TestCase):

    def test_perfect_predictions_metrics_and_confusion_matrix(self):
        """Perfect matches yield AP@50=1.0, mAP@50:95=1.0, and clean diagonal CM."""
        samples = [
            DetectionSample(
                image_id="img_01",
                gt_boxes=[(10.0, 10.0, 50.0, 50.0), (100.0, 100.0, 160.0, 160.0)],
                gt_classes=[0, 3],
                pred_boxes=[(10.0, 10.0, 50.0, 50.0), (100.0, 100.0, 160.0, 160.0)],
                pred_classes=[0, 3],
                pred_scores=[0.95, 0.90],
            )
        ]
        report = evaluate_predictions(samples, class_names=KITTI_CLASS_NAMES, conf_threshold=0.25)
        self.assertAlmostEqual(report.map50, 1.0, places=4)
        self.assertAlmostEqual(report.map50_95, 1.0, places=4)
        self.assertAlmostEqual(report.precision, 1.0, places=4)
        self.assertAlmostEqual(report.recall, 1.0, places=4)
        self.assertEqual(report.per_class_ap50["car"], 1.0)
        self.assertEqual(report.per_class_ap50["pedestrian"], 1.0)
        # Diagonal matches for car (idx 0) and pedestrian (idx 3)
        self.assertEqual(report.confusion_matrix[0][0], 1)
        self.assertEqual(report.confusion_matrix[3][3], 1)

    def test_mixed_tp_fp_fn_metrics(self):
        """Checks AP@50, precision, recall, and background FP/FN in confusion matrix."""
        samples = [
            DetectionSample(
                image_id="img_02",
                gt_boxes=[(0.0, 0.0, 100.0, 100.0), (200.0, 200.0, 300.0, 300.0)],
                gt_classes=[0, 0],
                # First prediction matches GT 0, second is a background FP
                pred_boxes=[(0.0, 0.0, 100.0, 100.0), (400.0, 400.0, 450.0, 450.0)],
                pred_classes=[0, 0],
                pred_scores=[0.9, 0.6],
            )
        ]
        report = evaluate_predictions(samples, class_names=KITTI_CLASS_NAMES, conf_threshold=0.25)
        self.assertAlmostEqual(report.precision, 0.5, places=4)
        self.assertAlmostEqual(report.recall, 0.5, places=4)
        self.assertAlmostEqual(report.map50, 0.5, places=4)
        bg_idx = len(KITTI_CLASS_NAMES)
        self.assertEqual(report.confusion_matrix[0][0], 1)       # TP car
        self.assertEqual(report.confusion_matrix[0][bg_idx], 1)  # FP car predicted over background
        self.assertEqual(report.confusion_matrix[bg_idx][0], 1)  # FN missed car GT

    def test_coco_to_kitti_class_mapping(self):
        """Verifies COCO-to-KITTI class alignment covers all 5 target classes."""
        mapped_targets = set(COCO_TO_KITTI_CLASS_MAP.values())
        self.assertEqual(mapped_targets, {0, 1, 2, 3, 4})

    def test_parse_losses_compare_and_save_report(self):
        """Tests loss CSV extraction, model comparison deltas, and JSON/MD export."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "results.csv"
            csv_path.write_text(
                "epoch,train/box_loss,train/cls_loss,val/box_loss,metrics/mAP50(B)\n"
                "1,1.500,1.200,1.400,0.450\n"
                "2,0.950,0.700,0.900,0.720\n",
                encoding="utf-8",
            )
            losses = parse_training_losses(csv_path)
            self.assertAlmostEqual(losses["train/box_loss"], 0.95)
            self.assertAlmostEqual(losses["val/box_loss"], 0.90)

            base = EvaluationReport(
                model_name="baseline", model_path="yolo26n.pt", dataset_split="test",
                precision=0.55, recall=0.50, map50=0.48, map50_95=0.30,
                per_class_ap50={"car": 0.65, "bus": 0.25}, model_size_mb=5.3,
            )
            ft = EvaluationReport(
                model_name="finetuned", model_path="best.pt", dataset_split="test",
                precision=0.82, recall=0.78, map50=0.80, map50_95=0.56,
                per_class_ap50={"car": 0.91, "bus": 0.68}, model_size_mb=5.4,
            )
            comp = compare_detection_models(base, ft)
            self.assertAlmostEqual(comp["deltas"]["map50_delta"], 0.32, places=4)
            self.assertAlmostEqual(comp["per_class_comparison"]["bus"]["ap50_delta"], 0.43, places=4)

            json_out = tmp / "eval.json"
            md_out = tmp / "eval.md"
            save_evaluation_report(comp, json_out, md_out)
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())
            loaded = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["finetuned"]["model_name"], "finetuned")
            self.assertIn("Pretrained Baseline", md_out.read_text(encoding="utf-8"))

    def test_experiment_tracker_logs_mlflow_run(self):
        """Verifies MLflow run, params, epoch CSV metrics, and artifacts persist cleanly."""
        self.assertEqual(flatten_params({"a": {"b": 2}, "lst": [1, 2]}), {"a.b": 2, "lst": "1,2"})
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            mlruns_dir = tmp / "mlruns"
            csv_path = tmp / "results.csv"
            csv_path.write_text(
                "epoch,train/box_loss,metrics/mAP50(B)\n1,1.2,0.5\n2,0.8,0.75\n",
                encoding="utf-8",
            )
            tracker = ExperimentTracker(experiment_name="TestVisionTrack", tracking_uri=mlruns_dir)
            with tracker.start_run(run_name="unit_test_run") as run_id:
                self.assertIsNotNone(run_id)
                tracker.log_params({"epochs": 2, "aug": {"mosaic": 1.0}})
                tracker.log_ultralytics_results_csv(csv_path)
                tracker.log_metrics({"val_map50": 0.75})

            client = mlflow.tracking.MlflowClient(tracking_uri=tracker.tracking_uri)
            run_data = client.get_run(run_id).data
            self.assertEqual(run_data.params["epochs"], "2")
            self.assertEqual(run_data.params["aug.mosaic"], "1.0")
            self.assertAlmostEqual(run_data.metrics["val_map50"], 0.75, places=4)
            self.assertAlmostEqual(run_data.metrics["train/box_loss"], 0.8, places=4)


if __name__ == "__main__":
    unittest.main()
