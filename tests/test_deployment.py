"""Unit and integration tests for Phase 5 ONNX export, parity, and inference backends."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.deployment.inference_backend import (
    ONNXDetector,
    benchmark_backends,
    create_inference_backend,
    resolve_onnx_providers,
    save_benchmark_report,
)
from src.deployment.onnx_export import export_yolo_to_onnx, validate_onnx_parity

SAMPLE_IMAGE = Path("data/samples/bus.jpg")
PT_WEIGHTS = Path("models/yolo26n.pt")


class TestPhase5Deployment(unittest.TestCase):
    """Tests for ONNX export, standalone ONNXDetector, parity, and benchmarking."""

    def test_export_missing_model_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            export_yolo_to_onnx("models/does_not_exist.pt")

    def test_resolve_providers_and_factory_validation(self) -> None:
        providers = resolve_onnx_providers("cpu")
        self.assertEqual(providers, ["CPUExecutionProvider"])
        with self.assertRaises(ValueError):
            create_inference_backend(backend="invalid_engine")

    def test_export_onnx_detector_and_benchmark_backends(self) -> None:
        if not PT_WEIGHTS.exists() or not SAMPLE_IMAGE.exists():
            self.skipTest("Missing baseline weights or bus.jpg sample")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_onnx = Path(tmpdir) / "yolo26n_test.onnx"
            info = export_yolo_to_onnx(PT_WEIGHTS, output_path=out_onnx, imgsz=640, opset=17)

            self.assertTrue(out_onnx.exists())
            self.assertGreater(info["onnx_size_mb"], 0.0)
            self.assertGreater(info["pt_size_mb"], 0.0)
            self.assertEqual(info["input_shape"], [1, 3, 640, 640])
            self.assertEqual(len(info["output_shape"]), 3)
            self.assertIn("CPUExecutionProvider", info["providers_available"])

            onnx_det = create_inference_backend("onnx", model_path=out_onnx, device="cpu")
            self.assertIsInstance(onnx_det, ONNXDetector)
            res = onnx_det.predict(SAMPLE_IMAGE, imgsz=640, return_annotated=True)
            self.assertGreater(len(res.detections), 0)
            self.assertIsNotNone(res.annotated_image)
            self.assertGreater(res.inference_time_ms, 0.0)

            bench = benchmark_backends(
                pt_model_path=PT_WEIGHTS,
                onnx_model_path=out_onnx,
                image_source=SAMPLE_IMAGE,
                imgsz=640,
                device="cpu",
                warmup_runs=1,
                timed_runs=3,
            )
            self.assertIn("pytorch", bench)
            self.assertIn("onnx", bench)
            self.assertIn("p95_ms", bench["onnx"])
            self.assertIn("rss_mb", bench["onnx"])
            self.assertGreater(bench["onnx"]["model_size_mb"], 0.0)
            self.assertGreater(bench["speedup_factor"], 0.0)

            saved = save_benchmark_report(bench, Path(tmpdir) / "bench.json")
            self.assertTrue(saved.exists())

            parity = validate_onnx_parity(
                pt_model_path=PT_WEIGHTS,
                onnx_model_path=out_onnx,
                image_source=SAMPLE_IMAGE,
                imgsz=640,
                conf_threshold=0.25,
                iou_threshold=0.50,
                min_match_rate=0.75,
            )
            self.assertTrue(parity["passed"], f"Parity check failed: {parity}")
            self.assertGreater(parity["matched_count"], 0)
            self.assertGreaterEqual(parity["mean_iou"], 0.70)


if __name__ == "__main__":
    unittest.main()
