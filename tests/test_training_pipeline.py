"""
Unit tests for VisionTrack Day 3 Training & Metrics Module.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
import torch
import yaml
from src.training import (
    compute_iou,
    load_train_config,
    resolve_train_device,
    validate_training_dataset,
)
from src.training.train import (
    is_resumable_checkpoint,
    resolve_resume_checkpoint,
    sync_checkpoint_backup,
)


class TestDay3TrainingPipeline(unittest.TestCase):

    def test_iou_identical_boxes(self):
        """Tests that identical bounding boxes have an IoU of 1.0."""
        box = (10.0, 20.0, 110.0, 120.0)
        iou = compute_iou(box, box)
        self.assertAlmostEqual(iou, 1.0, places=5)

    def test_iou_disjoint_boxes(self):
        """Tests that non-overlapping boxes have an IoU of 0.0."""
        box1 = (0.0, 0.0, 10.0, 10.0)
        box2 = (50.0, 50.0, 70.0, 70.0)
        iou = compute_iou(box1, box2)
        self.assertEqual(iou, 0.0)

    def test_iou_partial_overlap(self):
        """
        Tests known partial overlap:
        Box 1: (0, 0, 10, 10) -> Area 100
        Box 2: (5, 0, 15, 10) -> Area 100
        Intersection: (5, 0, 10, 10) -> Area 50
        Union: 100 + 100 - 50 = 150
        IoU: 50 / 150 = 1/3 ~ 0.333333
        """
        box1 = (0.0, 0.0, 10.0, 10.0)
        box2 = (5.0, 0.0, 15.0, 10.0)
        iou = compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=5)

    def test_iou_nested_box(self):
        """Tests nested box where Box 2 is inside Box 1."""
        box1 = (0.0, 0.0, 10.0, 10.0)  # Area 100
        box2 = (0.0, 0.0, 5.0, 5.0)     # Area 25
        # Intersection = 25, Union = 100
        iou = compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 0.25, places=5)

    def test_iou_zero_division_guard(self):
        """Tests that degraded zero-area boxes do not crash with ZeroDivisionError."""
        box1 = (0.0, 0.0, 0.0, 0.0)
        box2 = (0.0, 0.0, 0.0, 0.0)
        iou = compute_iou(box1, box2)
        self.assertEqual(iou, 0.0)

    def test_load_train_config_keys(self):
        """Tests that train_config.yaml loads with all required training parameters."""
        config_path = "configs/train_config.yaml"
        self.assertTrue(Path(config_path).exists(), f"{config_path} does not exist")
        cfg = load_train_config(config_path)
        self.assertIsInstance(cfg, dict)

        required_keys = ["model", "data", "epochs", "batch", "imgsz", "optimizer", "lr0"]
        for key in required_keys:
            self.assertIn(key, cfg, f"Missing required configuration key: {key}")

    def test_resolve_train_device_respects_explicit(self):
        """Ensures explicit device string ('cpu', '0') is preserved rather than overridden."""
        self.assertEqual(resolve_train_device("cpu"), "cpu")
        self.assertEqual(resolve_train_device("0"), "0")

    def test_validate_training_dataset_fails_on_empty_images(self):
        """Fails fast when dataset image folders are empty instead of crashing late."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "images" / "train").mkdir(parents=True)
            (tmp / "images" / "val").mkdir(parents=True)
            yaml_path = tmp / "traffic.yaml"
            yaml_path.write_text(
                yaml.safe_dump({
                    "path": str(tmp),
                    "train": "images/train",
                    "val": "images/val",
                    "names": {0: "car"},
                }),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                validate_training_dataset(yaml_path)

    def test_checkpoint_backup_and_auto_resume_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            local_save = tmp / "runs" / "kitti_yolo26n"
            drive_backup = tmp / "drive" / "checkpoints"
            (local_save / "weights").mkdir(parents=True)

            # 1. Incomplete epoch=4 out of 50 -> resumable, next epoch = 5
            last_pt = local_save / "weights" / "last.pt"
            best_pt = local_save / "weights" / "best.pt"
            results_csv = local_save / "results.csv"
            torch.save({"epoch": 4, "train_args": {"epochs": 50}}, last_pt)
            torch.save({"epoch": -1}, best_pt)
            results_csv.write_text("epoch,metrics/mAP50(B)\n5,0.45\n", encoding="utf-8")

            can_res, next_ep = is_resumable_checkpoint(last_pt, target_epochs=50)
            self.assertTrue(can_res)
            self.assertEqual(next_ep, 5)

            # 2. Sync to Drive backup
            sync_checkpoint_backup(local_save, drive_backup, "kitti_yolo26n")
            self.assertTrue((drive_backup / "kitti_yolo26n_last.pt").exists())
            self.assertTrue((drive_backup / "kitti_yolo26n_best.pt").exists())
            self.assertTrue((drive_backup / "kitti_yolo26n_results.csv").exists())

            # 3. Simulate wiped Colab VM: delete local save dir and restore from Drive
            shutil.rmtree(local_save)
            resumed = resolve_resume_checkpoint(
                run_name="kitti_yolo26n",
                local_save_dir=local_save,
                checkpoint_export_dir=drive_backup,
                target_epochs=50,
            )
            self.assertEqual(resumed, last_pt)
            self.assertTrue(last_pt.exists())
            self.assertTrue(best_pt.exists())
            self.assertTrue(results_csv.exists())

            # 4. Finished checkpoint (epoch == -1) is NOT marked resumable
            torch.save({"epoch": -1}, drive_backup / "kitti_yolo26n_last.pt")
            last_pt.unlink()
            can_res_done, raw_ep = is_resumable_checkpoint(
                drive_backup / "kitti_yolo26n_last.pt", target_epochs=50
            )
            self.assertFalse(can_res_done)
            self.assertEqual(raw_ep, -1)


if __name__ == "__main__":
    unittest.main()
