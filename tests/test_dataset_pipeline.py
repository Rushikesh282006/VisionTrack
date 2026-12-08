"""
Unit tests for VisionTrack Day 2 Dataset Engineering module.
"""

import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.dataset import (
    kitti_bbox_to_yolo,
    parse_kitti_line,
    convert_kitti_file,
    split_dataset,
    yolo_to_pixel_bbox,
    validate_yolo_line,
    audit_yolo_directory,
)
from prepare_dataset import prepare_dataset


class TestDay2DatasetModule(unittest.TestCase):

    def setUp(self):
        self.img_w = 1242
        self.img_h = 375
        self.class_mapping = {
            "Car": 0, "Van": 0, "Truck": 1, "Tram": 2,
            "Pedestrian": 3, "Person_sitting": 3, "Cyclist": 4
        }

    def test_kitti_bbox_to_yolo_math(self):
        """Tests forward normalization coordinate math."""
        bbox = (100.0, 50.0, 300.0, 150.0)
        res = kitti_bbox_to_yolo(bbox, self.img_w, self.img_h)
        self.assertIsNotNone(res)
        xc, yc, w, h = res
        self.assertAlmostEqual(xc, 200.0 / 1242.0, places=6)
        self.assertAlmostEqual(yc, 100.0 / 375.0, places=6)
        self.assertAlmostEqual(w, 200.0 / 1242.0, places=6)
        self.assertAlmostEqual(h, 100.0 / 375.0, places=6)

    def test_roundtrip_coordinate_invariance(self):
        """Tests that (pixel -> YOLO -> pixel) returns the original bounding box."""
        original_box = (100.0, 50.0, 300.0, 150.0)
        yolo_box = kitti_bbox_to_yolo(original_box, self.img_w, self.img_h)
        self.assertIsNotNone(yolo_box)
        recovered_box = yolo_to_pixel_bbox(yolo_box, self.img_w, self.img_h)
        self.assertEqual(recovered_box, (100, 50, 300, 150))

    def test_parse_kitti_line(self):
        """Tests parsing a raw KITTI 15-column line."""
        line = "Truck 0.00 0 -1.57 599.41 156.40 629.75 189.25 2.85 2.63 12.34 0.47 1.49 69.44 -1.56"
        res = parse_kitti_line(line, self.class_mapping)
        self.assertIsNotNone(res)
        cls_id, bbox = res
        self.assertEqual(cls_id, 1)
        self.assertAlmostEqual(bbox[0], 599.41)

    def test_split_dataset_proportions(self):
        """Tests that splitting partitions deterministically into 80/10/10."""
        samples = [f"sample_{i:03d}" for i in range(100)]
        splits = split_dataset(samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        self.assertEqual(len(splits["train"]), 80)
        self.assertEqual(len(splits["val"]), 10)
        self.assertEqual(len(splits["test"]), 10)
        # Ensure zero overlap
        all_ids = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
        self.assertEqual(len(all_ids), 100)

    def test_validate_yolo_line(self):
        """Tests validator checks."""
        # Valid line
        valid, msg = validate_yolo_line("0 0.5 0.5 0.2 0.3")
        self.assertTrue(valid)
        self.assertEqual(msg, "Valid")

        # Invalid class ID
        valid, msg = validate_yolo_line("9 0.5 0.5 0.2 0.3")
        self.assertFalse(valid)

        # Non-positive dimension
        valid, msg = validate_yolo_line("0 0.5 0.5 -0.1 0.3")
        self.assertFalse(valid)

    def test_audit_yolo_directory_and_prepare_dataset_with_images(self):
        """Tests end-to-end prepare_dataset with synthetic KITTI images and directory audit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            labels_dir = root / "data" / "raw" / "kitti" / "training" / "label_2"
            images_dir = root / "data" / "raw" / "kitti" / "training" / "image_2"
            labels_dir.mkdir(parents=True)
            images_dir.mkdir(parents=True)
            (root / "configs").mkdir(parents=True)
            (root / "outputs").mkdir(parents=True)

            sample_img = np.zeros((370, 1224, 3), dtype=np.uint8)
            for i in range(10):
                sid = f"{i:06d}"
                cv2.imwrite(str(images_dir / f"{sid}.png"), sample_img)
                (labels_dir / f"{sid}.txt").write_text(
                    "Car 0.00 0 -1.5 100.0 50.0 300.0 150.0 1.5 1.6 4.0 0.0 0.0 10.0 0.0\n"
                    "DontCare -1 -1 -10 10.0 10.0 20.0 20.0 -1 -1 -1 -1000 -1000 -1000 -10\n",
                    encoding="utf-8",
                )

            cfg = {
                "paths": {
                    "raw_dir": "data/raw/kitti",
                    "processed_dir": "data/processed/kitti_yolo",
                    "raw_labels_dir": "data/raw/kitti/training/label_2",
                    "raw_images_dir": "data/raw/kitti/training/image_2",
                },
                "class_mapping": self.class_mapping,
                "names": {0: "car", 1: "truck", 2: "bus", 3: "pedestrian", 4: "cyclist"},
                "split": {"train": 0.8, "val": 0.1, "test": 0.1, "random_seed": 42},
            }
            cfg_path = root / "configs" / "dataset.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            report = prepare_dataset(config_path=cfg_path, project_root=root)
            self.assertTrue(report.is_clean)
            self.assertEqual(report.total_samples, 10)
            self.assertEqual(report.total_boxes, 10)

            processed = root / "data" / "processed" / "kitti_yolo"
            self.assertEqual(len(list((processed / "images" / "train").glob("*.png"))), 8)
            self.assertEqual(len(list((processed / "images" / "val").glob("*.png"))), 1)
            self.assertEqual(len(list((processed / "images" / "test").glob("*.png"))), 1)

            split_audit = audit_yolo_directory(processed / "labels" / "train")
            self.assertTrue(split_audit.is_clean)
            self.assertEqual(split_audit.total_boxes, 8)
            self.assertGreater(split_audit.min_box_width, 0.0)
            self.assertLessEqual(split_audit.max_box_width, 1.0)


if __name__ == "__main__":
    unittest.main()
