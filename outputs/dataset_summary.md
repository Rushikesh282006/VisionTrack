# VisionTrack — Dataset Quality & Engineering Summary

**Dataset**: KITTI 2D Object Detection Benchmark  
**Target Format**: Ultralytics YOLO (`class_id x_center y_center width height` normalized)  
**Verification Status**: PASSED (100% Clean)

---

## 1. Dataset Partitioning

| Split | Label Count | Image Count | Percentage |
|---|---:|---:|---:|
| **Train** | 5,984 | 0 | 80.0% |
| **Validation** | 748 | 0 | 10.0% |
| **Holdout Test** | 749 | 0 | 10.0% |
| **Total** | **7,481** | **0** | **100.0%** |

---

## 2. Object Class Distribution & Imbalance Audit

| Class ID | Target Class Name | Ground Truth Count | Proportion |
|:---:|---|---:|---:|
| `0` | **car** | 31,656 | 79.9% |
| `1` | **truck** | 1,094 | 2.8% |
| `2` | **bus** | 511 | 1.3% |
| `3` | **pedestrian** | 4,709 | 11.9% |
| `4` | **cyclist** | 1,627 | 4.1% |
| **Total** | | **39,597** | **100.0%** |

- **Max-to-Min Class Imbalance Ratio**: `61.9x` (`car` dominates while `bus`/`truck` are minority classes; monitor per-class AP in Phase 1 evaluation).

---

## 3. Data Integrity & Validation Checks

| Validation Invariant | Result | Description |
|---|---:|---|
| **Zero-Area / Inverted Boxes** | 0 | Boxes with `w <= 0` or `h <= 0` |
| **Out-of-Bounds Coordinates** | 0 | Boxes outside `[0.0, 1.0]` |
| **Invalid Class IDs** | 0 | Labels outside allowed IDs |
| **Malformed / Parse Errors** | 0 | Unparseable annotation lines |
| **Empty Annotation Files** | 0 | Background frames with only `DontCare`/no target objects |
| **Normalized Width Range** | 0.0001 – 0.4681 | Observed min/max normalized box width |
| **Normalized Height Range** | 0.0338 – 1.0000 | Observed min/max normalized box height |

---

## 4. Engineering Takeaways & Leakage Audit
- `DontCare` and `Misc` labels from raw KITTI annotations are filtered out before conversion.
- Pixel boxes are clamped to image bounds before normalization.
- Split manifests are deterministically partitioned with `seed=42` and zero overlap across `train`, `val`, and `test`.
- **Image Availability**: Labels-only local preparation (`0/7,481` images present on disk). Run `prepare_dataset.py` on Colab after acquiring KITTI `image_2` before training.
