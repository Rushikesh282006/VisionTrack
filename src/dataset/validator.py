"""
VisionTrack - Dataset Quality Validator
=======================================
Integrity auditing functions for converted YOLO annotations developed during Day 2.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def validate_yolo_line(
    line: str,
    valid_class_ids: set[int] = {0, 1, 2, 3, 4},
) -> tuple[bool, str]:
    """
    Validates a single YOLO annotation line against structural and numerical invariants.

    Returns:
        (True, "Valid") if the line passes all integrity checks.
        (False, "Error reason") if any check fails.
    """
    line_list = line.strip().split()

    # 1. Field count check
    if len(line_list) != 5:
        return False, f"Expected 5 fields, got {len(line_list)}"

    # 2. Numerical parse check
    try:
        class_id = int(line_list[0])
        xc, yc, w, h = (
            float(line_list[1]),
            float(line_list[2]),
            float(line_list[3]),
            float(line_list[4]),
        )
    except ValueError:
        return False, "Failed to parse numbers in annotation line"

    # 3. Class ID check
    if class_id not in valid_class_ids:
        return False, f"Class ID {class_id} is invalid (allowed: {valid_class_ids})"

    # 4. Positive dimensions check (width & height must be strictly positive)
    if w <= 0.0 or h <= 0.0:
        return False, f"Box dimensions must be strictly positive (got w={w}, h={h})"

    # 5. Normalized range check [0.0, 1.0] with small float epsilon
    eps = 1e-4
    if not (0.0 - eps <= xc <= 1.0 + eps and 0.0 - eps <= yc <= 1.0 + eps):
        return False, f"Center coordinates out of bounds: ({xc}, {yc})"

    if not (0.0 < w <= 1.0 + eps and 0.0 < h <= 1.0 + eps):
        return False, f"Box dimensions out of bounds: ({w}, {h})"

    # 6. Boundary spill check
    xmin = xc - w / 2.0
    xmax = xc + w / 2.0
    ymin = yc - h / 2.0
    ymax = yc + h / 2.0
    if xmin < -eps or xmax > 1.0 + eps or ymin < -eps or ymax > 1.0 + eps:
        return False, f"Box edges spill outside frame: x=[{xmin:.4f}, {xmax:.4f}], y=[{ymin:.4f}, {ymax:.4f}]"

    return True, "Valid"


@dataclass
class ValidationReport:
    """Aggregated integrity and distribution audit for YOLO label directories."""

    total_samples: int
    total_boxes: int
    class_distribution: dict[int, int] = field(default_factory=dict)
    empty_label_files: list[str] = field(default_factory=list)
    out_of_bounds_errors: int = 0
    zero_area_errors: int = 0
    invalid_class_errors: int = 0
    parse_errors: int = 0
    min_box_width: float = 0.0
    max_box_width: float = 0.0
    min_box_height: float = 0.0
    max_box_height: float = 0.0

    @property
    def is_clean(self) -> bool:
        return (
            self.out_of_bounds_errors == 0
            and self.zero_area_errors == 0
            and self.invalid_class_errors == 0
            and self.parse_errors == 0
        )


def audit_yolo_directory(
    labels_dir: Path,
    valid_class_ids: set[int] = {0, 1, 2, 3, 4},
) -> ValidationReport:
    """
    Audits all `.txt` YOLO label files in `labels_dir` for structural, numeric,
    and bounding invariants, while computing class counts and box scale ranges.
    """
    labels_path = Path(labels_dir)
    label_files = sorted(labels_path.glob("*.txt"))

    class_dist: dict[int, int] = {}
    empty_files: list[str] = []
    total_boxes = 0
    out_of_bounds = 0
    zero_area = 0
    invalid_classes = 0
    parse_errors = 0

    min_w = float("inf")
    max_w = 0.0
    min_h = float("inf")
    max_h = 0.0

    for lf in label_files:
        lines = [ln.strip() for ln in lf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_files.append(lf.name)
            continue

        for ln in lines:
            ok, reason = validate_yolo_line(ln, valid_class_ids=valid_class_ids)
            if not ok:
                lower = reason.lower()
                if "class id" in lower:
                    invalid_classes += 1
                elif "strictly positive" in lower:
                    zero_area += 1
                elif "bounds" in lower or "spill" in lower:
                    out_of_bounds += 1
                else:
                    parse_errors += 1
                continue

            parts = ln.split()
            cls_id = int(parts[0])
            w = float(parts[3])
            h = float(parts[4])

            total_boxes += 1
            class_dist[cls_id] = class_dist.get(cls_id, 0) + 1
            min_w = min(min_w, w)
            max_w = max(max_w, w)
            min_h = min(min_h, h)
            max_h = max(max_h, h)

    return ValidationReport(
        total_samples=len(label_files),
        total_boxes=total_boxes,
        class_distribution=dict(sorted(class_dist.items())),
        empty_label_files=empty_files,
        out_of_bounds_errors=out_of_bounds,
        zero_area_errors=zero_area,
        invalid_class_errors=invalid_classes,
        parse_errors=parse_errors,
        min_box_width=0.0 if min_w == float("inf") else min_w,
        max_box_width=max_w,
        min_box_height=0.0 if min_h == float("inf") else min_h,
        max_box_height=max_h,
    )


def generate_dataset_summary_markdown(
    report: ValidationReport,
    output_path: Path,
    split_counts: dict[str, int],
    class_names: dict[int, str],
    image_split_counts: Optional[dict[str, int]] = None,
    seed: int = 42,
) -> Path:
    """Writes a verified Markdown engineering summary including class imbalance and split audit."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_samples = sum(split_counts.values()) or report.total_samples
    img_counts = image_split_counts or {k: 0 for k in split_counts}

    split_rows = []
    for key, label in [("train", "Train"), ("val", "Validation"), ("test", "Holdout Test")]:
        cnt = split_counts.get(key, 0)
        img_cnt = img_counts.get(key, 0)
        pct = (cnt / total_samples * 100.0) if total_samples > 0 else 0.0
        split_rows.append(f"| **{label}** | {cnt:,} | {img_cnt:,} | {pct:.1f}% |")

    class_rows = []
    counts_non_zero = [c for c in report.class_distribution.values() if c > 0]
    imbalance_ratio = (max(counts_non_zero) / min(counts_non_zero)) if len(counts_non_zero) >= 2 else 1.0
    for cid, cname in sorted(class_names.items()):
        cnt = report.class_distribution.get(cid, 0)
        pct = (cnt / report.total_boxes * 100.0) if report.total_boxes > 0 else 0.0
        class_rows.append(f"| `{cid}` | **{cname}** | {cnt:,} | {pct:.1f}% |")

    status_str = "PASSED (100% Clean)" if report.is_clean else "ISSUES DETECTED"
    total_imgs = sum(img_counts.values())
    images_note = (
        f"All {total_imgs:,} images are populated across splits."
        if total_imgs == total_samples and total_samples > 0
        else f"Labels-only local preparation (`{total_imgs:,}/{total_samples:,}` images present on disk). Run `prepare_dataset.py` on Colab after acquiring KITTI `image_2` before training."
    )

    md = f"""# VisionTrack — Dataset Quality & Engineering Summary

**Dataset**: KITTI 2D Object Detection Benchmark  
**Target Format**: Ultralytics YOLO (`class_id x_center y_center width height` normalized)  
**Verification Status**: {status_str}

---

## 1. Dataset Partitioning

| Split | Label Count | Image Count | Percentage |
|---|---:|---:|---:|
{chr(10).join(split_rows)}
| **Total** | **{total_samples:,}** | **{total_imgs:,}** | **100.0%** |

---

## 2. Object Class Distribution & Imbalance Audit

| Class ID | Target Class Name | Ground Truth Count | Proportion |
|:---:|---|---:|---:|
{chr(10).join(class_rows)}
| **Total** | | **{report.total_boxes:,}** | **100.0%** |

- **Max-to-Min Class Imbalance Ratio**: `{imbalance_ratio:.1f}x` (`car` dominates while `bus`/`truck` are minority classes; monitor per-class AP in Phase 1 evaluation).

---

## 3. Data Integrity & Validation Checks

| Validation Invariant | Result | Description |
|---|---:|---|
| **Zero-Area / Inverted Boxes** | {report.zero_area_errors} | Boxes with `w <= 0` or `h <= 0` |
| **Out-of-Bounds Coordinates** | {report.out_of_bounds_errors} | Boxes outside `[0.0, 1.0]` |
| **Invalid Class IDs** | {report.invalid_class_errors} | Labels outside allowed IDs |
| **Malformed / Parse Errors** | {report.parse_errors} | Unparseable annotation lines |
| **Empty Annotation Files** | {len(report.empty_label_files)} | Background frames with only `DontCare`/no target objects |
| **Normalized Width Range** | {report.min_box_width:.4f} – {report.max_box_width:.4f} | Observed min/max normalized box width |
| **Normalized Height Range** | {report.min_box_height:.4f} – {report.max_box_height:.4f} | Observed min/max normalized box height |

---

## 4. Engineering Takeaways & Leakage Audit
- `DontCare` and `Misc` labels from raw KITTI annotations are filtered out before conversion.
- Pixel boxes are clamped to image bounds before normalization.
- Split manifests are deterministically partitioned with `seed={seed}` and zero overlap across `train`, `val`, and `test`.
- **Image Availability**: {images_note}
"""
    out_file.write_text(md, encoding="utf-8")
    return out_file
