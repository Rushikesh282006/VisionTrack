"""
VisionTrack - KITTI Dataset Preparation Pipeline
================================================
Orchestrates:
1. Optional acquisition of KITTI raw labels and images (e.g., on Google Colab).
2. Leak-free deterministic dataset partitioning (Train / Val / Test).
3. KITTI raw label parsing and coordinate conversion to normalized YOLO format.
4. Copying or symlinking matching camera images into split image directories.
5. Data integrity auditing, class-imbalance reporting, and YOLO YAML export.
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import Optional

import cv2
import yaml

from src.dataset.converter import convert_kitti_file
from src.dataset.downloader import acquire_kitti_images, acquire_kitti_labels
from src.dataset.split import split_dataset
from src.dataset.validator import (
    ValidationReport,
    audit_yolo_directory,
    generate_dataset_summary_markdown,
)
from src.utils import Timer, setup_logger

logger = setup_logger("PrepareDataset")


def _find_image_for_sample(raw_images_dir: Path, sample_id: str) -> Optional[Path]:
    """Finds the raw KITTI image file (.png or .jpg) matching `sample_id`."""
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = raw_images_dir / f"{sample_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def _place_image(src: Path, dst: Path, link_images: bool = False) -> None:
    """Places an image into the target split directory via symlink or copy."""
    if dst.exists() or dst.is_symlink():
        return
    if link_images:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def prepare_dataset(
    config_path: Path,
    project_root: Path,
    download_labels: bool = False,
    download_images: bool = False,
    link_images: bool = False,
    remove_archives: bool = False,
) -> ValidationReport:
    """Runs the full KITTI-to-YOLO dataset preparation and validation pipeline."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = project_root / config["paths"]["raw_dir"]
    raw_labels_dir = project_root / config["paths"]["raw_labels_dir"]
    raw_images_dir = project_root / config["paths"]["raw_images_dir"]
    processed_dir = project_root / config["paths"]["processed_dir"]

    if download_labels:
        acquire_kitti_labels(raw_dir)
    if download_images:
        acquire_kitti_images(raw_dir, remove_archive=remove_archives)

    if not raw_labels_dir.exists():
        raise FileNotFoundError(f"Raw KITTI labels not found at: {raw_labels_dir}")

    label_files = sorted(raw_labels_dir.glob("*.txt"))
    sample_ids = [f.stem for f in label_files]
    total_samples = len(sample_ids)
    if total_samples == 0:
        raise ValueError(f"No KITTI label files found in: {raw_labels_dir}")
    logger.info(f"Discovered {total_samples:,} raw KITTI annotation files.")

    split_cfg = config.get("split", {})
    splits = split_dataset(
        sample_ids=sample_ids,
        train_ratio=float(split_cfg.get("train", 0.80)),
        val_ratio=float(split_cfg.get("val", 0.10)),
        test_ratio=float(split_cfg.get("test", 0.10)),
        seed=int(split_cfg.get("random_seed", 42)),
    )

    # Leakage verification across splits
    train_set, val_set, test_set = set(splits["train"]), set(splits["val"]), set(splits["test"])
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise RuntimeError("Data leakage detected: overlapping sample IDs across splits!")

    processed_dir.mkdir(parents=True, exist_ok=True)
    for split_name, ids in splits.items():
        manifest_path = processed_dir / f"{split_name}.txt"
        manifest_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
        (processed_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        (processed_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)

    split_lookup = {sid: split_name for split_name, ids in splits.items() for sid in ids}
    class_mapping: dict[str, int] = config["class_mapping"]
    class_names: dict[int, str] = {int(k): v for k, v in config["names"].items()}

    has_raw_images = raw_images_dir.exists() and any(raw_images_dir.iterdir())
    if not has_raw_images:
        logger.warning(
            f"Raw KITTI images directory is missing or empty ({raw_images_dir}). "
            "Proceeding with labels-only conversion using standard KITTI resolution (1242x375). "
            "Run with --download-images on Colab before YOLO training."
        )

    image_split_counts = {"train": 0, "val": 0, "test": 0}
    default_dim_fallbacks = 0

    logger.info("Converting annotations and organizing splits...")
    with Timer("ConversionPipeline") as timer:
        for idx, sid in enumerate(sample_ids, start=1):
            label_file = raw_labels_dir / f"{sid}.txt"
            target_split = split_lookup[sid]
            img_file = _find_image_for_sample(raw_images_dir, sid) if has_raw_images else None

            if img_file is not None:
                img = cv2.imread(str(img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    _place_image(
                        img_file,
                        processed_dir / "images" / target_split / img_file.name,
                        link_images=link_images,
                    )
                    image_split_counts[target_split] += 1
                else:
                    w, h = 1242, 375
                    default_dim_fallbacks += 1
            else:
                w, h = 1242, 375
                default_dim_fallbacks += 1

            yolo_lines = convert_kitti_file(
                file_path=str(label_file),
                img_width=w,
                img_height=h,
                class_mapping=class_mapping,
            )
            target_label_file = processed_dir / "labels" / target_split / f"{sid}.txt"
            content = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
            target_label_file.write_text(content, encoding="utf-8")

            if idx % 1500 == 0 or idx == total_samples:
                logger.info(f"Processed {idx:,}/{total_samples:,} samples...")

    logger.info(
        f"Conversion completed in {timer.elapsed:.2f}s "
        f"(images populated: {sum(image_split_counts.values()):,}, "
        f"default-dimension fallbacks: {default_dim_fallbacks:,})."
    )

    # Audit converted split directories
    valid_class_ids = set(class_names.keys())
    split_reports = [
        audit_yolo_directory(processed_dir / "labels" / split_name, valid_class_ids=valid_class_ids)
        for split_name in ("train", "val", "test")
    ]

    combined_dist: dict[int, int] = {}
    empty_files: list[str] = []
    min_ws = [r.min_box_width for r in split_reports if r.total_boxes > 0]
    max_ws = [r.max_box_width for r in split_reports if r.total_boxes > 0]
    min_hs = [r.min_box_height for r in split_reports if r.total_boxes > 0]
    max_hs = [r.max_box_height for r in split_reports if r.total_boxes > 0]

    for r in split_reports:
        empty_files.extend(r.empty_label_files)
        for cid, cnt in r.class_distribution.items():
            combined_dist[cid] = combined_dist.get(cid, 0) + cnt

    combined_report = ValidationReport(
        total_samples=sum(r.total_samples for r in split_reports),
        total_boxes=sum(r.total_boxes for r in split_reports),
        class_distribution=dict(sorted(combined_dist.items())),
        empty_label_files=empty_files,
        out_of_bounds_errors=sum(r.out_of_bounds_errors for r in split_reports),
        zero_area_errors=sum(r.zero_area_errors for r in split_reports),
        invalid_class_errors=sum(r.invalid_class_errors for r in split_reports),
        parse_errors=sum(r.parse_errors for r in split_reports),
        min_box_width=min(min_ws) if min_ws else 0.0,
        max_box_width=max(max_ws) if max_ws else 0.0,
        min_box_height=min(min_hs) if min_hs else 0.0,
        max_box_height=max(max_hs) if max_hs else 0.0,
    )

    split_counts = {k: len(v) for k, v in splits.items()}
    summary_path = project_root / "outputs" / "dataset_summary.md"
    generate_dataset_summary_markdown(
        report=combined_report,
        output_path=summary_path,
        split_counts=split_counts,
        class_names=class_names,
        image_split_counts=image_split_counts,
        seed=int(split_cfg.get("random_seed", 42)),
    )

    # Export Ultralytics YOLO dataset YAML
    yolo_yaml_path = project_root / "configs" / "traffic_kitti.yaml"
    yolo_config_data = {
        "path": str(config["paths"]["processed_dir"]),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    with open(yolo_yaml_path, "w", encoding="utf-8") as f_yaml:
        yaml.dump(yolo_config_data, f_yaml, sort_keys=False)

    logger.info(f"Exported dataset summary: {summary_path}")
    logger.info(f"Exported YOLO dataset config: {yolo_yaml_path}")
    return combined_report


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionTrack KITTI-to-YOLO Dataset Preparation")
    parser.add_argument("--config", type=str, default="configs/dataset.yaml", help="Path to dataset config YAML")
    parser.add_argument("--download-labels", action="store_true", help="Download raw KITTI labels if absent")
    parser.add_argument("--download-images", action="store_true", help="Download raw KITTI images (~12.6 GB)")
    parser.add_argument("--link-images", action="store_true", help="Symlink images instead of copying")
    parser.add_argument("--remove-archives", action="store_true", help="Remove downloaded .zip after extraction")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = (project_root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)

    report = prepare_dataset(
        config_path=config_path,
        project_root=project_root,
        download_labels=args.download_labels,
        download_images=args.download_images,
        link_images=args.link_images,
        remove_archives=args.remove_archives,
    )

    print("\n" + "=" * 55)
    print("        KITTI DATASET PREPARATION COMPLETED")
    print("=" * 55)
    print(f"Total label files:    {report.total_samples:,}")
    print(f"Total bounding boxes: {report.total_boxes:,}")
    print(f"Class distribution:   {report.class_distribution}")
    print(f"Empty label files:    {len(report.empty_label_files):,}")
    print(f"Data audit status:    {'100% CLEAN' if report.is_clean else 'ISSUES FOUND'}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
