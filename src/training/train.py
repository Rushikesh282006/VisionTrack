"""
VisionTrack - Configurable YOLO Fine-Tuning Runner
===================================================
Executes validated Ultralytics YOLO fine-tuning with explicit device selection,
dataset readiness checks, MLflow experiment tracking, and checkpoint export.
"""

import argparse
from pathlib import Path
import shutil
from typing import Any, Optional, Union

import torch
from ultralytics import YOLO
import yaml

from src.evaluation.detection_metrics import (
    evaluate_yolo_checkpoint,
    parse_training_losses,
)
from src.training.experiment_tracker import ExperimentTracker
from src.utils import setup_logger

logger = setup_logger("VisionTrackTrainer")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_train_config(config_path: str = "configs/train_config.yaml") -> dict[str, Any]:
    """Reads and parses the YAML training configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Training config at {config_path} must be a YAML mapping.")
    return config


def resolve_train_device(device: Optional[Union[str, int]] = "auto") -> str:
    """Resolves explicit training device without overriding user-specified CPU/GPU choices."""
    if device is None or str(device).lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return str(device)


def validate_training_dataset(data_yaml_path: Union[str, Path]) -> dict[str, int]:
    """
    Verifies that the YOLO dataset YAML exists and both train/val image directories
    contain image files before starting GPU/CPU training.
    """
    yaml_path = Path(data_yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_root = Path(data_cfg.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (Path.cwd() / dataset_root).resolve()

    counts: dict[str, int] = {}
    for split_key in ("train", "val"):
        rel = data_cfg.get(split_key)
        if not rel:
            raise ValueError(f"Missing '{split_key}' key in dataset config: {yaml_path}")
        split_dir = (dataset_root / rel).resolve()
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Dataset '{split_key}' image directory does not exist: {split_dir}. "
                "Run `python prepare_dataset.py --download-images` (e.g. in Colab) first."
            )
        img_count = sum(
            1 for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if img_count == 0:
            raise FileNotFoundError(
                f"Dataset '{split_key}' image directory is empty: {split_dir}. "
                "Populate images before running training."
            )
        counts[split_key] = img_count

    return counts


def train_model(
    config: dict[str, Any],
    device: str = "auto",
    track_experiment: bool = True,
    experiment_name: str = "VisionTrack-KITTI",
    tracking_uri: Optional[Union[str, Path]] = None,
    checkpoint_export_dir: Optional[Union[str, Path]] = None,
    validate_dataset: bool = True,
) -> dict[str, Any]:
    """
    Initializes the configured YOLO architecture and runs fine-tuning with
    early stopping, validation evaluation, and MLflow experiment tracking.

    Returns:
        dict: Summary of validation metrics, loss stats, save directory, and best checkpoint path.
    """
    if "model" not in config or "data" not in config:
        raise ValueError("Training config must specify both 'model' and 'data'.")

    if validate_dataset:
        split_img_counts = validate_training_dataset(config["data"])
        logger.info(f"Verified dataset images ready: {split_img_counts}")

    selected_device = resolve_train_device(device)
    model_spec = str(config["model"])
    train_args = {k: v for k, v in config.items() if k != "model"}

    logger.info(f"Initializing explicit model '{model_spec}' on device='{selected_device}'...")
    model = YOLO(model_spec)

    tracker = ExperimentTracker(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        enabled=track_experiment,
    )
    run_name = str(config.get("name", Path(model_spec).stem))

    with tracker.start_run(
        run_name=run_name,
        tags={"model_spec": model_spec, "device": selected_device},
    ):
        tracker.log_params({"model": model_spec, "device": selected_device, **train_args})

        train_results = model.train(**train_args, device=selected_device)
        save_dir = Path(getattr(train_results, "save_dir", Path(config.get("project", "runs/train")) / run_name))
        results_csv = save_dir / "results.csv"
        best_weights = save_dir / "weights" / "best.pt"

        if results_csv.exists():
            tracker.log_ultralytics_results_csv(results_csv)

        eval_weights = best_weights if best_weights.exists() else model_spec
        val_report = evaluate_yolo_checkpoint(
            model_path=eval_weights,
            data_yaml=config["data"],
            split="val",
            imgsz=int(config.get("imgsz", 640)),
            batch=int(config.get("batch", 16)),
            device=selected_device,
            results_csv=results_csv if results_csv.exists() else None,
            model_name=run_name,
        )

        metrics: dict[str, Any] = {
            "precision": val_report.precision,
            "recall": val_report.recall,
            "map50": val_report.map50,
            "map50_95": val_report.map50_95,
            "per_class_ap50": val_report.per_class_ap50,
            "final_losses": parse_training_losses(results_csv) if results_csv.exists() else {},
            "model_size_mb": val_report.model_size_mb,
            "save_dir": str(save_dir),
            "best_weights": str(best_weights) if best_weights.exists() else "",
        }

        tracker.log_metrics({
            "val_precision": val_report.precision,
            "val_recall": val_report.recall,
            "val_map50": val_report.map50,
            "val_map50_95": val_report.map50_95,
            "model_size_mb": val_report.model_size_mb,
            **{f"ap50_{k}": v for k, v in val_report.per_class_ap50.items()},
        })

        for artifact_name in ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png"):
            art_path = save_dir / artifact_name
            if art_path.exists():
                tracker.log_artifact(art_path, artifact_path="plots")
        if best_weights.exists():
            tracker.log_artifact(best_weights, artifact_path="weights")

        if checkpoint_export_dir and best_weights.exists():
            export_dir = Path(checkpoint_export_dir)
            export_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_weights, export_dir / f"{run_name}_best.pt")
            logger.info(f"Exported best checkpoint to: {export_dir / f'{run_name}_best.pt'}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionTrack Configurable YOLO Fine-Tuning")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Training config YAML")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', '0')")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    parser.add_argument("--export-dir", type=str, default=None, help="Optional checkpoint backup directory")
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    logger.info(f"Starting training for up to {cfg.get('epochs', 50)} epochs with model={cfg.get('model')}...")
    results = train_model(
        cfg,
        device=args.device,
        track_experiment=not args.no_mlflow,
        checkpoint_export_dir=args.export_dir,
    )
    print("\nTraining complete! Validation metrics:")
    for key in ("precision", "recall", "map50", "map50_95", "model_size_mb"):
        print(f"  {key}: {results.get(key)}")


if __name__ == "__main__":
    main()
