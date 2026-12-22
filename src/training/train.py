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


def is_resumable_checkpoint(
    ckpt_path: Union[str, Path],
    target_epochs: Optional[int] = None,
) -> tuple[bool, int]:
    """
    Checks whether an Ultralytics `.pt` checkpoint represents an incomplete run.

    Ultralytics sets `epoch = 0, 1, ...` on per-epoch checkpoints and resets
    `epoch = -1` once training finishes or early-stops cleanly.

    Returns:
        (is_resumable, next_1_based_epoch_or_raw_epoch)
    """
    path = Path(ckpt_path)
    if not path.exists() or not path.is_file():
        return False, -2

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        logger.warning(f"Could not inspect checkpoint {path}: {exc}")
        return False, -2

    if not isinstance(ckpt, dict):
        return False, -2

    last_epoch = ckpt.get("epoch", -1)
    if last_epoch is None or int(last_epoch) < 0:
        return False, -1

    total = target_epochs
    if total is None:
        total = (ckpt.get("train_args") or {}).get("epochs")
    if total is not None and (int(last_epoch) + 1) >= int(total):
        return False, int(last_epoch)

    return True, int(last_epoch) + 1


def sync_checkpoint_backup(
    save_dir: Union[str, Path],
    export_dir: Union[str, Path],
    run_name: str,
) -> None:
    """Copies `last.pt`, `best.pt`, and `results.csv` to persistent storage (e.g. Drive)."""
    src_dir = Path(save_dir)
    dst_dir = Path(export_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    file_pairs = [
        (src_dir / "weights" / "last.pt", dst_dir / f"{run_name}_last.pt"),
        (src_dir / "weights" / "best.pt", dst_dir / f"{run_name}_best.pt"),
        (src_dir / "results.csv", dst_dir / f"{run_name}_results.csv"),
    ]
    for src, dst in file_pairs:
        if src.exists() and src.is_file():
            shutil.copy2(src, dst)


def resolve_resume_checkpoint(
    run_name: str,
    local_save_dir: Path,
    checkpoint_export_dir: Optional[Union[str, Path]],
    resume_from: Optional[Union[str, Path]] = None,
    target_epochs: Optional[int] = None,
) -> Optional[Path]:
    """
    Finds an incomplete checkpoint (`last.pt`) to resume from.
    If restored from persistent backup (`checkpoint_export_dir`), copies `last.pt`,
    `best.pt`, and `results.csv` into `local_save_dir` so training continues cleanly.
    """
    if resume_from is not None:
        explicit = Path(resume_from)
        can_resume, _ = is_resumable_checkpoint(explicit, target_epochs=target_epochs)
        if not can_resume:
            raise ValueError(f"Explicit resume checkpoint is not incomplete/resumable: {explicit}")
        return explicit

    local_last = local_save_dir / "weights" / "last.pt"
    can_resume_local, _ = is_resumable_checkpoint(local_last, target_epochs=target_epochs)
    if can_resume_local:
        return local_last

    if checkpoint_export_dir:
        backup_dir = Path(checkpoint_export_dir)
        backup_last = backup_dir / f"{run_name}_last.pt"
        can_resume_backup, next_ep = is_resumable_checkpoint(
            backup_last, target_epochs=target_epochs
        )
        if can_resume_backup:
            (local_save_dir / "weights").mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_last, local_last)
            backup_best = backup_dir / f"{run_name}_best.pt"
            if backup_best.exists():
                shutil.copy2(backup_best, local_save_dir / "weights" / "best.pt")
            backup_csv = backup_dir / f"{run_name}_results.csv"
            if backup_csv.exists():
                shutil.copy2(backup_csv, local_save_dir / "results.csv")
            logger.info(
                f"Restored Drive checkpoint '{backup_last}' into '{local_last}' "
                f"(resuming from epoch {next_ep + 1})."
            )
            return local_last

    return None


def train_model(
    config: dict[str, Any],
    device: str = "auto",
    track_experiment: bool = True,
    experiment_name: str = "VisionTrack-KITTI",
    tracking_uri: Optional[Union[str, Path]] = None,
    checkpoint_export_dir: Optional[Union[str, Path]] = None,
    validate_dataset: bool = True,
    auto_resume: bool = True,
    resume_from: Optional[Union[str, Path]] = None,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """
    Initializes the configured YOLO architecture and runs fine-tuning with
    early stopping, per-epoch persistent backup, disconnect auto-resume,
    validation evaluation, and MLflow experiment tracking.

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
    run_name = str(config.get("name", Path(model_spec).stem))
    project_dir = Path(config.get("project", "runs/train"))
    local_save_dir = project_dir / run_name
    target_epochs = int(config.get("epochs", 50))
    train_args = {k: v for k, v in config.items() if k != "model"}

    resume_ckpt: Optional[Path] = None
    already_completed_best: Optional[Path] = None

    if not force_retrain and (auto_resume or resume_from is not None):
        resume_ckpt = resolve_resume_checkpoint(
            run_name=run_name,
            local_save_dir=local_save_dir,
            checkpoint_export_dir=checkpoint_export_dir,
            resume_from=resume_from,
            target_epochs=target_epochs,
        )
        # Check if persistent Drive backup already finished training earlier
        if resume_ckpt is None and checkpoint_export_dir:
            backup_dir = Path(checkpoint_export_dir)
            backup_last = backup_dir / f"{run_name}_last.pt"
            backup_best = backup_dir / f"{run_name}_best.pt"
            if backup_best.exists() and backup_last.exists():
                can_res, raw_ep = is_resumable_checkpoint(backup_last, target_epochs=target_epochs)
                if not can_res and raw_ep == -1:
                    (local_save_dir / "weights").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(backup_best, local_save_dir / "weights" / "best.pt")
                    shutil.copy2(backup_last, local_save_dir / "weights" / "last.pt")
                    backup_csv = backup_dir / f"{run_name}_results.csv"
                    if backup_csv.exists():
                        shutil.copy2(backup_csv, local_save_dir / "results.csv")
                    already_completed_best = local_save_dir / "weights" / "best.pt"

    tracker = ExperimentTracker(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        enabled=track_experiment,
    )

    with tracker.start_run(
        run_name=run_name,
        tags={
            "model_spec": model_spec,
            "device": selected_device,
            "resumed": str(resume_ckpt is not None),
        },
    ):
        tracker.log_params({"model": model_spec, "device": selected_device, **train_args})

        if already_completed_best is not None:
            logger.info(
                f"Found already-completed Drive checkpoint at '{already_completed_best}'. "
                "Skipping retraining (pass force_retrain=True to train from scratch)."
            )
            save_dir = local_save_dir
            results_csv = save_dir / "results.csv"
            best_weights = already_completed_best
        else:
            if resume_ckpt is not None:
                logger.info(f"Resuming interrupted training from: {resume_ckpt}")
                model = YOLO(str(resume_ckpt))
            else:
                logger.info(f"Initializing explicit model '{model_spec}' on device='{selected_device}'...")
                model = YOLO(model_spec)

            if checkpoint_export_dir:
                def _on_fit_epoch_end(trainer_obj: Any) -> None:
                    trainer_save_dir = Path(getattr(trainer_obj, "save_dir", local_save_dir))
                    sync_checkpoint_backup(trainer_save_dir, checkpoint_export_dir, run_name)
                    epoch_done = getattr(trainer_obj, "epoch", -1) + 1
                    logger.info(
                        f"Synced epoch {epoch_done} checkpoint (last.pt / best.pt / results.csv) "
                        f"to '{checkpoint_export_dir}'."
                    )

                model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

            if resume_ckpt is not None:
                train_results = model.train(
                    resume=str(resume_ckpt),
                    data=config["data"],
                    device=selected_device,
                    save_dir=str(local_save_dir),
                )
            else:
                train_results = model.train(**train_args, device=selected_device)

            save_dir = Path(getattr(train_results, "save_dir", local_save_dir))
            results_csv = save_dir / "results.csv"
            best_weights = save_dir / "weights" / "best.pt"

            if checkpoint_export_dir:
                sync_checkpoint_backup(save_dir, checkpoint_export_dir, run_name)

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
            "resumed": resume_ckpt is not None,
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

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionTrack Configurable YOLO Fine-Tuning")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Training config YAML")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', '0')")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    parser.add_argument("--export-dir", type=str, default=None, help="Optional per-epoch checkpoint backup directory")
    parser.add_argument("--resume", type=str, default=None, help="Explicit last.pt checkpoint path to resume from")
    parser.add_argument("--no-auto-resume", action="store_true", help="Disable automatic resume from saved last.pt")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore existing checkpoints and train from epoch 1")
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    logger.info(f"Starting training for up to {cfg.get('epochs', 50)} epochs with model={cfg.get('model')}...")
    results = train_model(
        cfg,
        device=args.device,
        track_experiment=not args.no_mlflow,
        checkpoint_export_dir=args.export_dir,
        auto_resume=not args.no_auto_resume,
        resume_from=args.resume,
        force_retrain=args.force_retrain,
    )
    print("\nTraining complete! Validation metrics:")
    for key in ("precision", "recall", "map50", "map50_95", "model_size_mb"):
        print(f"  {key}: {results.get(key)}")


if __name__ == "__main__":
    main()
