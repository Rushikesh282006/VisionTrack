"""
VisionTrack Training & Metrics Module
=====================================
Contains fine-tuning pipelines, loss metric computations (IoU, CIoU),
MLflow experiment tracking, and hyperparameter configuration loaders.
"""

from src.training.experiment_tracker import ExperimentTracker, flatten_params
from src.training.metrics import compute_iou
from src.training.train import (
    load_train_config,
    resolve_train_device,
    train_model,
    validate_training_dataset,
)

__all__ = [
    "compute_iou",
    "load_train_config",
    "resolve_train_device",
    "validate_training_dataset",
    "train_model",
    "ExperimentTracker",
    "flatten_params",
]
