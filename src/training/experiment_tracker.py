"""
VisionTrack - MLflow Experiment Tracking Wrapper
================================================
Provides structured parameter, metric, loss-curve, and artifact logging for
training and evaluation runs without coupling core CV logic to MLflow internals.
"""

from contextlib import contextmanager
import csv
import os
from pathlib import Path
from typing import Any, Iterator, Optional, Union

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "true")

import mlflow

from src.utils import setup_logger

logger = setup_logger("ExperimentTracker")


def flatten_params(params: dict[str, Any], parent_key: str = "") -> dict[str, Any]:
    """Flattens nested config dicts into dot-separated MLflow-safe parameter keys."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        full_key = f"{parent_key}.{key}" if parent_key else str(key)
        if isinstance(value, dict):
            flat.update(flatten_params(value, parent_key=full_key))
        elif isinstance(value, (list, tuple)):
            flat[full_key] = ",".join(str(v) for v in value)
        elif value is None or isinstance(value, (str, int, float, bool)):
            flat[full_key] = value
        else:
            flat[full_key] = str(value)
    return flat


def _sanitize_metric_name(name: str) -> str:
    """Converts metric names (e.g. 'metrics/mAP50(B)') into valid MLflow metric keys."""
    cleaned = name.strip()
    for bad, good in [("(", "_"), (")", ""), (" ", "_"), (":", "_")]:
        cleaned = cleaned.replace(bad, good)
    return cleaned


class ExperimentTracker:
    """Wrapper around MLflow for VisionTrack training and evaluation experiments."""

    def __init__(
        self,
        experiment_name: str = "VisionTrack-KITTI",
        tracking_uri: Optional[Union[str, Path]] = None,
        enabled: bool = True,
    ) -> None:
        self.experiment_name = experiment_name
        self.enabled = enabled
        self._active_run = None
        artifact_dir: Optional[Path] = None

        if tracking_uri is None:
            default_dir = Path("mlruns").resolve()
            default_dir.mkdir(parents=True, exist_ok=True)
            self.tracking_uri = f"sqlite:///{(default_dir / 'mlflow.db').as_posix()}"
            artifact_dir = default_dir / "artifacts"
        elif isinstance(tracking_uri, Path) or (
            isinstance(tracking_uri, str)
            and "://" not in tracking_uri
            and not tracking_uri.startswith("sqlite:")
        ):
            resolved = Path(tracking_uri).resolve()
            if resolved.suffix == ".db":
                resolved.parent.mkdir(parents=True, exist_ok=True)
                self.tracking_uri = f"sqlite:///{resolved.as_posix()}"
                artifact_dir = resolved.parent / "artifacts"
            else:
                resolved.mkdir(parents=True, exist_ok=True)
                self.tracking_uri = f"sqlite:///{(resolved / 'mlflow.db').as_posix()}"
                artifact_dir = resolved / "artifacts"
        else:
            self.tracking_uri = str(tracking_uri)

        if self.enabled:
            mlflow.set_tracking_uri(self.tracking_uri)
            if artifact_dir is not None:
                artifact_dir.mkdir(parents=True, exist_ok=True)
                client = mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)
                if client.get_experiment_by_name(self.experiment_name) is None:
                    mlflow.create_experiment(
                        self.experiment_name,
                        artifact_location=artifact_dir.as_uri(),
                    )
            mlflow.set_experiment(self.experiment_name)

    @contextmanager
    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[dict[str, str]] = None,
    ) -> Iterator[Optional[str]]:
        """Starts an MLflow run context and yields its run_id (or None if disabled)."""
        if not self.enabled:
            yield None
            return

        with mlflow.start_run(run_name=run_name, tags=tags) as run:
            self._active_run = run
            try:
                yield run.info.run_id
            finally:
                self._active_run = None

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or not params:
            return
        flat = flatten_params(params)
        # MLflow limits single log_params batch to 100 entries; chunk safely
        items = list(flat.items())
        for i in range(0, len(items), 100):
            mlflow.log_params(dict(items[i : i + 100]))

    def log_metrics(self, metrics: dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or not metrics:
            return
        numeric: dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                numeric[_sanitize_metric_name(str(k))] = float(v)
        if numeric:
            mlflow.log_metrics(numeric, step=step)

    def log_artifact(self, path: Union[str, Path], artifact_path: Optional[str] = None) -> None:
        if not self.enabled:
            return
        file_path = Path(path)
        if file_path.exists():
            mlflow.log_artifact(str(file_path), artifact_path=artifact_path)
        else:
            logger.warning(f"Skipping missing MLflow artifact: {file_path}")

    def log_ultralytics_results_csv(self, results_csv: Union[str, Path]) -> list[dict[str, float]]:
        """
        Parses Ultralytics `results.csv` and logs epoch-level training/validation
        losses and detection metrics into the active MLflow run.
        """
        csv_path = Path(results_csv)
        if not csv_path.exists():
            logger.warning(f"Results CSV not found at: {csv_path}")
            return []

        history: list[dict[str, float]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                epoch_val = row.get("epoch", row.get(" epoch"))
                step = int(float(epoch_val)) if epoch_val is not None and str(epoch_val).strip() else idx
                parsed_row: dict[str, float] = {}
                for raw_key, raw_val in row.items():
                    if raw_key is None or raw_val is None:
                        continue
                    key = raw_key.strip()
                    if key == "epoch":
                        continue
                    try:
                        parsed_row[key] = float(str(raw_val).strip())
                    except ValueError:
                        continue
                if parsed_row:
                    self.log_metrics(parsed_row, step=step)
                    history.append(parsed_row)

        if history:
            self.log_artifact(csv_path, artifact_path="training")
        return history
