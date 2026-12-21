"""
VisionTrack - Independent Background Video Worker (Phase 4)
===========================================================
Executes queued video detection, ByteTrack tracking, and tripwire counting
outside the FastAPI request cycle. Loads YOLO weights ONCE per worker process.
"""

from pathlib import Path
from typing import Any, Optional

import cv2
import redis
from sqlalchemy import Engine
import yaml

from src.analytics import DensityHeatmap, EventProcessor, TrafficStatsAggregator
from src.database.connection import get_session_factory
from src.database.models import JobStatus
from src.database.repositories import JobRepository
from src.detection import YOLODetector
from src.pipeline import VideoPipeline
from src.tracking.counter import CountingLine, MultiLineCounter
from src.tracking.tracker import ByteTrackTracker
from src.utils import get_device, setup_logger
from src.workers.queue import (
    get_redis_connection,
    is_job_cancelled,
    publish_job_progress,
)

logger = setup_logger("VideoWorker")

# Process-wide singleton detector (loaded once per worker process, NOT per job/frame)
_WORKER_DETECTOR: Optional[YOLODetector] = None


class JobCancelledError(RuntimeError):
    """Raised internally when a running video job is cancelled by the user."""


def get_worker_detector() -> YOLODetector:
    """Returns process-cached YOLODetector, initializing it on first call."""
    global _WORKER_DETECTOR
    if _WORKER_DETECTOR is None:
        from src.api.app import find_weights
        model_path = find_weights()
        device = get_device()
        logger.info(f"Worker initializing singleton YOLODetector from {model_path} on {device}...")
        _WORKER_DETECTOR = YOLODetector(model_path=model_path, device=device)
    return _WORKER_DETECTOR


def process_video_job(
    job_id: str,
    engine: Optional[Engine] = None,
    redis_conn: Optional[redis.Redis] = None,
    detector: Optional[YOLODetector] = None,
) -> dict[str, Any]:
    """
    RQ worker entrypoint for processing a queued `VideoJob`.
    Accepts optional `engine`, `redis_conn`, and `detector` overrides for clean unit testing.
    """
    SessionFactory = get_session_factory(engine)
    r_conn = redis_conn
    if r_conn is None:
        try:
            r_conn = get_redis_connection()
        except Exception:
            r_conn = None

    with SessionFactory() as db:
        repo = JobRepository(db)

        # TODO (Task 8A): Implement the worker lifecycle around `VideoPipeline`:
        # 1. Fetch `job = repo.get_job(job_id)`. If `job is None`: raise ValueError(f"Job not found: {job_id}").
        # 2. If `job.status == JobStatus.CANCELLED.value` or `is_job_cancelled(r_conn, job_id)`:
        #       repo.update_status(job_id, JobStatus.CANCELLED.value)
        #       publish_job_progress(r_conn, job_id, {"status": "cancelled", "progress": job.progress})
        #       return {"status": "cancelled"}
        #
        # 3. Transition status to `JobStatus.PROCESSING.value` (progress=0.0) & publish progress event.
        # 4. Inside `try:`:
        #    a) Inspect video width, height, and total frame count via cv2.VideoCapture(job.input_path).
        #       (Raise FileNotFoundError/ValueError if cap cannot open.)
        #       Compute `effective_frames = min(job.max_frames, total_frames)` if `job.max_frames` else `total_frames`.
        #    b) Get `active_detector = detector or get_worker_detector()`.
        #       Build `class_names = getattr(active_detector, "class_names", None)`,
        #       `tracker = ByteTrackTracker(high_conf_thresh=job.conf_threshold)`,
        #       `trip_y = float(h * job.tripwire_ratio)`,
        #       `counter = VehicleCounter((0.0, trip_y), (float(w), trip_y), class_names=class_names)`,
        #       `pipeline = VideoPipeline(active_detector, tracker, counter, class_names=class_names)`.
        #    c) Define `output_file = Path("outputs/jobs/results") / f"{job_id}_annotated.mp4"`.
        #    d) Define `on_frame(annotated_bgr, info)`:
        #         - Check `if is_job_cancelled(r_conn, job_id): raise JobCancelledError("Cancelled by user")`
        #         - Compute `pct = min(0.99, info["frame_idx"] / max(effective_frames, 1))`
        #         - Call `publish_job_progress(r_conn, job_id, {"status": "processing", "progress": round(pct, 3), "frame_idx": info["frame_idx"], "fps": round(info["fps"], 2), "counts": info["counts"]})`
        #         - Periodically (e.g. every 5 frames or frame 1), call `repo.update_status(job_id, JobStatus.PROCESSING.value, progress=pct)`.
        #    e) Run `metrics = pipeline.process_video(job.input_path, output_path=str(output_file), max_frames=job.max_frames, frame_callback=on_frame, conf_threshold=job.conf_threshold)`.
        #    f) Persist results via `repo.save_results(...)` (passing incoming, outgoing, total, details/class_counts, output_path=str(output_file)) and publish `"completed"` progress=1.0!
        #    g) Return `metrics`.
        #
        # 5. `except JobCancelledError:`
        #       repo.update_status(job_id, JobStatus.CANCELLED.value)
        #       publish_job_progress(r_conn, job_id, {"status": "cancelled"})
        #       return {"status": "cancelled"}
        # 6. `except Exception as exc:`
        #       repo.update_status(job_id, JobStatus.FAILED.value, error_message=str(exc))
        #       publish_job_progress(r_conn, job_id, {"status": "failed", "error": str(exc)})
        #       raise
        job = repo.get_job(job_id)
        if job is None:
            raise ValueError(f"Job not found: {job_id}")

        if job.status == JobStatus.CANCELLED.value or is_job_cancelled(r_conn, job_id):
            repo.update_status(job_id, JobStatus.CANCELLED.value)
            publish_job_progress(r_conn, job_id, {"status": "cancelled", "progress": job.progress})
            return {"status": "cancelled"}

        repo.update_status(job_id, JobStatus.PROCESSING.value, progress=0.0)
        publish_job_progress(r_conn, job_id, {"status": "processing", "progress": 0.0})

        try:
            cap = cv2.VideoCapture(job.input_path)
            if not cap.isOpened():
                raise FileNotFoundError(f"Could not open video file at: {job.input_path}")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            cap.release()

            analytics_cfg: dict[str, Any] = {}
            cfg_path = Path("configs/counting_config.yaml")
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as cf:
                    analytics_cfg = (yaml.safe_load(cf) or {}).get("analytics", {})

            effective_frames = min(job.max_frames, total_frames) if job.max_frames else total_frames
            active_detector = detector or get_worker_detector()
            class_names = getattr(active_detector, "class_names", None)
            tracker = ByteTrackTracker(high_conf_thresh=job.conf_threshold)
            trip_y = float(h * job.tripwire_ratio)
            counter = MultiLineCounter(
                lines=[
                    CountingLine(
                        name="tripwire",
                        line_start=(0.0, trip_y),
                        line_end=(float(w), trip_y),
                    )
                ],
                class_names=class_names,
            )
            density_heatmap = DensityHeatmap(
                frame_width=w,
                frame_height=h,
                grid_rows=int(analytics_cfg.get("heatmap_grid_rows", 12)),
                grid_cols=int(analytics_cfg.get("heatmap_grid_cols", 16)),
                decay=float(analytics_cfg.get("heatmap_decay", 0.98)),
                congestion_track_threshold=int(analytics_cfg.get("congestion_track_threshold", 12)),
            )
            stats_aggregator = TrafficStatsAggregator(
                fps=fps,
                window_seconds=float(analytics_cfg.get("time_window_seconds", 10.0)),
            )
            event_processor = EventProcessor(
                fps=fps,
                congestion_track_threshold=int(analytics_cfg.get("congestion_track_threshold", 12)),
            )
            pipeline = VideoPipeline(
                active_detector,
                tracker,
                counter,
                class_names=class_names,
                density_heatmap=density_heatmap,
                stats_aggregator=stats_aggregator,
                event_processor=event_processor,
            )
            output_file = Path("outputs/jobs/results") / f"{job_id}_annotated.mp4"
            heatmap_file = Path("outputs/jobs/results") / f"{job_id}_heatmap.png"

            def on_frame(_annotated_bgr, info: dict[str, Any]) -> None:
                if is_job_cancelled(r_conn, job_id):
                    raise JobCancelledError("Cancelled by user")
                pct = min(0.99, info["frame_idx"] / max(effective_frames, 1))
                publish_job_progress(
                    r_conn,
                    job_id,
                    {
                        "status": "processing",
                        "progress": round(pct, 3),
                        "frame_idx": info["frame_idx"],
                        "total_frames": effective_frames,
                        "fps": round(info["fps"], 2),
                        "counts": info["counts"],
                    },
                )
                if info["frame_idx"] == 1 or info["frame_idx"] % 5 == 0:
                    repo.update_status(job_id, JobStatus.PROCESSING.value, progress=pct)

            metrics = pipeline.process_video(
                job.input_path,
                output_path=str(output_file),
                max_frames=job.max_frames,
                frame_callback=on_frame,
                conf_threshold=job.conf_threshold,
            )

            counts = metrics["counts"]
            density_heatmap.save_overlay(heatmap_file)
            analytics_summary = metrics.get("analytics", {})
            analytics_summary["heatmap_path"] = str(heatmap_file)

            repo.save_results(
                job_id=job_id,
                frames_processed=metrics["frames_processed"],
                avg_fps=metrics["avg_fps"],
                incoming_count=counts["incoming"],
                outgoing_count=counts["outgoing"],
                total_count=counts["total"],
                class_counts=counts.get("details", {}),
                output_path=str(output_file),
                analytics_summary=analytics_summary,
            )
            publish_job_progress(
                r_conn,
                job_id,
                {"status": "completed", "progress": 1.0, "counts": counts},
            )
            return metrics

        except JobCancelledError:
            repo.update_status(job_id, JobStatus.CANCELLED.value)
            publish_job_progress(r_conn, job_id, {"status": "cancelled"})
            return {"status": "cancelled"}
        except Exception as exc:
            repo.update_status(job_id, JobStatus.FAILED.value, error_message=str(exc))
            publish_job_progress(r_conn, job_id, {"status": "failed", "error": str(exc)})
            raise