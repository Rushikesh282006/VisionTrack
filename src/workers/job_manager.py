"""
VisionTrack - Background Job Manager (Phase 4)
==============================================
Coordinates safe video upload storage, DB job creation, RQ enqueuing, status
queries, and cancellation so FastAPI route handlers remain thin.
"""

from pathlib import Path
from typing import Any, Optional
import uuid

import redis
from rq import Queue
from sqlalchemy.orm import Session

from src.database.models import JobStatus, VideoJob
from src.database.repositories import JobRepository
from src.utils import setup_logger
from src.workers.queue import request_job_cancellation_flag
from src.workers.video_worker import process_video_job

logger = setup_logger("JobManager")

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
UPLOAD_ROOT = Path("outputs/jobs/inputs")


class QueueUnavailableError(RuntimeError):
    """Raised when the background RQ/Redis queue cannot accept a video job."""


def save_uploaded_video_bytes(filename: str, content: bytes, job_id: str) -> Path:
    """Validates file extension and writes uploaded video bytes to a safe UUID path."""
    suffix = Path(filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video extension '{suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    # Never trust raw client filename in filesystem path — use generated job_id
    dest = (UPLOAD_ROOT / f"{job_id}{suffix}").resolve()
    dest.write_bytes(content)
    return dest


class JobManager:
    """Application service orchestrating DB records and Redis/RQ job queue."""

    def __init__(
        self,
        db: Session,
        queue: Optional[Queue] = None,
        redis_conn: Optional[redis.Redis] = None,
    ) -> None:
        self.repo = JobRepository(db)
        self.queue = queue
        self.redis_conn = redis_conn

    def submit_video_job(
        self,
        filename: str,
        content: bytes,
        tripwire_ratio: float = 0.55,
        conf_threshold: float = 0.25,
        max_frames: Optional[int] = None,
    ) -> VideoJob:
        """Saves video bytes safely, creates DB record, and enqueues RQ worker job."""
        if self.queue is None:
            raise QueueUnavailableError(
                "Background job queue (Redis/RQ) is unavailable. Video job was not accepted."
            )

        job_id = str(uuid.uuid4())
        saved_path = save_uploaded_video_bytes(filename, content, job_id)
        job: Optional[VideoJob] = None
        try:
            job = self.repo.create_job(
                filename=Path(filename).name,
                input_path=str(saved_path),
                tripwire_ratio=tripwire_ratio,
                conf_threshold=conf_threshold,
                max_frames=max_frames,
                job_id=job_id,
            )
            self.queue.enqueue(process_video_job, job.id, job_id=job.id)
            return job
        except Exception as exc:
            logger.warning(f"Failed to enqueue job {job_id}: {exc}")
            # Clean up orphan uploaded file and DB row so no job is left stuck as queued
            saved_path.unlink(missing_ok=True)
            if job is not None:
                try:
                    self.repo.db.delete(job)
                    self.repo.db.commit()
                except Exception as cleanup_exc:
                    self.repo.db.rollback()
                    logger.warning(f"Failed to roll back job record {job_id}: {cleanup_exc}")
            raise QueueUnavailableError(
                "Failed to enqueue video processing job in Redis/RQ."
            ) from exc

    def get_job(self, job_id: str) -> Optional[VideoJob]:
        return self.repo.get_job(job_id)

    def cancel_job(self, job_id: str) -> Optional[VideoJob]:
        """Cancels a queued or running video job and updates DB + Redis state."""
        job = self.repo.get_job(job_id)
        if job is None:
            return None

        request_job_cancellation_flag(self.redis_conn, job_id)
        if self.queue is not None:
            try:
                rq_job = self.queue.fetch_job(job_id)
                if rq_job is not None:
                    rq_job.cancel()
            except Exception as exc:
                logger.warning(f"Could not cancel RQ job {job_id}: {exc}")

        if job.status in {JobStatus.QUEUED.value, JobStatus.PROCESSING.value}:
            return self.repo.update_status(job_id, JobStatus.CANCELLED.value)
        return job

    def get_analytics_summary(self) -> dict[str, Any]:
        return self.repo.get_analytics_summary()

    def get_analytics_trends(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.repo.get_analytics_trends(limit=limit)
