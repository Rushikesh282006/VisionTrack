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
from src.workers.queue import request_job_cancellation_flag
from src.workers.video_worker import process_video_job

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
UPLOAD_ROOT = Path("outputs/jobs/inputs")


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
        # TODO (Task 8B - Part 1):
        # 1. Generate `job_id = str(uuid.uuid4())`.
        # 2. Validate & save file: `saved_path = save_uploaded_video_bytes(filename, content, job_id)`.
        # 3. Create DB record via `self.repo.create_job(filename=Path(filename).name, input_path=str(saved_path), tripwire_ratio=tripwire_ratio, conf_threshold=conf_threshold, max_frames=max_frames, job_id=job_id)`.
        # 4. If `self.queue is not None`:
        #       self.queue.enqueue(process_video_job, job.id, job_id=job.id)
        # 5. Return `job`.
        raise NotImplementedError("Task 8B Part 1: Implement JobManager.submit_video_job")

    def get_job(self, job_id: str) -> Optional[VideoJob]:
        return self.repo.get_job(job_id)

    def cancel_job(self, job_id: str) -> Optional[VideoJob]:
        """Cancels a queued or running video job and updates DB + Redis state."""
        # TODO (Task 8B - Part 2):
        # 1. Fetch `job = self.repo.get_job(job_id)`. If None: return None.
        # 2. Set Redis cancellation flag via `request_job_cancellation_flag(self.redis_conn, job_id)`.
        # 3. If `self.queue is not None`: attempt to fetch RQ job `rq_job = self.queue.fetch_job(job_id)` and if found call `rq_job.cancel()` (ignore if already started/missing).
        # 4. If `job.status in {JobStatus.QUEUED.value, JobStatus.PROCESSING.value}`:
        #       return `self.repo.update_status(job_id, JobStatus.CANCELLED.value)`
        # 5. Return `job`.
        raise NotImplementedError("Task 8B Part 2: Implement JobManager.cancel_job")

    def get_analytics_summary(self) -> dict[str, Any]:
        return self.repo.get_analytics_summary()

    def get_analytics_trends(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.repo.get_analytics_trends(limit=limit)
