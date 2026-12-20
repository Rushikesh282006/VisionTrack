"""
VisionTrack - Database Repository Layer (Phase 4)
=================================================
Encapsulates SQLAlchemy persistence and analytics queries so FastAPI route
handlers and background workers stay decoupled from raw SQL/ORM mechanics.
"""

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.database.models import JobAnalyticsEvent, JobStatus, VideoJob


class JobRepository:
    """Data-access repository for `VideoJob` and `JobAnalyticsEvent` records."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create_job(
        self,
        filename: str,
        input_path: str,
        tripwire_ratio: float = 0.55,
        conf_threshold: float = 0.25,
        max_frames: Optional[int] = None,
        job_id: Optional[str] = None,
    ) -> VideoJob:
        """Creates and persists a new queued `VideoJob` row."""
        # TODO (Task 7A):
        # 1. Build a VideoJob(...) instance (only pass `id=job_id` if job_id is not None).
        # 2. self.db.add(job)
        # 3. self.db.commit()
        # 4. self.db.refresh(job)
        # 5. Return job
        kwargs = {
            "filename": filename,
            "input_path": input_path,
            "tripwire_ratio": tripwire_ratio,
            "conf_threshold": conf_threshold,
            "max_frames": max_frames,
        }

        if job_id is not None:
            kwargs["id"] = job_id
        job = VideoJob(**kwargs)
        self.db.add(job)
        self.db.commit()
        self.db.refresh(job)

        return job


    def get_job(self, job_id: str) -> Optional[VideoJob]:
        """Fetches a `VideoJob` by primary key UUID, or returns None if not found."""
        # TODO (Task 7B):
        # Use SQLAlchemy 2.0 style:
        #   stmt = select(VideoJob).where(VideoJob.id == job_id)
        #   return self.db.scalar(stmt)
        stmt = select(VideoJob).where(VideoJob.id == job_id)
        return self.db.scalar(stmt)

    def update_status(
        self,
        job_id: str,
        status: str,
        progress: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> Optional[VideoJob]:
        """
        Transitions job status (and sets started_at / completed_at timestamps).
        Returns None if `job_id` does not exist.
        """
        # TODO (Task 7C):
        # 1. job = self.get_job(job_id); if job is None: return None
        # 2. job.status = status
        # 3. If progress is not None: job.progress = float(progress)
        # 4. If error_message is not None: job.error_message = error_message
        # 5. now = datetime.now(timezone.utc)
        #    - If status == JobStatus.PROCESSING.value and job.started_at is None: job.started_at = now
        #    - If status in {JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
        #          job.completed_at = now
        # 6. self.db.commit(); self.db.refresh(job); return job
        job = self.get_job(job_id)
        if job is None:
            return None

        job.status = status
        if progress is not None:
            job.progress = float(progress)
        if error_message is not None:
            job.error_message = error_message
        now = datetime.now(timezone.utc)
        if status == JobStatus.PROCESSING.value and job.started_at is None:
            job.started_at = now
        if status in {JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
            job.completed_at = now
        self.db.commit()
        self.db.refresh(job)
        return job



    def save_results(
        self,
        job_id: str,
        frames_processed: int,
        avg_fps: float,
        incoming_count: int,
        outgoing_count: int,
        total_count: int,
        class_counts: dict[str, Any],
        output_path: Optional[str] = None,
        analytics_summary: Optional[dict[str, Any]] = None,
    ) -> Optional[VideoJob]:
        """Saves completed pipeline telemetry and marks job as COMPLETED."""
        # TODO (Task 7D):
        # 1. job = self.get_job(job_id); if job is None: return None
        # 2. Populate frames_processed, avg_fps, incoming_count, outgoing_count,
        #    total_count, class_counts, output_path, analytics_summary.
        # 3. Set job.status = JobStatus.COMPLETED.value, job.progress = 1.0,
        #    and job.completed_at = datetime.now(timezone.utc).
        # 4. Optionally create a JobAnalyticsEvent summary row if total_count >= 0.
        # 5. self.db.commit(); self.db.refresh(job); return job
        job = self.get_job(job_id)
        if job is None:
            return None
        job.frames_processed = frames_processed
        job.avg_fps = avg_fps
        job.incoming_count = incoming_count
        job.outgoing_count = outgoing_count
        job.total_count = total_count
        job.class_counts = class_counts
        job.output_path = output_path
        job.analytics_summary = analytics_summary
        job.status = JobStatus.COMPLETED.value
        job.progress = 1.0
        job.completed_at = datetime.now(timezone.utc)
        if total_count >= 0:
            event = JobAnalyticsEvent(
            job_id=job_id,
            event_type="summary",
            count=total_count,
            payload={
                "incoming": incoming_count,
                "outgoing": outgoing_count,
                "avg_fps": avg_fps,
                "class_counts": class_counts,
            },
        )
            self.db.add(event)
        self.db.commit()
        self.db.refresh(job)
        return job

    def get_analytics_summary(self) -> dict[str, Any]:
        """Aggregates global job counts and vehicle counts across completed jobs."""
        # TODO (Task 7E - Part 1):
        # Query total_jobs, completed_jobs, failed_jobs, and sums of
        # incoming_count, outgoing_count, total_count, plus average avg_fps across COMPLETED jobs.
        # Return dict: {
        #   "total_jobs": int,
        #   "completed_jobs": int,
        #   "failed_jobs": int,
        #   "total_vehicles": int,
        #   "incoming_vehicles": int,
        #   "outgoing_vehicles": int,
        #   "avg_fps": float,
        # }

        total_jobs = int(self.db.scalar(select(func.count(VideoJob.id))) or 0)
        completed_jobs = int(
            self.db.scalar(select(func.count(VideoJob.id)).where(VideoJob.status == JobStatus.COMPLETED.value)) or 0
        )
        failed_jobs = int(
            self.db.scalar(select(func.count(VideoJob.id)).where(VideoJob.status == JobStatus.FAILED.value)) or 0
        )
        agg = self.db.execute(
            select(
                func.coalesce(func.sum(VideoJob.total_count), 0),
                func.coalesce(func.sum(VideoJob.incoming_count), 0),
                func.coalesce(func.sum(VideoJob.outgoing_count), 0),
                func.coalesce(func.avg(VideoJob.avg_fps), 0.0),
            ).where(VideoJob.status == JobStatus.COMPLETED.value)
        ).one()
        total_vehicles, incoming_vehicles, outgoing_vehicles, avg_fps = agg
        return {
            "total_jobs": total_jobs,
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
            "total_vehicles": total_vehicles,
            "incoming_vehicles": incoming_vehicles,
            "outgoing_vehicles": outgoing_vehicles,
            "avg_fps": avg_fps,
        }


    def get_analytics_trends(self, limit: int = 20) -> list[dict[str, Any]]:
        """Returns recent completed jobs ordered newest-first for historical trend charts."""
        # TODO (Task 7E - Part 2):
        # Query the most recent `limit` COMPLETED VideoJob rows ordered by completed_at desc / created_at desc.
        # Return a list of dicts with job_id, filename, completed_at (ISO str), total_count,
        # incoming_count, outgoing_count, avg_fps, and class_counts.
        stmt = select(VideoJob).where(VideoJob.status == JobStatus.COMPLETED.value).order_by(VideoJob.completed_at.desc()).limit(limit)
        result = self.db.scalars(stmt).all()
        return [
            {
                "job_id": job.id,
                "filename": job.filename,
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "total_count": job.total_count,
                "incoming_count": job.incoming_count,
                "outgoing_count": job.outgoing_count,
                "avg_fps": job.avg_fps,
                "class_counts": job.class_counts,
            }
            for job in result
        ]