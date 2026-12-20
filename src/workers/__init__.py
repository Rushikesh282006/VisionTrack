"""
VisionTrack Workers Package (Phase 4)
=====================================
Redis/RQ job coordination, job lifecycle management, and video worker.
"""

from src.workers.job_manager import JobManager, save_uploaded_video_bytes
from src.workers.queue import (
    get_redis_connection,
    get_redis_url,
    get_video_queue,
    progress_channel,
    publish_job_progress,
)
from src.workers.video_worker import get_worker_detector, process_video_job

__all__ = [
    "JobManager",
    "save_uploaded_video_bytes",
    "get_redis_connection",
    "get_redis_url",
    "get_video_queue",
    "progress_channel",
    "publish_job_progress",
    "get_worker_detector",
    "process_video_job",
]
