"""
VisionTrack - Asynchronous Video Job Routes (Phase 4)
===================================================
Thin HTTP controller layer delegating persistence and RQ scheduling to `JobManager`.
"""

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from src.api.schemas import JobResultResponse, JobStatusResponse
from src.database.connection import get_db
from src.database.models import JobStatus, VideoJob
from src.workers.job_manager import JobManager
from src.workers.queue import get_redis_connection, get_video_queue

router = APIRouter(prefix="/jobs", tags=["Async Video Jobs"])


def get_job_manager(db: Session = Depends(get_db)) -> JobManager:
    """FastAPI dependency constructing `JobManager` with DB session & Redis/RQ handles."""
    try:
        redis_conn = get_redis_connection()
        queue = get_video_queue(connection=redis_conn)
    except Exception:
        redis_conn = None
        queue = None
    return JobManager(db=db, queue=queue, redis_conn=redis_conn)


def _to_status_response(job: VideoJob) -> JobStatusResponse:
    return JobStatusResponse(
        job_id=job.id,
        filename=job.filename,
        status=job.status,
        progress=job.progress,
        tripwire_ratio=job.tripwire_ratio,
        conf_threshold=job.conf_threshold,
        max_frames=job.max_frames,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.post(
    "/video",
    response_model=JobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_video_job(
    file: UploadFile = File(..., description="MP4, AVI, MOV, or MKV video file"),
    tripwire_ratio: float = Form(0.55, gt=0.0, lt=1.0),
    conf_threshold: float = Form(0.25, gt=0.0, lt=1.0),
    max_frames: Optional[int] = Form(None, ge=1),
    manager: JobManager = Depends(get_job_manager),
):
    """Submits a video for asynchronous background processing via Redis/RQ."""
    # TODO (Task 9A):
    # 1. Read `content = await file.read()`. If empty (`not content`): raise HTTPException(400, "Uploaded file is empty.").
    # 2. Call `manager.submit_video_job(...)` inside `try ... except ValueError as exc:` -> raise HTTPException(400, str(exc)).
    # 3. Return `_to_status_response(job)`.
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    
    try:
        job = manager.submit_video_job(
            content=content,
            filename=file.filename or "video.mp4",
            tripwire_ratio=tripwire_ratio,
            conf_threshold=conf_threshold,
            max_frames=max_frames,
        )
        return _to_status_response(job)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Retrieves current status and progress for a video job."""
    # TODO (Task 9B - Part 1):
    # Fetch `job = manager.get_job(job_id)`. If None -> raise HTTPException(404, detail=...).
    # Return `_to_status_response(job)`.
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail="Job not found")
    return _to_status_response(job)


@router.get("/{job_id}/results", response_model=JobResultResponse)
def get_job_results(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Returns final tracking and directional counting analytics for a completed job."""
    # TODO (Task 9B - Part 2):
    # 1. Fetch `job = manager.get_job(job_id)`. If None -> raise HTTPException(404, detail=...).
    # 2. If `job.status != JobStatus.COMPLETED.value`:
    #       raise HTTPException(status_code=409, detail=f"Job is not completed (current status: {job.status})")
    # 3. Return `JobResultResponse(...)` populated from `job`.
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail="Job not found")
    if job.status != JobStatus.COMPLETED.value:
        raise HTTPException(409, detail=f"Job is not completed (current status: {job.status})")
    return JobResultResponse(
        job_id=job.id,
        filename=job.filename,
        status=job.status,
        frames_processed=job.frames_processed,
        avg_fps=job.avg_fps,
        incoming_count=job.incoming_count,
        outgoing_count=job.outgoing_count,
        total_count=job.total_count,
        class_counts=job.class_counts or {},
        output_path=job.output_path,
        analytics_summary=job.analytics_summary,
        completed_at=job.completed_at,
)

@router.delete("/{job_id}", response_model=JobStatusResponse)
def cancel_video_job(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Cancels a queued or currently running video processing job."""
    # TODO (Task 9B - Part 3):
    # Call `job = manager.cancel_job(job_id)`. If None -> raise HTTPException(404, detail=...).
    # Return `_to_status_response(job)`.
    job = manager.cancel_job(job_id)
    if job is None:
        raise HTTPException(404, detail="Job not found")
    return _to_status_response(job)
    