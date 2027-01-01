"""
VisionTrack - Asynchronous Video Job Routes (Phase 4)
===================================================
Thin HTTP controller layer delegating persistence and RQ scheduling to `JobManager`.
"""

from pathlib import Path
import time
from typing import Iterator, Optional

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from src.api.schemas import JobResultResponse, JobStatusResponse
from src.api.security import (
    get_max_video_upload_bytes,
    read_upload_bytes_limited,
    require_api_key,
)
from src.database.connection import get_db
from src.database.models import JobStatus, VideoJob
from src.utils import setup_logger
from src.workers.job_manager import JobManager, QueueUnavailableError
from src.workers.queue import get_redis_connection, get_video_queue

logger = setup_logger("JobsAPI")
router = APIRouter(
    prefix="/jobs",
    tags=["Async Video Jobs"],
    dependencies=[Depends(require_api_key)],
)


def get_job_manager(db: Session = Depends(get_db)) -> JobManager:
    """FastAPI dependency constructing `JobManager` with DB session & Redis/RQ handles."""
    try:
        redis_conn = get_redis_connection()
        redis_conn.ping()
        queue = get_video_queue(connection=redis_conn)
    except Exception as exc:
        logger.warning(f"Redis/RQ unavailable: {exc}")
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
    content = await read_upload_bytes_limited(
        file, max_bytes=get_max_video_upload_bytes(), label="video"
    )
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
    except QueueUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Retrieves current status and progress for a video job."""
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
    job = manager.cancel_job(job_id)
    if job is None:
        raise HTTPException(404, detail="Job not found")
    return _to_status_response(job)


def _resolve_completed_media_path(
    job: Optional[VideoJob], raw_path: Optional[str], label: str
) -> Path:
    """Validates job completion and enforces output files stay inside `outputs/jobs`."""
    if job is None:
        raise HTTPException(404, detail="Job not found")
    if job.status != JobStatus.COMPLETED.value:
        raise HTTPException(409, detail=f"Job is not completed (current status: {job.status})")
    if not raw_path:
        raise HTTPException(404, detail=f"{label} artifact not recorded for this job.")

    resolved = Path(raw_path).resolve()
    allowed_root = Path("outputs/jobs").resolve()
    if not resolved.is_relative_to(allowed_root) or not resolved.exists():
        raise HTTPException(404, detail=f"{label} file not found.")
    return resolved


@router.get("/{job_id}/media/video")
def download_job_video(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Serves the completed annotated MP4 video over HTTP."""
    job = manager.get_job(job_id)
    video_path = _resolve_completed_media_path(job, job.output_path if job else None, "Annotated video")
    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"{Path(job.filename).stem}_annotated.mp4",
    )


@router.get("/{job_id}/media/heatmap")
def get_job_heatmap(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Serves the generated spatial traffic density heatmap PNG over HTTP."""
    job = manager.get_job(job_id)
    heatmap_raw = (job.analytics_summary or {}).get("heatmap_path") if job else None
    heatmap_path = _resolve_completed_media_path(job, heatmap_raw, "Density heatmap")
    return FileResponse(path=str(heatmap_path), media_type="image/png")


def _iter_mjpeg_frames(video_path: Path) -> Iterator[bytes]:
    """Yields multipart JPEG frames so any browser plays `mp4v` outputs natively."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    frame_delay = min(0.1, 1.0 / max(fps, 1.0))
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            encoded_ok, buf = cv2.imencode(".jpg", frame)
            if not encoded_ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            time.sleep(frame_delay)
    finally:
        cap.release()


@router.get("/{job_id}/media/stream")
def stream_job_video(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
):
    """Streams the annotated MP4 video as browser-compatible MJPEG frames."""
    job = manager.get_job(job_id)
    video_path = _resolve_completed_media_path(job, job.output_path if job else None, "Annotated video")
    return StreamingResponse(
        _iter_mjpeg_frames(video_path),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )