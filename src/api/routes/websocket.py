"""
VisionTrack - WebSocket Job Progress Streaming (Phase 4)
========================================================
Streams real-time job progress JSON events from Redis Pub/Sub (with DB fallback)
to connected clients without polling HTTP endpoints.
"""

import asyncio
import json

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
import redis.asyncio as aioredis
from sqlalchemy.orm import Session

from src.api.security import verify_websocket_api_key
from src.database.connection import get_db
from src.database.models import JobStatus
from src.database.repositories import JobRepository
from src.utils import setup_logger
from src.workers.queue import get_redis_url, progress_channel

logger = setup_logger("WebSocketAPI")
router = APIRouter(tags=["WebSockets"])
TERMINAL_STATUSES = {
    JobStatus.COMPLETED.value,
    JobStatus.FAILED.value,
    JobStatus.CANCELLED.value,
}


@router.websocket("/ws/jobs/{job_id}")
async def job_progress_websocket(
    websocket: WebSocket,
    job_id: str,
    db: Session = Depends(get_db),
):
    """Streams live JSON progress events for `job_id` until terminal state."""
    await websocket.accept()
    if not verify_websocket_api_key(websocket):
        await websocket.send_json({"error": "Invalid or missing API key."})
        await websocket.close(code=4401)
        return

    repo = JobRepository(db)
    job = repo.get_job(job_id)

    if job is None:
        await websocket.send_json({"error": f"Job not found: {job_id}"})
        await websocket.close(code=4404)
        return

    await websocket.send_json({
        "job_id": job.id,
        "status": job.status,
        "progress": job.progress,
        "frames_processed": job.frames_processed,
        "total_count": job.total_count,
    })

    if job.status in TERMINAL_STATUSES:
        await websocket.close()
        return

    redis_client = None
    pubsub = None
    try:
        redis_client = aioredis.from_url(get_redis_url(), decode_responses=True)
        pubsub = redis_client.pubsub()
        await pubsub.subscribe(progress_channel(job_id))

        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
            if msg and msg.get("data"):
                payload = json.loads(msg["data"])
                await websocket.send_json(payload)
                if payload.get("status") in TERMINAL_STATUSES:
                    break
            else:
                # Fallback DB check in case a terminal event was missed before subscribe
                db.expire_all()
                latest = repo.get_job(job_id)
                if latest and latest.status in TERMINAL_STATUSES:
                    await websocket.send_json({
                        "job_id": latest.id,
                        "status": latest.status,
                        "progress": latest.progress,
                        "frames_processed": latest.frames_processed,
                        "total_count": latest.total_count,
                    })
                    break
                await asyncio.sleep(0.1)

        await websocket.close()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning(f"WebSocket error for job {job_id}: {exc}")
        try:
            await websocket.send_json({"job_id": job_id, "status": "error", "detail": str(exc)})
            await websocket.close()
        except Exception as close_exc:
            logger.debug(f"WebSocket close after error failed for job {job_id}: {close_exc}")
    finally:
        if pubsub is not None:
            try:
                await pubsub.unsubscribe(progress_channel(job_id))
                await pubsub.close()
            except Exception as cleanup_exc:
                logger.warning(f"Pub/Sub cleanup failed for job {job_id}: {cleanup_exc}")
        if redis_client is not None:
            try:
                await redis_client.close()
            except Exception as cleanup_exc:
                logger.warning(f"Redis client cleanup failed for job {job_id}: {cleanup_exc}")
