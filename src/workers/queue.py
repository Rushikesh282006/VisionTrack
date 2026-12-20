"""
VisionTrack - Redis Queue & Pub/Sub Coordination (Phase 4)
==========================================================
Manages Redis connections, RQ job queues, cancellation flags, and lightweight
JSON progress events for WebSocket streaming (never passing raw video frames).
"""

import json
import os
from typing import Any, Optional

import redis
from rq import Queue


def get_redis_url() -> str:
    """Returns configured Redis connection URL from environment variables."""
    return os.getenv("REDIS_URL", "redis://localhost:6379/0")


def get_redis_connection(redis_url: Optional[str] = None, decode_responses: bool = False) -> redis.Redis:
    """Creates a Redis client connected to `REDIS_URL`."""
    return redis.Redis.from_url(redis_url or get_redis_url(), decode_responses=decode_responses)


def get_video_queue(
    connection: Optional[redis.Redis] = None,
    queue_name: str = "visiontrack_video",
) -> Queue:
    """Returns the RQ Queue used for asynchronous video processing jobs."""
    conn = connection or get_redis_connection()
    return Queue(name=queue_name, connection=conn)


def progress_channel(job_id: str) -> str:
    """Redis Pub/Sub channel name for live job progress events."""
    return f"visiontrack:jobs:{job_id}:progress"


def cancel_flag_key(job_id: str) -> str:
    """Redis key indicating cancellation was requested for an active job."""
    return f"visiontrack:jobs:{job_id}:cancelled"


def publish_job_progress(
    redis_conn: Optional[redis.Redis],
    job_id: str,
    event: dict[str, Any],
) -> None:
    """
    Publishes a compact JSON progress payload to Redis Pub/Sub and stores the
    latest event with a 1-hour TTL so late-joining WebSockets get instant state.
    """
    if redis_conn is None:
        return
    payload = json.dumps({"job_id": job_id, **event})
    try:
        redis_conn.publish(progress_channel(job_id), payload)
        redis_conn.setex(f"visiontrack:jobs:{job_id}:latest", 3600, payload)
    except Exception:
        pass


def request_job_cancellation_flag(redis_conn: Optional[redis.Redis], job_id: str) -> None:
    """Sets a short-lived Redis cancellation flag checked by running workers."""
    if redis_conn is None:
        return
    try:
        redis_conn.setex(cancel_flag_key(job_id), 3600, "1")
    except Exception:
        pass


def is_job_cancelled(redis_conn: Optional[redis.Redis], job_id: str) -> bool:
    """Checks whether cancellation has been flagged in Redis."""
    if redis_conn is None:
        return False
    try:
        return bool(redis_conn.exists(cancel_flag_key(job_id)))
    except Exception:
        return False
