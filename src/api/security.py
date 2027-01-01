"""
VisionTrack - API Security & Request Guard Helpers
==================================================
Provides bounded chunked upload reads, environment-driven CORS configuration,
and optional constant-time API key authentication for REST and WebSocket routes.
"""

from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, UploadFile, WebSocket, status

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
DEFAULT_MAX_IMAGE_UPLOAD_MB = 10
DEFAULT_MAX_VIDEO_UPLOAD_MB = 200
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://localhost:3000")


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def get_max_image_upload_bytes() -> int:
    return _parse_positive_int_env("MAX_IMAGE_UPLOAD_MB", DEFAULT_MAX_IMAGE_UPLOAD_MB) * 1024 * 1024


def get_max_video_upload_bytes() -> int:
    return _parse_positive_int_env("MAX_VIDEO_UPLOAD_MB", DEFAULT_MAX_VIDEO_UPLOAD_MB) * 1024 * 1024


def get_cors_allowed_origins() -> list[str]:
    """Returns explicit CORS origins from `CORS_ALLOWED_ORIGINS` (comma-separated)."""
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "")
    if not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def get_configured_api_key() -> Optional[str]:
    key = os.getenv("VISIONTRACK_API_KEY", "").strip()
    return key or None


async def read_upload_bytes_limited(
    file: UploadFile,
    max_bytes: int,
    label: str = "file",
) -> bytes:
    """
    Reads an uploaded file in bounded chunks to prevent unbounded RAM buffering.
    Raises HTTP 413 as soon as the configured limit is exceeded.
    """
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded {label} exceeds maximum allowed size of {limit_mb:.1f} MB.",
            )
        chunks.append(chunk)

    return b"".join(chunks)


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """
    Enforces `X-API-Key` header authentication when `VISIONTRACK_API_KEY` is configured.
    When unset, endpoints remain accessible for streamlined local development.
    """
    expected = get_configured_api_key()
    if expected is None:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def verify_websocket_api_key(websocket: WebSocket) -> bool:
    """Validates API key for WebSocket handshakes when `VISIONTRACK_API_KEY` is configured."""
    expected = get_configured_api_key()
    if expected is None:
        return True
    provided = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)
