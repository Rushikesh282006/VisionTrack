"""
VisionTrack - Dashboard API Client & Analytics Export Helpers (Phase 6)
=======================================================================
Keeps HTTP client logic, CSV serialization, and benchmark artifact loading
separate from Streamlit UI rendering so they can be cleanly unit-tested.
"""

import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import httpx


def get_api_base_url() -> str:
    """Returns configured FastAPI backend URL (overridable via `VISIONTRACK_API_URL`)."""
    return os.getenv("VISIONTRACK_API_URL", "http://localhost:8000").rstrip("/")


class VisionTrackAPIClient:
    """Lightweight REST client communicating with the VisionTrack FastAPI service."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 10.0) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        try:
            resp = httpx.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            return None
        return None

    def get_health(self) -> Optional[dict[str, Any]]:
        return self._get("/health")

    def get_analytics_summary(self) -> Optional[dict[str, Any]]:
        return self._get("/analytics/summary")

    def get_analytics_trends(self, limit: int = 20) -> list[dict[str, Any]]:
        data = self._get("/analytics/trends", params={"limit": limit})
        return list(data.get("items", [])) if data else []

    def submit_video_job(
        self,
        file_bytes: bytes,
        filename: str,
        tripwire_ratio: float = 0.55,
        conf_threshold: float = 0.25,
        max_frames: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Submits a video upload to `POST /jobs/video` and returns the queued job JSON.
        Raises RuntimeError on non-202 responses or connection errors.
        """
        files = {"file": (filename or "video.mp4", file_bytes, "video/mp4")}
        data = {"tripwire_ratio": str(tripwire_ratio), "conf_threshold": str(conf_threshold)}
        if max_frames is not None:
            data["max_frames"] = str(max_frames)
        resp = httpx.post(
            f"{self.base_url}/jobs/video",
            files=files,
            data=data,
            timeout=max(self.timeout, 30.0)
        )
        if resp.status_code not in (200, 202):
            raise RuntimeError(f"Job submission failed ({resp.status_code}): {resp.text}")
        return resp.json()


    def get_job_status(self, job_id: str) -> Optional[dict[str, Any]]:
        return self._get(f"/jobs/{job_id}")

    def get_job_results(self, job_id: str) -> Optional[dict[str, Any]]:
        return self._get(f"/jobs/{job_id}/results")

    def cancel_job(self, job_id: str) -> Optional[dict[str, Any]]:
        try:
            resp = httpx.delete(f"{self.base_url}/jobs/{job_id}", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            return None
        return None


def trends_to_csv_bytes(items: list[dict[str, Any]]) -> bytes:
    """
    Serializes historical job trend rows into UTF-8 CSV bytes for download,
    flattening nested `class_counts` dictionaries safely into columns or JSON text.
    """
    buf = io.StringIO()
    fieldnames = ["job_id", "filename", "completed_at", "total_count", "incoming_count", "outgoing_count", "avg_fps", "class_counts"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in items:
        writer.writerow({
            "job_id": row.get("job_id", ""),
            "filename": row.get("filename", ""),
            "completed_at": row.get("completed_at", ""),
            "total_count": row.get("total_count", 0),
            "incoming_count": row.get("incoming_count", 0),
            "outgoing_count": row.get("outgoing_count", 0),
            "avg_fps": row.get("avg_fps", 0.0),
            "class_counts": json.dumps(row.get("class_counts", {}), sort_keys=True)
        })
    return buf.getvalue().encode("utf-8")


    
def events_to_csv_bytes(events: list[dict[str, Any]]) -> bytes:
    """Serializes structured traffic events into UTF-8 CSV bytes."""
    buf = io.StringIO()
    fieldnames = ["event_type", "timestamp_sec", "frame_idx", "details"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for ev in events:
        writer.writerow(
            {
                "event_type": ev.get("event_type", ""),
                "timestamp_sec": ev.get("timestamp_sec", 0.0),
                "frame_idx": ev.get("frame_idx", 0),
                "details": json.dumps(ev.get("details", {}), sort_keys=True),
            }
        )
    return buf.getvalue().encode("utf-8")


def load_json_artifact(path: Union[str, Path]) -> Optional[dict[str, Any]]:
    """Safely loads a JSON report artifact if present on disk."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None
