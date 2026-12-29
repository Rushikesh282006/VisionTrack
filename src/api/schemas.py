"""
VisionTrack API - Pydantic Request & Response Schemas
=====================================================
Defines strict data contracts and validation schemas for the REST API.
"""

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Normalized or pixel bounding box coordinates."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class DetectionItem(BaseModel):
    """A single localized object prediction."""
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: BoundingBox


class DetectionResponse(BaseModel):
    """Response payload for image detection endpoint."""
    success: bool = True
    total_detections: int
    class_counts: dict[str, int]
    inference_time_ms: float
    detections: list[DetectionItem]
    annotated_image_b64: Optional[str] = None


class HealthResponse(BaseModel):
    """System diagnostic and health status."""
    status: str = "healthy"
    device: str = "cpu"
    model_loaded: bool = True
    uptime_seconds: float


class VideoTrackResponse(BaseModel):
    """Response payload for video tracking and analytics endpoint."""
    success: bool = True
    frames_processed: int
    avg_fps: float
    incoming_count: int
    outgoing_count: int
    total_count: int
    details: dict


class JobStatusResponse(BaseModel):
    """Status and progress metadata for an asynchronous video job."""
    job_id: str
    filename: str
    status: str
    progress: float = Field(0.0, ge=0.0, le=1.0)
    tripwire_ratio: float
    conf_threshold: float
    max_frames: Optional[int] = None
    error_message: Optional[str] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class JobResultResponse(BaseModel):
    """Final analytics results returned for a completed asynchronous video job."""
    job_id: str
    filename: str
    status: str
    frames_processed: int
    avg_fps: float
    incoming_count: int
    outgoing_count: int
    total_count: int
    class_counts: dict[str, Any] = Field(default_factory=dict)
    output_path: Optional[str] = None
    analytics_summary: Optional[dict[str, Any]] = None
    completed_at: Optional[datetime] = None


class AnalyticsSummaryResponse(BaseModel):
    """Aggregated historical analytics across all processed video jobs."""
    total_jobs: int
    completed_jobs: int
    failed_jobs: int
    total_vehicles: int
    incoming_vehicles: int
    outgoing_vehicles: int
    avg_fps: float


class AnalyticsTrendItem(BaseModel):
    """Single historical job point for trend visualizations."""
    job_id: str
    filename: str
    completed_at: Optional[str] = None
    total_count: int
    incoming_count: int
    outgoing_count: int
    avg_fps: float
    class_counts: dict[str, Any] = Field(default_factory=dict)


class AnalyticsTrendsResponse(BaseModel):
    """List of recent completed jobs for historical trend reporting."""
    items: list[AnalyticsTrendItem]
