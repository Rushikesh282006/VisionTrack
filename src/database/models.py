"""
VisionTrack - SQLAlchemy ORM Models (Phase 4)
=============================================
Persistent schema for asynchronous video tracking jobs and traffic analytics.
"""

from datetime import datetime, timezone
import enum
from typing import Any, Optional
import uuid

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, enum.Enum):
    """Lifecycle states of an asynchronous video processing job."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoJob(Base):
    """Persistent record for an asynchronous video detection & tracking job."""

    __tablename__ = "video_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    input_path: Mapped[str] = mapped_column(String(512), nullable=False)
    output_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)

    status: Mapped[str] = mapped_column(String(32), default=JobStatus.QUEUED.value, index=True)
    tripwire_ratio: Mapped[float] = mapped_column(Float, default=0.55)
    conf_threshold: Mapped[float] = mapped_column(Float, default=0.25)
    max_frames: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    progress: Mapped[float] = mapped_column(Float, default=0.0)
    frames_processed: Mapped[int] = mapped_column(Integer, default=0)
    avg_fps: Mapped[float] = mapped_column(Float, default=0.0)

    incoming_count: Mapped[int] = mapped_column(Integer, default=0)
    outgoing_count: Mapped[int] = mapped_column(Integer, default=0)
    total_count: Mapped[int] = mapped_column(Integer, default=0)
    class_counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    analytics_summary: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[list["JobAnalyticsEvent"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
    )


class JobAnalyticsEvent(Base):
    """Granular persisted traffic analytics record linked to a VideoJob."""

    __tablename__ = "job_analytics_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_jobs.id", ondelete="CASCADE"),
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), default="summary")
    vehicle_class: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    direction: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    count: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    job: Mapped["VideoJob"] = relationship(back_populates="events")
