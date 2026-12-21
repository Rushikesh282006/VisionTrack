"""
VisionTrack - Historical Analytics API Routes (Phase 4)
=====================================================
Exposes aggregated vehicle counts and recent job trend metrics from PostgreSQL.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.api.schemas import AnalyticsSummaryResponse, AnalyticsTrendsResponse
from src.database.connection import get_db
from src.database.repositories import JobRepository

router = APIRouter(prefix="/analytics", tags=["Traffic Analytics"])


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def analytics_summary(db: Session = Depends(get_db)):
    """Returns global job totals, vehicle counts, and average processing FPS."""
    # TODO (Task 9C - Part 1):
    # Build `repo = JobRepository(db)`, call `data = repo.get_analytics_summary()`,
    # and return `AnalyticsSummaryResponse(**data)`.
    repo = JobRepository(db)
    data = repo.get_analytics_summary()
    return AnalyticsSummaryResponse(**data)

@router.get("/trends", response_model=AnalyticsTrendsResponse)
def analytics_trends(
    limit: int = Query(20, ge=1, le=100, description="Max recent completed jobs to return"),
    db: Session = Depends(get_db),
):
    """Returns historical completed job analytics ordered newest-first."""
    # TODO (Task 9C - Part 2):
    # Build `repo = JobRepository(db)`, call `rows = repo.get_analytics_trends(limit=limit)`,
    # and return `AnalyticsTrendsResponse(items=rows)`.
    repo = JobRepository(db)
    rows = repo.get_analytics_trends(limit=limit)
    return AnalyticsTrendsResponse(items=rows)