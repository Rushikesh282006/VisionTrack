"""
VisionTrack - Historical Analytics API Routes (Phase 4)
=====================================================
Exposes aggregated vehicle counts and recent job trend metrics from PostgreSQL.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.api.schemas import AnalyticsSummaryResponse, AnalyticsTrendsResponse
from src.api.security import require_api_key
from src.dashboard_helpers import load_json_artifact
from src.database.connection import get_db
from src.database.repositories import JobRepository

router = APIRouter(
    prefix="/analytics",
    tags=["Traffic Analytics"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def analytics_summary(db: Session = Depends(get_db)):
    """Returns global job totals, vehicle counts, and average processing FPS."""
    repo = JobRepository(db)
    data = repo.get_analytics_summary()
    return AnalyticsSummaryResponse(**data)


@router.get("/trends", response_model=AnalyticsTrendsResponse)
def analytics_trends(
    limit: int = Query(20, ge=1, le=100, description="Max recent completed jobs to return"),
    db: Session = Depends(get_db),
):
    """Returns historical completed job analytics ordered newest-first."""
    repo = JobRepository(db)
    rows = repo.get_analytics_trends(limit=limit)
    return AnalyticsTrendsResponse(items=rows)


@router.get("/benchmarks")
def analytics_benchmarks():
    """Returns measured ONNX/PyTorch deployment benchmarks and KITTI evaluation JSON artifacts."""
    return {
        "deployment_benchmark": load_json_artifact("outputs/deployment_benchmark.json"),
        "kitti_eval_comparison": load_json_artifact("outputs/kitti_eval_comparison.json"),
        "kitti_deployment_benchmark": load_json_artifact("outputs/kitti_deployment_benchmark.json"),
    }