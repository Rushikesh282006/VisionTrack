"""
VisionTrack API Routes Package (Phase 4)
"""

from src.api.routes.analytics import router as analytics_router
from src.api.routes.jobs import router as jobs_router
from src.api.routes.websocket import router as websocket_router

__all__ = ["jobs_router", "analytics_router", "websocket_router"]
