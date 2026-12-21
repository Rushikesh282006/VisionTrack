"""
VisionTrack - Traffic Analytics Engine (Phase 3)
================================================
Spatial density heatmaps, time-window statistics, and structured traffic events.
Independent of FastAPI, Redis, and Streamlit.
"""

from src.analytics.density import DensityHeatmap
from src.analytics.event_processor import EventProcessor, TrafficEvent
from src.analytics.traffic_stats import TrafficStatsAggregator

__all__ = [
    "DensityHeatmap",
    "EventProcessor",
    "TrafficEvent",
    "TrafficStatsAggregator",
]
