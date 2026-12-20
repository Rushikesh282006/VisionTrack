"""
VisionTrack Multi-Object Tracking & Vehicle Counting Module
===========================================================
Modular tracker, Hungarian matching, Track lifecycle management,
and directional virtual tripwire counting.
"""

from src.tracking.tracker import (
    Track,
    SimpleTracker,
    KalmanTrack,
    ByteTrackTracker,
    compute_iou_cost_matrix,
    associate_detections_to_tracks,
)
from src.tracking.kalman_filter import (
    KalmanFilter,
    bbox_to_z,
    z_to_bbox,
)
from src.tracking.association import (
    AssociationResult,
    split_detections_by_confidence,
    two_stage_associate,
)
from src.tracking.counter import (
    Point,
    ccw,
    do_segments_intersect,
    VehicleCounter,
)

__all__ = [
    "Track",
    "SimpleTracker",
    "KalmanTrack",
    "ByteTrackTracker",
    "KalmanFilter",
    "bbox_to_z",
    "z_to_bbox",
    "AssociationResult",
    "split_detections_by_confidence",
    "two_stage_associate",
    "compute_iou_cost_matrix",
    "associate_detections_to_tracks",
    "Point",
    "ccw",
    "do_segments_intersect",
    "VehicleCounter",
]
