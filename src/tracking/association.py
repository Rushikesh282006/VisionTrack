"""
VisionTrack - ByteTrack Two-Stage Detection Association (Phase 2)
=================================================================
Implements confidence splitting and two-stage Hungarian matching:
  Stage 1: Match active tracks against HIGH-confidence detections.
  Stage 2: Recover remaining unmatched tracks against LOW-confidence detections
           (without spawning new tracks from unmatched low-confidence noise).
"""

from dataclasses import dataclass
from typing import Sequence

from src.tracking.tracker import (
    associate_detections_to_tracks,
    compute_iou_cost_matrix,
)

BBox = tuple[float, float, float, float]
DetectionTuple = tuple[BBox, int, float]  # (bbox, class_id, confidence)


@dataclass
class AssociationResult:
    """Outputs from ByteTrack-style two-stage association."""

    matched_high: list[tuple[int, DetectionTuple]]  # (track_idx, high_det)
    matched_low: list[tuple[int, DetectionTuple]]   # (track_idx, low_det)
    unmatched_track_indices: list[int]
    unmatched_high_detections: list[DetectionTuple]


def split_detections_by_confidence(
    detections: Sequence[DetectionTuple],
    high_conf_thresh: float = 0.50,
    low_conf_thresh: float = 0.10,
) -> tuple[list[DetectionTuple], list[DetectionTuple]]:
    """
    Partitions detections into (high_conf_dets, low_conf_dets).
    Detections strictly below `low_conf_thresh` are discarded as noise.
    """
    # TODO (Task 3A):
    # Loop over `detections` (each item is (bbox, class_id, conf)).
    # - If conf >= high_conf_thresh -> append to high_dets
    # - Else if conf >= low_conf_thresh -> append to low_dets
    # Return (high_dets, low_dets)
    high_dets = []
    low_dets = []

    for seq in detections:
        conf = seq[2]
        if conf >= high_conf_thresh:
            high_dets.append(seq)
        elif conf >= low_conf_thresh:
            low_dets.append(seq)

    return (high_dets, low_dets)

def two_stage_associate(
    track_boxes: Sequence[BBox],
    detections: Sequence[DetectionTuple],
    high_conf_thresh: float = 0.50,
    low_conf_thresh: float = 0.10,
    max_cost_high: float = 0.70,
    max_cost_low: float = 0.50,
) -> AssociationResult:
    """
    Performs ByteTrack two-stage IoU + Hungarian association:
      1. Match all tracks (`track_boxes`) against `high_dets` using `max_cost_high`.
      2. Take ONLY the unmatched tracks from Stage 1 and match them against
         `low_dets` using stricter `max_cost_low`.
      3. Return matched pairs, still-unmatched track indices, and unmatched high detections
         (unmatched low detections are intentionally dropped).
    """
    # TODO (Task 3B):
    # Step 1: Split detections via split_detections_by_confidence(...)
    #
    # Step 2 (Stage 1 - High Confidence):
    #   Compute cost_high = compute_iou_cost_matrix(list(track_boxes), [d[0] for d in high_dets])
    #   Run matches_h, unmatched_t_idx, unmatched_h_idx = associate_detections_to_tracks(
    #       cost_high, max_cost=max_cost_high
    #   )
    #   Build matched_high = [(t_i, high_dets[d_i]) for t_i, d_i in matches_h]
    #   Build unmatched_high_detections = [high_dets[d_i] for d_i in unmatched_h_idx]
    #
    # Step 3 (Stage 2 - Low Confidence Recovery):
    #   If unmatched_t_idx and low_dets:
    #       rem_track_boxes = [track_boxes[i] for i in unmatched_t_idx]
    #       Compute cost_low = compute_iou_cost_matrix(rem_track_boxes, [d[0] for d in low_dets])
    #       Run matches_l, rem_unmatched_local, _ = associate_detections_to_tracks(
    #           cost_low, max_cost=max_cost_low
    #       )
    #       NOTE: Convert local indices back to original track indices using unmatched_t_idx[local_i]!
    #       matched_low = [(unmatched_t_idx[local_t], low_dets[d_i]) for local_t, d_i in matches_l]
    #       final_unmatched_tracks = [unmatched_t_idx[local_t] for local_t in rem_unmatched_local]
    #   Else:
    #       matched_low = []
    #       final_unmatched_tracks = list(unmatched_t_idx)
    #
    # Return AssociationResult(
    #     matched_high=matched_high,
    #     matched_low=matched_low,
    #     unmatched_track_indices=final_unmatched_tracks,
    #     unmatched_high_detections=unmatched_high_detections,
    # )
    high_dets, low_dets = split_detections_by_confidence(detections,
    high_conf_thresh=high_conf_thresh,
    low_conf_thresh=low_conf_thresh,
    )

    cost_high = compute_iou_cost_matrix(list(track_boxes), [d[0] for d in high_dets])

    matches_h, unmatched_t_idx, unmatched_h_idx = associate_detections_to_tracks(cost_high, max_cost=max_cost_high)

    matched_high = [(t_i, high_dets[d_i]) for t_i, d_i in matches_h]
    unmatched_high_detections = [high_dets[d_i] for d_i in unmatched_h_idx]

    if unmatched_t_idx and low_dets:
        rem_track_boxes = [track_boxes[i] for i in unmatched_t_idx]
        cost_low = compute_iou_cost_matrix(rem_track_boxes, [d[0] for d in low_dets])
        matches_l, rem_unmatched_local, _ = associate_detections_to_tracks(cost_low, max_cost=max_cost_low)
        matched_low = [(unmatched_t_idx[local_t], low_dets[d_i]) for local_t, d_i in matches_l]
        final_unmatched_tracks = [unmatched_t_idx[local_t] for local_t in rem_unmatched_local]
    else:
        matched_low = []
        final_unmatched_tracks = list(unmatched_t_idx)

    return AssociationResult(
        matched_high=matched_high,
        matched_low=matched_low,
        unmatched_track_indices=final_unmatched_tracks,
        unmatched_high_detections=unmatched_high_detections
    )