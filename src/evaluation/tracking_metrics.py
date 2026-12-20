"""
VisionTrack - Identity-Annotated MOT Tracking Evaluation (Phase 2)
==================================================================
Computes CLEAR MOT metrics (MOTA, False Positives, False Negatives, ID Switches)
STRICTLY from identity-annotated ground-truth trajectories.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.training.metrics import compute_iou

BBox = tuple[float, float, float, float]


@dataclass
class TrackingEvalReport:
    """Summary CLEAR MOT metrics over an identity-annotated video sequence."""

    total_gt_objects: int
    true_positives: int
    false_positives: int
    false_negatives: int
    id_switches: int
    mota: float


def evaluate_tracking_sequence(
    gt_frames: Sequence[list[tuple[int, BBox]]],
    pred_frames: Sequence[list[tuple[int, BBox]]],
    iou_threshold: float = 0.50,
) -> TrackingEvalReport:
    """
    Evaluates predicted tracks against identity-annotated ground-truth trajectories.

    Args:
        gt_frames:   Per-frame list of (gt_object_id, bbox) with persistent GT identities.
        pred_frames: Per-frame list of (track_id, bbox) returned by a tracker.
        iou_threshold: Minimum IoU to count a predicted track as matching a GT object.

    Raises:
        ValueError: If `gt_frames` and `pred_frames` lengths differ or no GT objects exist.
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError("gt_frames and pred_frames must have identical frame counts.")

    total_gt = sum(len(f) for f in gt_frames)
    if total_gt == 0:
        raise ValueError("Cannot evaluate tracking metrics without identity-annotated GT objects.")

    # TODO (Task 6A): Implement CLEAR MOT frame-by-frame matching:
    # 1. Maintain `last_pred_for_gt: dict[int, int] = {}` and counters:
    #    tp = 0, fp = 0, fn = 0, id_switches = 0
    # 2. For each (gts, preds) in zip(gt_frames, pred_frames):
    #    - If gts is empty: fp += len(preds); continue
    #    - If preds is empty: fn += len(gts); continue
    #    - Build (len(gts), len(preds)) IoU cost matrix: cost[i, j] = 1.0 - compute_iou(gts[i][1], preds[j][1])
    #    - Run row_ind, col_ind = linear_sum_assignment(cost)
    #    - Keep valid matches where (1.0 - cost[r, c]) >= iou_threshold
    #    - matched_count = len(valid_matches)
    #    - tp += matched_count
    #    - fn += len(gts) - matched_count
    #    - fp += len(preds) - matched_count
    #    - For each valid (r, c):
    #         gt_id = gts[r][0]
    #         pred_id = preds[c][0]
    #         if gt_id in last_pred_for_gt and last_pred_for_gt[gt_id] != pred_id:
    #             id_switches += 1
    #         last_pred_for_gt[gt_id] = pred_id
    # 3. Compute mota = 1.0 - (fn + fp + id_switches) / total_gt
    # 4. Return TrackingEvalReport(...)
    last_pred_for_gt: dict[int, int] = {}
    tp = 0
    fp = 0
    fn = 0
    id_switches = 0
    for gts, preds in zip(gt_frames, pred_frames):
        if not gts:
            fp += len(preds)
            continue
        if not preds:
            fn += len(gts)
            continue
        cost = np.ones((len(gts), len(preds)))
        for i, (gt_id, gt_bbox) in enumerate(gts):
            for j, (pred_id, pred_bbox) in enumerate(preds):
                cost[i, j] = 1.0 - compute_iou(gt_bbox, pred_bbox)
        row_ind, col_ind = linear_sum_assignment(cost)
        valid_matches = []
        for r, c in zip(row_ind, col_ind):
            if (1.0 - cost[r, c]) >= iou_threshold:
                valid_matches.append((r, c))
        matched_count = len(valid_matches)
        tp += matched_count
        fn += len(gts) - matched_count
        fp += len(preds) - matched_count
        for r, c in valid_matches:
            gt_id = gts[r][0]
            pred_id = preds[c][0]
            if gt_id in last_pred_for_gt and last_pred_for_gt[gt_id] != pred_id:
                id_switches += 1
            last_pred_for_gt[gt_id] = pred_id
    mota = 1.0 - (fn + fp + id_switches) / total_gt
    return TrackingEvalReport(total_gt, tp, fp, fn, id_switches, mota)
