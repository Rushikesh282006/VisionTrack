"""
Unit & Behavioral Tests for Phase 2: Kalman Filter, ByteTrack Association & MOT Evaluation.
"""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.tracking_metrics import evaluate_tracking_sequence
from src.pipeline import VideoPipeline
from src.tracking import (
    ByteTrackTracker,
    KalmanFilter,
    SimpleTracker,
    VehicleCounter,
    bbox_to_z,
    z_to_bbox,
)


class _SequenceDetector:
    """Deterministic mock detector replaying pre-scripted per-frame detections."""

    def __init__(self, frame_detections: list[list[tuple[tuple[float, float, float, float], int, float]]]):
        self.frame_detections = frame_detections
        self.idx = 0
        self.seen_conf_thresholds: list[float | None] = []

    def predict(self, frame, imgsz=640, return_annotated=False, conf_threshold=None):
        self.seen_conf_thresholds.append(conf_threshold)
        raw = self.frame_detections[self.idx] if self.idx < len(self.frame_detections) else []
        self.idx += 1

        class _Det:
            def __init__(self, box, cid, conf):
                self.box = box
                self.class_id = cid
                self.confidence = conf

        class _Res:
            def __init__(self, dets):
                self.detections = dets

        filtered = [
            _Det(b, c, conf)
            for (b, c, conf) in raw
            if conf_threshold is None or conf >= conf_threshold
        ]
        return _Res(filtered)


class TestKalmanAndByteTrack(unittest.TestCase):

    def test_kalman_constant_velocity_and_roundtrip(self):
        """Verifies box <-> measurement round-trip and velocity estimation."""
        box = (100.0, 200.0, 180.0, 260.0)
        np.testing.assert_allclose(box, z_to_bbox(bbox_to_z(box)), atol=1e-4)

        kf = KalmanFilter(dt=1.0)
        mean, cov = kf.initiate(bbox_to_z(box))
        for step in range(1, 11):
            mean, cov = kf.predict(mean, cov)
            moved = (100.0 + 10.0 * step, 200.0 + 4.0 * step, 180.0 + 10.0 * step, 260.0 + 4.0 * step)
            mean, cov = kf.update(mean, cov, bbox_to_z(moved))

        self.assertLess(abs(mean[4] - 10.0), 1.0)
        self.assertLess(abs(mean[5] - 4.0), 1.0)

    def test_crossing_vehicles_preserve_identities(self):
        """Two vehicles crossing paths maintain consistent IDs without swapping."""
        # TODO (Task 6B - Part 1):
        # Simulate 10 frames where:
        #   - Vehicle A moves right:  x1 = 50 + f * 20, y = 100 (width=40, height=40)
        #   - Vehicle B moves left:   x1 = 230 - f * 20, y = 100 (width=40, height=40)
        # Notice they overlap around frames 4-5!
        # Run ByteTrackTracker across all 10 frames, record the final (track_id, bbox) positions,
        # and assert:
        #   1. Exactly 2 tracks are active at the end (no extra IDs created: tracker.next_id == 3).
        #   2. The track with ID 1 (started on the left) ends on the RIGHT side (cx > 150),
        #      and track ID 2 (started on the right) ends on the LEFT side (cx < 150)!
        tracker = ByteTrackTracker(high_conf_thresh=0.5, low_conf_thresh=0.1, max_lost_frames=5)
        

    def test_occlusion_missed_and_low_conf_recovery(self):
        """Track survives full occlusion + low-conf detection while rejecting noise."""
        # TODO (Task 6B - Part 2):
        # Simulate 10 frames of a fast-moving car (x1 = 100 + f * 15, width=40):
        #   - Frame 5: full occlusion (only noise det at (500,500,540,540) with conf=0.18)
        #   - Frame 6: partial occlusion (car det with low conf=0.22 + noise det conf=0.18)
        #   - Other frames: car det with conf=0.90 + noise det conf=0.18
        # Assert ByteTrackTracker ends with track ID [1] and next_id == 2 (noise never spawned!).

        

    def test_track_expiration_after_max_lost_frames(self):
        """Track transitions to Removed after exceeding max_lost_frames."""
        tracker = ByteTrackTracker(max_lost_frames=2)
        box = (10.0, 10.0, 50.0, 50.0)
        tracker.update([(box, 0, 0.9)])
        tracker.update([(box, 0, 0.9)])  # confirmed Tracked
        self.assertEqual(len(tracker.tracks), 1)
        # Miss for 3 frames (> max_lost_frames=2)
        for _ in range(3):
            active = tracker.update([])
        self.assertEqual(active, [])
        self.assertEqual(tracker.tracks, [])

    def test_pipeline_with_bytetrack_and_default_conf(self):
        """Verifies VideoPipeline passes low_conf_thresh to detector even when conf_threshold=None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = Path(tmpdir) / "seq.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (200, 200))
            for _ in range(4):
                writer.write(np.zeros((200, 200, 3), dtype=np.uint8))
            writer.release()

            seq = [[((40.0, 40.0 + i * 10, 80.0, 80.0 + i * 10), 0, 0.85)] for i in range(4)]
            det = _SequenceDetector(seq)
            bt = ByteTrackTracker(low_conf_thresh=0.12)
            counter = VehicleCounter((0.0, 100.0), (200.0, 100.0))
            pipe = VideoPipeline(det, bt, counter)

            metrics = pipe.process_video(str(vid_path), max_frames=4, conf_threshold=None)
            self.assertEqual(metrics["frames_processed"], 4)
            self.assertTrue(all(c == 0.12 for c in det.seen_conf_thresholds))

    def test_identity_annotated_tracking_benchmark_bytetrack_vs_simple(self):
        """Compares ByteTrackTracker vs SimpleTracker on identity-annotated crossing/occlusion data."""
        gt_frames = []
        det_frames = []
        for f in range(10):
            car_box = (50.0 + f * 18.0, 100.0, 90.0 + f * 18.0, 140.0)
            gt_frames.append([(1, car_box)])
            if f == 5:
                det_frames.append([])  # occluded
            elif f == 6:
                det_frames.append([(car_box, 0, 0.22)])  # low-confidence recovery
            else:
                det_frames.append([(car_box, 0, 0.90)])

        bt = ByteTrackTracker(high_conf_thresh=0.5, low_conf_thresh=0.1, max_lost_frames=5)
        st = SimpleTracker(max_cost=0.7, max_lost_frames=5)

        bt_preds = []
        st_preds = []
        for dets in det_frames:
            bt_preds.append([(t.track_id, t.bbox) for t in bt.update(dets)])
            st_preds.append([(t.track_id, t.bbox) for t in st.update(dets)])

        bt_eval = evaluate_tracking_sequence(gt_frames, bt_preds)
        st_eval = evaluate_tracking_sequence(gt_frames, st_preds)

        self.assertEqual(bt_eval.id_switches, 0)
        self.assertGreater(bt_eval.mota, st_eval.mota)


if __name__ == "__main__":
    unittest.main()
