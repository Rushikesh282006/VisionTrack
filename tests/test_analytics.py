"""Tests for Phase 3 Traffic Analytics: multi-line counting, heatmaps, stats, events."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analytics.density import DensityHeatmap
from src.analytics.traffic_stats import TrafficStatsAggregator
from src.tracking.counter import (
    CountingLine,
    MultiLineCounter,
    classify_crossing_direction,
    load_counting_lines_from_yaml,
)
from src.tracking.tracker import Track


class TestMultiLineCounter(unittest.TestCase):
    """Tests for Task 10A & 10B: general line crossing and multi-line counting."""

    def test_classify_crossing_direction_horizontal_vertical_and_inverted(self) -> None:
        # Horizontal left-to-right line: downward motion -> incoming, upward -> outgoing
        self.assertEqual(
            classify_crossing_direction((50, 80), (50, 120), (0, 100), (200, 100)),
            "incoming",
        )
        self.assertEqual(
            classify_crossing_direction((50, 120), (50, 80), (0, 100), (200, 100)),
            "outgoing",
        )
        # Inverted direction flips the classification
        self.assertEqual(
            classify_crossing_direction(
                (50, 80), (50, 120), (0, 100), (200, 100), invert_direction=True
            ),
            "outgoing",
        )
        # Vertical top-to-bottom line (dx=0, dy=200): moving left (vx < 0) -> cross = -200*(-40) > 0 -> incoming
        self.assertEqual(
            classify_crossing_direction((120, 50), (80, 50), (100, 0), (100, 200)),
            "incoming",
        )
        self.assertEqual(
            classify_crossing_direction((80, 50), (120, 50), (100, 0), (100, 200)),
            "outgoing",
        )

    def test_load_counting_lines_from_yaml(self) -> None:
        lines = load_counting_lines_from_yaml("configs/counting_config.yaml", 1000, 500)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].name, "entry_gate")
        self.assertEqual(lines[0].line_start, (0.0, 200.0))
        self.assertEqual(lines[1].name, "exit_gate")
        self.assertEqual(lines[1].line_end, (1000.0, 350.0))

    def test_multiline_counter_per_line_dedup_and_events(self) -> None:
        lines = [
            CountingLine(name="gate_a", line_start=(0.0, 100.0), line_end=(200.0, 100.0)),
            CountingLine(name="gate_b", line_start=(0.0, 200.0), line_end=(200.0, 200.0)),
        ]
        counter = MultiLineCounter(lines=lines, class_names={0: "car", 2: "bus"})

        # Car 1 moves down across gate_a (y: 80 -> 120)
        t1 = Track(track_id=1, bbox=(40.0, 70.0, 60.0, 90.0), class_id=0, confidence=0.9)
        t1.update(bbox=(40.0, 110.0, 60.0, 130.0), confidence=0.9)  # center y: 80 -> 120

        res1 = counter.update([t1])
        self.assertEqual(res1["total"], 1)
        self.assertEqual(res1["by_line"]["gate_a"]["incoming"], 1)
        self.assertEqual(res1["by_line"]["gate_b"]["incoming"], 0)
        self.assertEqual(len(res1["new_events"]), 1)
        self.assertEqual(res1["new_events"][0]["line_name"], "gate_a")
        self.assertEqual(res1["new_events"][0]["class_name"], "car")

        # Duplicate guard on gate_a, then Car 1 crosses gate_b (y: 120 -> 220)
        t1.update(bbox=(40.0, 210.0, 60.0, 230.0), confidence=0.9)
        res2 = counter.update([t1])
        self.assertEqual(res2["by_line"]["gate_a"]["incoming"], 1)
        self.assertEqual(res2["by_line"]["gate_b"]["incoming"], 1)
        self.assertEqual(res2["total"], 2)
        self.assertEqual(res2["details"]["incoming"]["car"], 2)

        # Bus 2 moves up across gate_b (y: 220 -> 180)
        t2 = Track(track_id=2, bbox=(90.0, 210.0, 110.0, 230.0), class_id=2, confidence=0.9)
        t2.update(bbox=(90.0, 170.0, 110.0, 190.0), confidence=0.9)
        res3 = counter.update([t2])
        self.assertEqual(res3["outgoing"], 1)
        self.assertEqual(res3["by_line"]["gate_b"]["outgoing"], 1)
        self.assertEqual(res3["total"], 3)


class TestDensityHeatmap(unittest.TestCase):
    """Tests for Task 11A: spatial density accumulation, masked overlay, congestion summary."""

    def test_density_accumulation_overlay_and_summary(self) -> None:
        hm = DensityHeatmap(
            frame_width=160,
            frame_height=120,
            grid_rows=6,
            grid_cols=8,
            decay=1.0,
            congestion_track_threshold=4,
        )
        # Empty heatmap overlay leaves black frame untouched
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        np.testing.assert_array_equal(hm.render_overlay(blank), blank)

        # Two tracked cars in bottom-right region + one tentative track ignored
        t1 = Track(track_id=1, bbox=(100.0, 60.0, 140.0, 100.0), class_id=0, confidence=0.9)
        t1.update(bbox=(100.0, 60.0, 140.0, 100.0), confidence=0.9)  # hits=2 -> Tracked
        t2 = Track(track_id=2, bbox=(110.0, 70.0, 150.0, 110.0), class_id=0, confidence=0.9)
        t2.update(bbox=(110.0, 70.0, 150.0, 110.0), confidence=0.9)  # Tracked
        t_tentative = Track(track_id=3, bbox=(0.0, 0.0, 20.0, 20.0), class_id=0, confidence=0.5)

        hm.update([t1, t2, t_tentative])
        summary = hm.get_summary()
        self.assertEqual(summary["frames_recorded"], 1)
        self.assertEqual(summary["max_active_tracks"], 2)
        self.assertEqual(summary["congestion_level"], "medium")
        self.assertEqual(summary["peak_density"], 2.0)

        overlay = hm.render_overlay(blank, alpha=0.5)
        self.assertGreater(int(overlay[80, 120].sum()), 0)  # active road region colored
        self.assertEqual(int(overlay[5, 5].sum()), 0)       # unvisited corner stays black

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = hm.save_overlay(Path(tmpdir) / "heatmap.png", blank)
            self.assertTrue(saved.exists())


class TestTrafficStatsAggregator(unittest.TestCase):
    """Tests for Task 11B: video-time window bucketing, flow rate, and JSON export."""

    def test_time_window_bucketing_and_json_export(self) -> None:
        # 10 fps, 5s window -> frames 1..50 in window 0 ([0s, 5s)), frame 51+ in window 1 ([5s, 10s))
        stats = TrafficStatsAggregator(fps=10.0, window_seconds=5.0)
        t1 = Track(track_id=1, bbox=(10.0, 10.0, 30.0, 30.0), class_id=0, confidence=0.9)
        t1.update(bbox=(10.0, 15.0, 30.0, 35.0), confidence=0.9)  # Tracked

        stats.record_frame(
            frame_idx=5,
            tracks=[t1],
            crossing_events=[
                {"line_name": "entry_gate", "class_name": "car", "direction": "incoming"}
            ],
        )
        stats.record_frame(
            frame_idx=55,
            tracks=[t1],
            crossing_events=[
                {"line_name": "exit_gate", "class_name": "bus", "direction": "outgoing"},
                {"line_name": "exit_gate", "class_name": "car", "direction": "incoming"},
            ],
        )

        summary = stats.get_summary()
        self.assertEqual(summary["num_windows"], 2)
        self.assertEqual(summary["total_crossings"], 3)
        self.assertEqual(summary["class_distribution"], {"car": 2, "bus": 1})

        windows = summary["windows"]
        self.assertEqual(windows[0]["window_start_sec"], 0.0)
        self.assertEqual(windows[0]["total"], 1)
        self.assertEqual(windows[0]["flow_rate_per_min"], 12.0)  # 1 * (60 / 5)
        self.assertEqual(windows[1]["window_start_sec"], 5.0)
        self.assertEqual(windows[1]["total"], 2)
        self.assertEqual(windows[1]["flow_rate_per_min"], 24.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = stats.export_json(Path(tmpdir) / "traffic_stats.json")
            self.assertTrue(json_path.exists())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["total_crossings"], 3)


if __name__ == "__main__":
    unittest.main()
