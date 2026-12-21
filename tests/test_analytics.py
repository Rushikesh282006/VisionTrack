"""Tests for Phase 3 Traffic Analytics: multi-line counting, heatmaps, stats, events."""

from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
