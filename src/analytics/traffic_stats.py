"""
VisionTrack - Time-Window Traffic Statistics & JSON Export (Phase 3)
====================================================================
Aggregates frame-by-frame vehicle counts and active track density into fixed
time-window buckets (e.g. every 10s) and exports structured JSON reports.
"""

import json
from pathlib import Path
from typing import Any, Union

from src.tracking.tracker import Track


class TrafficStatsAggregator:
    """Aggregates directional counts, classes, and density over time windows."""

    def __init__(self, fps: float = 30.0, window_seconds: float = 10.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")

        self.fps = float(fps)
        self.window_seconds = float(window_seconds)
        self.buckets: dict[int, dict[str, Any]] = {}
        self.class_totals: dict[str, int] = {}
        self.total_crossings = 0

    def _get_or_create_bucket(self, bucket_idx: int) -> dict[str, Any]:
        if bucket_idx not in self.buckets:
            start_sec = round(bucket_idx * self.window_seconds, 2)
            end_sec = round((bucket_idx + 1) * self.window_seconds, 2)
            self.buckets[bucket_idx] = {
                "window_index": bucket_idx,
                "window_start_sec": start_sec,
                "window_end_sec": end_sec,
                "incoming": 0,
                "outgoing": 0,
                "total": 0,
                "by_class": {},
                "by_line": {},
                "_active_samples": [],
            }
        return self.buckets[bucket_idx]

    def record_frame(
        self,
        frame_idx: int,
        tracks: list[Track],
        crossing_events: list[dict[str, Any]],
    ) -> None:
        """
        Records active track count and crossing events into the appropriate time bucket.

        Args:
            frame_idx: 1-based frame index from VideoPipeline.
            tracks: Current frame tracks.
            crossing_events: `new_events` emitted by `MultiLineCounter.update(...)`.
        """
        # TODO (Task 11B): Bucket frame telemetry into fixed time windows.
        # 1. Compute timestamp in seconds (use 0-based `max(frame_idx - 1, 0) / self.fps`)
        #    and `bucket_idx = int(timestamp_sec // self.window_seconds)`.
        # 2. Fetch `bucket = self._get_or_create_bucket(bucket_idx)`.
        # 3. Count active tracked vehicles: `active_count = sum(1 for t in tracks if t.state == "Tracked")`
        #    and append `active_count` to `bucket["_active_samples"]`.
        # 4. For each `event` in `crossing_events`:
        #    - `direction = event.get("direction", "incoming")` ("incoming" or "outgoing")
        #    - `class_name = event.get("class_name", "car")`
        #    - `line_name = event.get("line_name", "default")`
        #    - Increment `bucket[direction]`, `bucket["total"]`, and `self.total_crossings`.
        #    - Increment `bucket["by_class"][class_name]` and `self.class_totals[class_name]`.
        #    - Increment `bucket["by_line"][line_name]` (init to 0 if missing).
        bucket_idx = int(max(frame_idx - 1, 0) / self.fps // self.window_seconds)
        bucket = self._get_or_create_bucket(bucket_idx)
        active_count = sum(1 for t in tracks if t.state == "Tracked")
        bucket["_active_samples"].append(active_count)
        for event in crossing_events:
            direction = event.get("direction", "incoming")
            class_name = event.get("class_name", "car")
            line_name = event.get("line_name", "default")
            bucket[direction] += 1
            bucket["total"] += 1
            self.total_crossings += 1
            bucket["by_class"][class_name] = (
                bucket["by_class"].get(class_name, 0) + 1
            )
            self.class_totals[class_name] = (
                self.class_totals.get(class_name, 0) + 1
            )
            bucket["by_line"][line_name] = (
                bucket["by_line"].get(line_name, 0) + 1
            )

    def get_windows(self) -> list[dict[str, Any]]:
        """Returns time-ordered window statistics including flow rate (vehicles/min)."""
        windows: list[dict[str, Any]] = []
        for idx in sorted(self.buckets):
            b = self.buckets[idx]
            samples = b["_active_samples"]
            avg_active = float(sum(samples) / len(samples)) if samples else 0.0
            peak_active = max(samples) if samples else 0
            flow_per_min = float(b["total"]) * (60.0 / self.window_seconds)

            windows.append(
                {
                    "window_index": b["window_index"],
                    "window_start_sec": b["window_start_sec"],
                    "window_end_sec": b["window_end_sec"],
                    "incoming": b["incoming"],
                    "outgoing": b["outgoing"],
                    "total": b["total"],
                    "flow_rate_per_min": round(flow_per_min, 2),
                    "avg_active_tracks": round(avg_active, 2),
                    "peak_active_tracks": peak_active,
                    "by_class": dict(b["by_class"]),
                    "by_line": dict(b["by_line"]),
                }
            )
        return windows

    def get_summary(self) -> dict[str, Any]:
        """Returns full time-series summary across all recorded windows."""
        windows = self.get_windows()
        peak_window = max(windows, key=lambda w: w["total"]) if windows else None
        mean_flow = (
            float(sum(w["flow_rate_per_min"] for w in windows) / len(windows))
            if windows
            else 0.0
        )
        return {
            "fps": self.fps,
            "window_seconds": self.window_seconds,
            "num_windows": len(windows),
            "total_crossings": self.total_crossings,
            "mean_flow_rate_per_min": round(mean_flow, 2),
            "peak_window": peak_window,
            "class_distribution": dict(self.class_totals),
            "windows": windows,
        }

    def export_json(self, output_path: Union[str, Path]) -> Path:
        """Writes the full time-window traffic report to a JSON file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.get_summary(), f, indent=2)
        return out
