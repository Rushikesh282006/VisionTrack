"""
VisionTrack - Structured Traffic Event Processor (Phase 3)
==========================================================
Emits structured, timestamped line-crossing and congestion-threshold events
and exports complete event logs for API persistence and reporting.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Union

from src.tracking.tracker import Track


@dataclass
class TrafficEvent:
    """Represents a structured traffic event detected during video analytics."""

    event_type: str  # e.g. "line_crossing" or "congestion_alert"
    timestamp_sec: float
    frame_idx: int
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventProcessor:
    """Generates and filters structured traffic analytics events."""

    def __init__(self, fps: float = 30.0, congestion_track_threshold: int = 12) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive.")
        self.fps = float(fps)
        self.congestion_track_threshold = congestion_track_threshold
        self.events: list[TrafficEvent] = []
        self._congestion_active = False

    def process_frame(
        self,
        frame_idx: int,
        tracks: list[Track],
        crossing_events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Records line-crossing events and edge-triggered congestion alerts for one frame.

        Returns:
            List of event dicts emitted on this frame.
        """
        emitted: list[TrafficEvent] = []

        # TODO (Task 12): Emit structured `line_crossing` & rising-edge `congestion_alert` events.
        # 1. Compute `timestamp_sec = round(max(frame_idx - 1, 0) / self.fps, 3)`.
        # 2. For each `ce` in `crossing_events`:
        #    Create `TrafficEvent(event_type="line_crossing", timestamp_sec=timestamp_sec,
        #                         frame_idx=frame_idx, details=dict(ce))`
        #    and append it to both `emitted` and `self.events`.
        # 3. Compute `active_count = sum(1 for t in tracks if t.state == "Tracked")`.
        # 4. Rising-edge congestion alert (avoids duplicate alert spam on consecutive frames):
        #    - If `active_count >= self.congestion_track_threshold` and not `self._congestion_active`:
        #        set `self._congestion_active = True`, create `TrafficEvent(
        #            event_type="congestion_alert", timestamp_sec=timestamp_sec,
        #            frame_idx=frame_idx,
        #            details={"active_tracks": active_count, "threshold": self.congestion_track_threshold}
        #        )`, and append to `emitted` and `self.events`.
        #    - Else if `active_count < self.congestion_track_threshold`:
        #        set `self._congestion_active = False`.
        # 5. Return `[ev.to_dict() for ev in emitted]`.
        timestamp_sec = round(max(frame_idx - 1, 0) / self.fps, 3)
        for ce in crossing_events:
            event = TrafficEvent(
                event_type="line_crossing",
                timestamp_sec=timestamp_sec,
                frame_idx=frame_idx,
                details=dict(ce),
            )
            emitted.append(event)
            self.events.append(event)

        active_count = sum(1 for t in tracks if t.state == "Tracked")

        if active_count >= self.congestion_track_threshold and not self._congestion_active:
            self._congestion_active = True
            event = TrafficEvent(
                event_type="congestion_alert",
                timestamp_sec=timestamp_sec,
                frame_idx=frame_idx,
                details={"active_tracks": active_count, "threshold": self.congestion_track_threshold},
            )
            emitted.append(event)
            self.events.append(event)
        elif active_count < self.congestion_track_threshold:
            self._congestion_active = False

        return [ev.to_dict() for ev in emitted]


    def get_events(self, event_type: Optional[str] = None) -> list[dict[str, Any]]:
        """Returns recorded events as dicts, optionally filtered by `event_type`."""
        items = self.events
        if event_type is not None:
            items = [e for e in items if e.event_type == event_type]
        return [e.to_dict() for e in items]

    def get_summary(self, max_recent: int = 50) -> dict[str, Any]:
        """Returns counts by event type plus the most recent events."""
        crossings = sum(1 for e in self.events if e.event_type == "line_crossing")
        alerts = sum(1 for e in self.events if e.event_type == "congestion_alert")
        return {
            "total_events": len(self.events),
            "line_crossing_events": crossings,
            "congestion_alerts": alerts,
            "recent_events": [e.to_dict() for e in self.events[-max_recent:]],
        }

    def export_json(self, output_path: Union[str, Path]) -> Path:
        """Exports the full event log to JSON."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **self.get_summary(max_recent=len(self.events)),
            "events": self.get_events(),
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out
