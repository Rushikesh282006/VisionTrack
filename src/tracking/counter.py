"""
VisionTrack - Virtual Tripwire & Multi-Line Vehicle Counter
===========================================================
Directional line-crossing detection and multi-line traffic counting.
Preserves the single-line `VehicleCounter` baseline API while adding
`CountingLine` and `MultiLineCounter` for Phase 3 analytics.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union
import yaml

from src.tracking.tracker import Track

Point = tuple[float, float]


@dataclass
class CountingLine:
    """Configuration for a single virtual tripwire line in pixel space."""

    name: str
    line_start: Point
    line_end: Point
    incoming_label: str = "incoming"
    outgoing_label: str = "outgoing"
    invert_direction: bool = False


def ccw(A: Point, B: Point, C: Point) -> float:
    """Computes orientation of triplet (A, B, C)."""
    return (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])


def do_segments_intersect(A: Point, B: Point, C: Point, D: Point) -> bool:
    """
    Returns True if line segment AB intersects line segment CD using the CCW orientation test.
    """
    cd_opposite = (ccw(A, B, C) > 0) != (ccw(A, B, D) > 0)
    ab_opposite = (ccw(C, D, A) > 0) != (ccw(C, D, B) > 0)
    return cd_opposite and ab_opposite


def classify_crossing_direction(
    prev_pt: Point,
    curr_pt: Point,
    line_start: Point,
    line_end: Point,
    invert_direction: bool = False,
) -> str:
    """
    Determines crossing direction ("incoming" or "outgoing") for ANY line orientation
    using the 2D cross product of the line vector (dx, dy) and motion vector (vx, vy).

    Notice: for a horizontal left-to-right line (dx > 0, dy = 0),
    cross = dx * vy - 0 > 0 when vy > 0 (moving down = "incoming").
    """
    # TODO (Task 10A): Implement general 2D cross-product direction classification.
    # 1. Compute line vector: dx = line_end[0] - line_start[0], dy = line_end[1] - line_start[1]
    # 2. Compute motion vector: vx = curr_pt[0] - prev_pt[0], vy = curr_pt[1] - prev_pt[1]
    # 3. Compute 2D cross product: cross = dx * vy - dy * vx
    # 4. If `invert_direction` is True, flip `cross = -cross`.
    # 5. Return `"incoming"` if `cross >= 0` else `"outgoing"`.
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    vx = curr_pt[0] - prev_pt[0]
    vy = curr_pt[1] - prev_pt[1]
    cross = dx * vy - dy * vx
    if invert_direction:
        cross = -cross
    return "incoming" if cross >= 0 else "outgoing"


def load_counting_lines_from_yaml(
    config_path: Union[str, Path],
    frame_width: int,
    frame_height: int,
) -> list[CountingLine]:
    """Loads normalized counting lines from YAML and scales them to pixel coordinates."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Counting config not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    lines: list[CountingLine] = []
    for item in raw.get("counting_lines", []):
        sx, sy = item["start"]
        ex, ey = item["end"]
        lines.append(
            CountingLine(
                name=str(item["name"]),
                line_start=(float(sx) * frame_width, float(sy) * frame_height),
                line_end=(float(ex) * frame_width, float(ey) * frame_height),
                incoming_label=str(item.get("incoming_label", "incoming")),
                outgoing_label=str(item.get("outgoing_label", "outgoing")),
                invert_direction=bool(item.get("invert_direction", False)),
            )
        )
    return lines


class VehicleCounter:
    """
    Directional vehicle counter using a virtual tripwire line.
    """

    def __init__(
        self,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        class_names: Optional[dict[int, str]] = None,
    ):
        self.line_start = line_start
        self.line_end = line_end
        self.class_names = class_names or {
            0: "car",
            1: "truck",
            2: "bus",
            3: "pedestrian",
            4: "cyclist",
        }

        # Set to prevent counting the same vehicle multiple times
        self.counted_ids: set[int] = set()

        # Dictionary storing counts by direction and category
        self.counts = {
            "incoming": {name: 0 for name in self.class_names.values()},
            "outgoing": {name: 0 for name in self.class_names.values()},
        }

    def update(self, tracks: list[Track]) -> dict:
        """
        Checks active tracks against the tripwire line and updates counts.

        Returns:
            dict: Summary with {"incoming": int, "outgoing": int, "total": int, "details": dict}
        """
        for track in tracks:
            if (
                track.track_id in self.counted_ids
                or track.state != "Tracked"
                or len(track.history) < 2
            ):
                continue

            prev_pt = track.history[-2]
            curr_pt = track.history[-1]

            if do_segments_intersect(prev_pt, curr_pt, self.line_start, self.line_end):
                self.counted_ids.add(track.track_id)
                direction = "incoming" if curr_pt[1] > prev_pt[1] else "outgoing"
                class_name = self.class_names.get(track.class_id, "car")
                if class_name in self.counts[direction]:
                    self.counts[direction][class_name] += 1
                else:
                    self.counts[direction][class_name] = 1

        total_in = sum(self.counts["incoming"].values())
        total_out = sum(self.counts["outgoing"].values())
        total = total_in + total_out

        return {
            "incoming": total_in,
            "outgoing": total_out,
            "total": total,
            "details": self.counts,
        }


class MultiLineCounter:
    """
    Phase 3 multi-line, class-specific directional vehicle counter with
    per-line duplicate prevention and structured crossing events.
    """

    def __init__(
        self,
        lines: list[CountingLine],
        class_names: Optional[dict[int, str]] = None,
    ) -> None:
        if not lines:
            raise ValueError("MultiLineCounter requires at least one CountingLine.")

        self.lines = lines
        # Expose primary line coordinates for backward-compatible HUD rendering
        self.line_start = lines[0].line_start
        self.line_end = lines[0].line_end
        self.class_names = class_names or {
            0: "car",
            1: "truck",
            2: "bus",
            3: "pedestrian",
            4: "cyclist",
        }

        # Duplicate guard: track_id is stored PER LINE name so crossing Line A
        # does not block counting the same vehicle when it later crosses Line B.
        self.counted_ids: dict[str, set[int]] = {line.name: set() for line in lines}
        self.line_counts: dict[str, dict[str, dict[str, int]]] = {
            line.name: {
                "incoming": {name: 0 for name in self.class_names.values()},
                "outgoing": {name: 0 for name in self.class_names.values()},
            }
            for line in lines
        }

    @classmethod
    def from_yaml(
        cls,
        config_path: Union[str, Path],
        frame_width: int,
        frame_height: int,
        class_names: Optional[dict[int, str]] = None,
    ) -> "MultiLineCounter":
        """Constructs a `MultiLineCounter` from `configs/counting_config.yaml`."""
        lines = load_counting_lines_from_yaml(config_path, frame_width, frame_height)
        return cls(lines=lines, class_names=class_names)

    def update(self, tracks: list[Track]) -> dict[str, Any]:
        """
        Evaluates all active tracks against every configured counting line.

        Returns:
            dict containing aggregate `incoming`, `outgoing`, `total`, `details`,
            plus `by_line` breakdown and `new_events` for this frame.
        """
        new_events: list[dict[str, Any]] = []

        # TODO (Task 10B): Implement multi-line directional counting with per-line deduplication.
        # For each `line` in `self.lines`:
        #   For each `track` in `tracks`:
        #     1. Skip if `track.track_id in self.counted_ids[line.name]`
        #        or `track.state != "Tracked"` or `len(track.history) < 2`.
        #     2. Take `prev_pt = track.history[-2]` and `curr_pt = track.history[-1]`.
        #     3. Check `do_segments_intersect(prev_pt, curr_pt, line.line_start, line.line_end)`.
        #     4. When True:
        #        - Add `track.track_id` to `self.counted_ids[line.name]`.
        #        - Compute `direction = classify_crossing_direction(prev_pt, curr_pt, line.line_start, line.line_end, line.invert_direction)`.
        #        - Resolve `class_name = self.class_names.get(track.class_id, "car")`.
        #        - Increment `self.line_counts[line.name][direction][class_name]` (init to 1 if missing).
        #        - Append a crossing event dict to `new_events`:
        #          {"line_name": line.name, "track_id": track.track_id, "class_id": track.class_id,
        #           "class_name": class_name, "direction": direction, "position": curr_pt}
        #
        # After updating all lines, aggregate:
        # - `by_line`: `{line.name: {"incoming": sum_in, "outgoing": sum_out, "total": sum_in + sum_out, "details": counts}}`
        # - Aggregate `total_in`, `total_out`, `total`, and `aggregated_details = {"incoming": {...}, "outgoing": {...}}` across all lines.
        # Return {"incoming": total_in, "outgoing": total_out, "total": total, "details": aggregated_details, "by_line": by_line, "new_events": new_events}.
        for line in self.lines:
            for track in tracks:
                if (
                    track.track_id in self.counted_ids[line.name]
                    or track.state != "Tracked"
                    or len(track.history) < 2
                ):
                    continue

                prev_pt = track.history[-2]
                curr_pt = track.history[-1]

                if do_segments_intersect(
                    prev_pt, curr_pt, line.line_start, line.line_end
                ):
                    self.counted_ids[line.name].add(track.track_id)
                    direction = classify_crossing_direction(
                        prev_pt, curr_pt, line.line_start, line.line_end, line.invert_direction
                    )
                    class_name = self.class_names.get(track.class_id, "car")
                    if class_name in self.line_counts[line.name][direction]:
                        self.line_counts[line.name][direction][class_name] += 1
                    else:
                        self.line_counts[line.name][direction][class_name] = 1

                    new_events.append(
                        {
                            "line_name": line.name,
                            "track_id": track.track_id,
                            "class_id": track.class_id,
                            "class_name": class_name,
                            "direction": direction,
                            "position": curr_pt,
                        }
                    )

        by_line = {}
        total_in = 0
        total_out = 0
        aggregated_details = {"incoming": {}, "outgoing": {}}

        for line in self.lines:
            line_in = sum(self.line_counts[line.name]["incoming"].values())
            line_out = sum(self.line_counts[line.name]["outgoing"].values())
            line_total = line_in + line_out

            by_line[line.name] = {
                "incoming": line_in,
                "outgoing": line_out,
                "total": line_total,
                "details": self.line_counts[line.name],
            }

            total_in += line_in
            total_out += line_out

            # Aggregate details
            for direction in ["incoming", "outgoing"]:
                for class_name, count in self.line_counts[line.name][direction].items():
                    aggregated_details[direction][class_name] = (
                        aggregated_details[direction].get(class_name, 0) + count
                    )

        total = total_in + total_out

        return {
            "incoming": total_in,
            "outgoing": total_out,
            "total": total,
            "details": aggregated_details,
            "by_line": by_line,
            "new_events": new_events,
        }
