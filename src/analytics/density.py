"""
VisionTrack - Spatial Traffic Density Heatmap Generator (Phase 3)
=================================================================
Accumulates tracked vehicle occupancy across frames into a spatial density field,
renders OpenCV COLORMAP_JET overlays, and detects road congestion hotspots.
"""

from pathlib import Path
from typing import Any, Optional, Union
import cv2
import numpy as np

from src.tracking.tracker import Track


class DensityHeatmap:
    """Computes spatial vehicle density heatmaps and congestion indicators."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        grid_rows: int = 12,
        grid_cols: int = 16,
        decay: float = 1.0,
        congestion_track_threshold: int = 12,
    ) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive integers.")
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.decay = decay
        self.congestion_track_threshold = congestion_track_threshold

        # High-resolution pixel accumulator
        self.heatmap = np.zeros((frame_height, frame_width), dtype=np.float32)
        self.frames_recorded = 0
        self.active_track_history: list[int] = []

    def update(self, tracks: list[Track]) -> None:
        """
        Updates the spatial density accumulator from active ("Tracked") tracks.
        """
        # TODO (Task 11A - Part 1): Accumulate vehicle presence into `self.heatmap`.
        # 1. If `self.decay < 1.0`, decay existing map: `self.heatmap *= self.decay`.
        # 2. Filter active tracks: `active = [t for t in tracks if t.state == "Tracked"]`.
        # 3. Increment `self.frames_recorded += 1` and append `len(active)` to `self.active_track_history`.
        # 4. For each track `t` in `active`:
        #    - Unpack `x1, y1, x2, y2 = t.bbox` and clamp ints to valid frame bounds:
        #      `x1_i = max(0, min(self.frame_width - 1, int(round(x1))))`
        #      `y1_i = max(0, min(self.frame_height - 1, int(round(y1))))`
        #      `x2_i = max(0, min(self.frame_width, int(round(x2))))`
        #      `y2_i = max(0, min(self.frame_height, int(round(y2))))`
        #    - If `x2_i > x1_i and y2_i > y1_i`: add `1.0` to `self.heatmap[y1_i:y2_i, x1_i:x2_i]`.
        if self.decay < 1.0:
            self.heatmap *= self.decay
        active = [t for t in tracks if t.state == "Tracked"]
        self.frames_recorded += 1
        self.active_track_history.append(len(active))
        for t in active:
            x1, y1, x2, y2 = t.bbox
            x1_i = max(0, min(self.frame_width - 1, int(round(x1))))
            y1_i = max(0, min(self.frame_height - 1, int(round(y1))))
            x2_i = max(0, min(self.frame_width, int(round(x2))))
            y2_i = max(0, min(self.frame_height, int(round(y2))))
            if x2_i > x1_i and y2_i > y1_i:
                self.heatmap[y1_i:y2_i, x1_i:x2_i] += 1.0

    def get_grid_density(self) -> np.ndarray:
        """Downsamples `self.heatmap` into a `(grid_rows, grid_cols)` mean-density matrix."""
        return cv2.resize(
            self.heatmap,
            (self.grid_cols, self.grid_rows),
            interpolation=cv2.INTER_AREA,
        )

    def render_overlay(self, frame_bgr: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        """
        Blends a Gaussian-smoothed COLORMAP_JET heatmap over `frame_bgr`, leaving
        zero-density pixels untouched so unvisited background remains clear.
        """
        # TODO (Task 11A - Part 2): Render smooth heatmap overlay onto `frame_bgr`.
        # 1. Copy `canvas = frame_bgr.copy()`. If `float(self.heatmap.max()) <= 0.0`, return `canvas`.
        # 2. Smooth `blurred = cv2.GaussianBlur(self.heatmap, (0, 0), sigmaX=15, sigmaY=15)`
        #    (normalize to 0..255 uint8: `(blurred / max(float(blurred.max()), 1e-6) * 255.0).astype(np.uint8)`).
        # 3. Apply colormap: `colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)`.
        # 4. Build foreground mask `mask = norm_u8 > 5` so near-zero background is not tinted blue.
        # 5. Blend only masked pixels:
        #    `blended = cv2.addWeighted(canvas, 1.0 - alpha, colored, alpha, 0)`
        #    `canvas[mask] = blended[mask]`
        # 6. Return `canvas`.
        canvas = frame_bgr.copy()
        if float(self.heatmap.max()) <= 0.0:
            return canvas
        blurred = cv2.GaussianBlur(self.heatmap, (0, 0), sigmaX=15, sigmaY=15)
        norm_u8 = (blurred / max(float(blurred.max()), 1e-6) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
        mask = norm_u8 > 5
        blended = cv2.addWeighted(canvas, 1.0 - alpha, colored, alpha, 0)
        canvas[mask] = blended[mask]
        return canvas


    def save_overlay(
        self, output_path: Union[str, Path], background_frame: Optional[np.ndarray] = None
    ) -> Path:
        """Saves rendered heatmap image (standalone or overlaid on a video frame)."""
        base = (
            background_frame
            if background_frame is not None
            else np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        )
        overlay = self.render_overlay(base, alpha=0.75 if background_frame is None else 0.45)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), overlay)
        return out

    def get_summary(self) -> dict[str, Any]:
        """Returns structured spatial density and congestion metrics."""
        grid = self.get_grid_density()
        max_tracks = max(self.active_track_history) if self.active_track_history else 0
        avg_tracks = (
            float(sum(self.active_track_history) / len(self.active_track_history))
            if self.active_track_history
            else 0.0
        )

        if max_tracks >= self.congestion_track_threshold:
            congestion_level = "high"
        elif max_tracks >= max(1, self.congestion_track_threshold // 2):
            congestion_level = "medium"
        else:
            congestion_level = "low"

        hotspot_idx = np.unravel_index(int(np.argmax(grid)), grid.shape)
        return {
            "frames_recorded": self.frames_recorded,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "peak_density": round(float(self.heatmap.max()), 3),
            "mean_density": round(float(self.heatmap.mean()), 3),
            "hotspot_cell": [int(hotspot_idx[0]), int(hotspot_idx[1])],
            "max_active_tracks": max_tracks,
            "avg_active_tracks": round(avg_tracks, 2),
            "congestion_level": congestion_level,
            "grid_density": [[round(float(v), 2) for v in row] for row in grid],
        }
