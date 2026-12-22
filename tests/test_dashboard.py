"""Unit tests for Phase 6 dashboard helpers, CSV exports, and UI syntax."""

from __future__ import annotations

import csv
import io
import json
import py_compile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.dashboard_helpers import (
    VisionTrackAPIClient,
    events_to_csv_bytes,
    load_json_artifact,
    trends_to_csv_bytes,
)


class TestDashboardHelpers(unittest.TestCase):
    """Tests for VisionTrack 2.0 dashboard REST client & CSV export utilities."""

    def test_trends_and_events_csv_export(self) -> None:
        trends = [
            {
                "job_id": "job-1",
                "filename": "highway.mp4",
                "completed_at": "2026-12-22T10:00:00+00:00",
                "total_count": 14,
                "incoming_count": 8,
                "outgoing_count": 6,
                "avg_fps": 12.5,
                "class_counts": {"incoming": {"car": 8}, "outgoing": {"bus": 6}},
            }
        ]
        csv_bytes = trends_to_csv_bytes(trends)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["job_id"], "job-1")
        self.assertEqual(rows[0]["total_count"], "14")
        parsed_counts = json.loads(rows[0]["class_counts"])
        self.assertEqual(parsed_counts["incoming"]["car"], 8)

        events_bytes = events_to_csv_bytes(
            [{"event_type": "line_crossing", "timestamp_sec": 1.5, "frame_idx": 15, "details": {"track_id": 3}}]
        )
        ev_rows = list(csv.DictReader(io.StringIO(events_bytes.decode("utf-8"))))
        self.assertEqual(len(ev_rows), 1)
        self.assertEqual(ev_rows[0]["event_type"], "line_crossing")

    def test_submit_video_job_and_error_handling(self) -> None:
        client = VisionTrackAPIClient(base_url="http://localhost:8000")

        class _FakeResp:
            def __init__(self, code: int, body: dict):
                self.status_code = code
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

        with patch("httpx.post", return_value=_FakeResp(202, {"job_id": "abc", "status": "queued"})) as mock_post:
            res = client.submit_video_job(b"mp4bytes", "clip.mp4", tripwire_ratio=0.5, conf_threshold=0.3, max_frames=50)
            self.assertEqual(res["job_id"], "abc")
            self.assertTrue(mock_post.called)

        with patch("httpx.post", return_value=_FakeResp(400, {"detail": "bad file"})):
            with self.assertRaises(RuntimeError):
                client.submit_video_job(b"", "empty.mp4")

    def test_load_json_artifact_and_dashboard_syntax(self) -> None:
        self.assertIsNone(load_json_artifact("outputs/does_not_exist_12345.json"))
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sample.json"
            p.write_text('{"ok": true}', encoding="utf-8")
            self.assertEqual(load_json_artifact(p), {"ok": True})

        py_compile.compile("dashboard.py", doraise=True)


if __name__ == "__main__":
    unittest.main()
