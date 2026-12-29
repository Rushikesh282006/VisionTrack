"""Integration tests for Phase 4 async job, analytics, and WebSocket routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.app import app
from src.api.routes.jobs import get_job_manager
from src.database.connection import get_db
from src.database.models import Base
from src.detection import Detection, DetectionResult
from src.workers.job_manager import JobManager
from src.workers.video_worker import process_video_job


class _FakeQueue:
    """In-memory RQ queue stub recording enqueued jobs without Redis."""

    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []

    def enqueue(self, func, *args, **kwargs):
        job_id = kwargs.get("job_id") or (args[0] if args else "unknown")
        self.enqueued.append({"func": func, "args": args, "kwargs": kwargs, "id": job_id})

        class _StubRQJob:
            def __init__(self, jid: str) -> None:
                self.id = jid

        return _StubRQJob(str(job_id))


class _FakeRedis:
    """Minimal Redis stub supporting publish, get, setex, and ping."""

    def __init__(self) -> None:
        self.published: list[tuple[str, str]] = []
        self.store: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        return 1

    def setex(self, key: str, _ttl: int, value: str) -> bool:
        self.store[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.store.get(key)


class _DummyDetector:
    """Detects the moving green rectangle so tracker & counter cross the tripwire."""

    def __init__(self) -> None:
        self.model_path = "dummy.pt"
        self.class_names = {0: "Car"}

    def predict(
        self,
        image_source: np.ndarray,
        imgsz: int = 640,
        return_annotated: bool = False,
        conf_threshold: float | None = None,
    ) -> DetectionResult:
        _ = (imgsz, return_annotated, conf_threshold)
        ys, xs = np.where(image_source[:, :, 1] > 128)
        detections = []
        if len(xs) > 0:
            detections.append(
                Detection(
                    box=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    confidence=0.92,
                    class_id=0,
                    class_name="Car",
                )
            )
        return DetectionResult(
            detections=detections,
            inference_time_ms=1.0,
            orig_shape=(int(image_source.shape[0]), int(image_source.shape[1])),
            annotated_image=None,
        )


def _make_synthetic_mp4_bytes(num_frames: int = 8, width: int = 240, height: int = 180) -> bytes:
    """Create a valid in-memory MP4 video clip with a downward-moving box."""
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, 10.0, (width, height))
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            y_pos = 15 + i * 16
            cv2.rectangle(frame, (80, y_pos), (140, y_pos + 36), (0, 255, 0), -1)
            writer.write(frame)
        writer.release()
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


class TestPhase4JobsAndAnalyticsAPI(unittest.TestCase):
    """End-to-end API tests for Phase 4 endpoints with isolated SQLite + stubs."""

    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, autocommit=False, future=True
        )
        self.fake_queue = _FakeQueue()
        self.fake_redis = _FakeRedis()
        self.created_job_ids: list[str] = []

        def _override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        def _override_get_job_manager():
            db = self.SessionLocal()
            try:
                yield JobManager(
                    db=db,
                    queue=self.fake_queue,
                    redis_conn=self.fake_redis,
                )
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_job_manager] = _override_get_job_manager
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

        for jid in self.created_job_ids:
            for p in Path("outputs/jobs/inputs").glob(f"{jid}*"):
                p.unlink(missing_ok=True)
            for p in Path("outputs/jobs/results").glob(f"{jid}*"):
                p.unlink(missing_ok=True)

        for folder in (
            Path("outputs/jobs/inputs"),
            Path("outputs/jobs/results"),
            Path("outputs/jobs"),
        ):
            if folder.exists() and not any(folder.iterdir()):
                folder.rmdir()

    def test_submit_validation_errors(self) -> None:
        empty_resp = self.client.post(
            "/jobs/video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        self.assertEqual(empty_resp.status_code, 400)

        bad_ext_resp = self.client.post(
            "/jobs/video",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_ext_resp.status_code, 400)

    def test_job_lifecycle_worker_results_and_analytics(self) -> None:
        mp4_bytes = _make_synthetic_mp4_bytes(num_frames=8)
        submit_resp = self.client.post(
            "/jobs/video",
            files={"file": ("traffic_clip.mp4", mp4_bytes, "video/mp4")},
            data={"tripwire_ratio": "0.55", "conf_threshold": "0.35", "max_frames": "8"},
        )
        self.assertEqual(submit_resp.status_code, 202, submit_resp.text)
        job_data = submit_resp.json()
        job_id = job_data["job_id"]
        self.created_job_ids.append(job_id)
        self.assertEqual(job_data["status"], "queued")
        self.assertEqual(len(self.fake_queue.enqueued), 1)

        # Status check (200) + missing job (404)
        status_resp = self.client.get(f"/jobs/{job_id}")
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json()["job_id"], job_id)
        self.assertEqual(self.client.get("/jobs/nonexistent-id").status_code, 404)

        # Results before completion -> 409 Conflict
        pending_res = self.client.get(f"/jobs/{job_id}/results")
        self.assertEqual(pending_res.status_code, 409)

        # Execute worker synchronously against isolated SQLite engine + DummyDetector
        process_video_job(
            job_id=job_id,
            engine=self.engine,
            redis_conn=self.fake_redis,
            detector=_DummyDetector(),
        )

        # Results after completion -> 200 OK
        done_res = self.client.get(f"/jobs/{job_id}/results")
        self.assertEqual(done_res.status_code, 200, done_res.text)
        payload = done_res.json()
        self.assertEqual(payload["status"], "completed")
        self.assertIsNotNone(payload["output_path"])
        self.assertTrue(Path(payload["output_path"]).exists())
        self.assertEqual(payload["frames_processed"], 8)
        self.assertGreaterEqual(payload["total_count"], 1)

        # Media & benchmark routes added for React frontend
        video_dl = self.client.get(f"/jobs/{job_id}/media/video")
        self.assertEqual(video_dl.status_code, 200)
        self.assertEqual(video_dl.headers["content-type"], "video/mp4")

        heatmap_dl = self.client.get(f"/jobs/{job_id}/media/heatmap")
        self.assertEqual(heatmap_dl.status_code, 200)
        self.assertEqual(heatmap_dl.headers["content-type"], "image/png")

        stream_resp = self.client.get(f"/jobs/{job_id}/media/stream")
        self.assertEqual(stream_resp.status_code, 200)
        self.assertIn("multipart/x-mixed-replace", stream_resp.headers["content-type"])

        bench_resp = self.client.get("/analytics/benchmarks")
        self.assertEqual(bench_resp.status_code, 200)
        self.assertIn("deployment_benchmark", bench_resp.json())

        # Analytics summary & trends
        summary_resp = self.client.get("/analytics/summary")
        self.assertEqual(summary_resp.status_code, 200, summary_resp.text)
        summary = summary_resp.json()
        self.assertEqual(summary["total_jobs"], 1)
        self.assertEqual(summary["completed_jobs"], 1)
        self.assertGreaterEqual(summary["total_vehicles"], 1)

        trends_resp = self.client.get("/analytics/trends?limit=5")
        self.assertEqual(trends_resp.status_code, 200, trends_resp.text)
        trends = trends_resp.json()
        self.assertEqual(len(trends["items"]), 1)
        self.assertEqual(trends["items"][0]["job_id"], job_id)

        # WebSocket snapshot on terminal completed job closes cleanly
        with self.client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["job_id"], job_id)
            self.assertEqual(msg["status"], "completed")

    def test_cancel_job_and_missing_websocket(self) -> None:
        mp4_bytes = _make_synthetic_mp4_bytes(num_frames=3)
        submit_resp = self.client.post(
            "/jobs/video",
            files={"file": ("cancel_me.mp4", mp4_bytes, "video/mp4")},
        )
        self.assertEqual(submit_resp.status_code, 202)
        job_id = submit_resp.json()["job_id"]
        self.created_job_ids.append(job_id)

        cancel_resp = self.client.delete(f"/jobs/{job_id}")
        self.assertEqual(cancel_resp.status_code, 200, cancel_resp.text)
        self.assertEqual(cancel_resp.json()["status"], "cancelled")

        self.assertEqual(self.client.delete("/jobs/does-not-exist").status_code, 404)

        with self.client.websocket_connect("/ws/jobs/does-not-exist") as ws:
            msg = ws.receive_json()
            self.assertIn("error", msg)


if __name__ == "__main__":
    unittest.main()
