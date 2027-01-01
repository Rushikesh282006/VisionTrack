"""Targeted tests verifying P0 security and reliability audit fixes."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.app import app
from src.api.routes.jobs import get_job_manager
from src.api.security import get_cors_allowed_origins
from src.database.connection import get_db
from src.database.models import Base, VideoJob
from src.workers.job_manager import JobManager


class _FailingQueue:
    """Stub queue that raises on enqueue to test rollback & cleanup."""

    def enqueue(self, *_args, **_kwargs):
        raise ConnectionError("Redis unreachable")


class TestP0SecurityAndReliabilityFixes(unittest.TestCase):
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

        def _override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def test_submit_returns_503_when_queue_is_none(self) -> None:
        def _override_none_queue():
            db = self.SessionLocal()
            try:
                yield JobManager(db=db, queue=None, redis_conn=None)
            finally:
                db.close()

        app.dependency_overrides[get_job_manager] = _override_none_queue
        resp = self.client.post(
            "/jobs/video",
            files={"file": ("clip.mp4", b"\x00\x01\x02\x03", "video/mp4")},
        )
        self.assertEqual(resp.status_code, 503)

        with self.SessionLocal() as db:
            self.assertEqual(db.query(VideoJob).count(), 0)

    def test_submit_rolls_back_and_returns_503_on_enqueue_error(self) -> None:
        before_files = set(Path("outputs/jobs/inputs").glob("*")) if Path("outputs/jobs/inputs").exists() else set()

        def _override_failing_queue():
            db = self.SessionLocal()
            try:
                yield JobManager(db=db, queue=_FailingQueue(), redis_conn=None)
            finally:
                db.close()

        app.dependency_overrides[get_job_manager] = _override_failing_queue
        resp = self.client.post(
            "/jobs/video",
            files={"file": ("clip.mp4", b"\x00\x01\x02\x03", "video/mp4")},
        )
        self.assertEqual(resp.status_code, 503)

        with self.SessionLocal() as db:
            self.assertEqual(db.query(VideoJob).count(), 0)

        after_files = set(Path("outputs/jobs/inputs").glob("*")) if Path("outputs/jobs/inputs").exists() else set()
        self.assertEqual(before_files, after_files)

    def test_upload_size_limit_returns_413(self) -> None:
        def _override_none_queue():
            db = self.SessionLocal()
            try:
                yield JobManager(db=db, queue=None, redis_conn=None)
            finally:
                db.close()

        app.dependency_overrides[get_job_manager] = _override_none_queue
        with patch.dict(os.environ, {"MAX_VIDEO_UPLOAD_MB": "1"}):
            oversized = b"x" * (1024 * 1024 + 10)
            resp = self.client.post(
                "/jobs/video",
                files={"file": ("big.mp4", oversized, "video/mp4")},
            )
        self.assertEqual(resp.status_code, 413)

    def test_api_key_auth_enforced_when_configured(self) -> None:
        with patch.dict(os.environ, {"VISIONTRACK_API_KEY": "super-secret-test-key"}):
            unauthorized = self.client.get("/analytics/summary")
            self.assertEqual(unauthorized.status_code, 401)

            wrong_key = self.client.get(
                "/analytics/summary", headers={"X-API-Key": "wrong"}
            )
            self.assertEqual(wrong_key.status_code, 401)

            authorized = self.client.get(
                "/analytics/summary", headers={"X-API-Key": "super-secret-test-key"}
            )
            self.assertEqual(authorized.status_code, 200)

            with self.client.websocket_connect("/ws/jobs/missing-id") as ws:
                msg = ws.receive_json()
                self.assertIn("error", msg)

    def test_cors_allowed_origins_env_parsing(self) -> None:
        with patch.dict(
            os.environ,
            {"CORS_ALLOWED_ORIGINS": "https://app.example.com, https://admin.example.com"},
        ):
            origins = get_cors_allowed_origins()
            self.assertEqual(
                origins, ["https://app.example.com", "https://admin.example.com"]
            )
            self.assertNotIn("*", origins)


if __name__ == "__main__":
    unittest.main()
