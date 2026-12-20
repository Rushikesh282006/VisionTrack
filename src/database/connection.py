"""
VisionTrack - SQLAlchemy Database Connection & Session Management
=================================================================
Reads `DATABASE_URL` from the environment (defaulting to local SQLite for
lightweight tests when PostgreSQL is not explicitly configured).
"""

import os
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.0 declarative base for VisionTrack ORM models."""


def get_database_url() -> str:
    """Returns configured database connection string from environment variables."""
    return os.getenv("DATABASE_URL", "sqlite:///./visiontrack.db")


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Creates a configured SQLAlchemy Engine for PostgreSQL or SQLite."""
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


_default_engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_default_engine)


def get_session_factory(engine: Optional[Engine] = None) -> sessionmaker[Session]:
    """Returns a bound sessionmaker factory (useful for isolated tests & workers)."""
    target_engine = engine or _default_engine
    return sessionmaker(autocommit=False, autoflush=False, bind=target_engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped DB session and closing it safely."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
