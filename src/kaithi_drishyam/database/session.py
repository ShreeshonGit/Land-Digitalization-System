"""Database session and connection engine management."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from kaithi_drishyam.config import settings
from kaithi_drishyam.database.models import Base

_engine: Engine | None = None
_SessionFactory: sessionmaker | None = None


def get_database_url() -> str:
    """Resolve database URL with fallback handling."""
    db_url = os.getenv("KAITHI_DATABASE_URL", settings.database_url)
    if db_url.startswith("sqlite"):
        # Make sure target directory exists
        if "///" in db_url:
            db_path_str = db_url.split("///")[-1]
            if db_path_str and db_path_str != ":memory:":
                db_path = Path(db_path_str)
                if not db_path.is_absolute():
                    db_path = settings.base_dir / db_path
                db_path.parent.mkdir(parents=True, exist_ok=True)
                return f"sqlite:///{db_path.as_posix()}"
    return db_url


def get_engine() -> Engine:
    """Get or create singleton SQLAlchemy Engine."""
    global _engine
    if _engine is None:
        url = get_database_url()
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}

        _engine = create_engine(
            url,
            echo=settings.db_echo,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
    return _engine


def get_session_factory() -> sessionmaker:
    """Get or create sessionmaker factory."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return _SessionFactory


def init_db(engine: Engine | None = None) -> None:
    """Initialize database schema tables."""
    eng = engine or get_engine()
    Base.metadata.create_all(bind=eng)


@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """Context manager for obtaining database session."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for obtaining database session."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
