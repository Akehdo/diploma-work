"""Database engine and session handling."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def init_engine(url: str) -> Engine:
    global _engine, _SessionLocal
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    # Schema migrations (Alembic) come later; for now tables are created on start.
    from . import models  # noqa: F401  (registers tables)

    Base.metadata.create_all(_engine)
    return _engine


def session_factory() -> sessionmaker[Session]:
    """Sessions outside of a request, e.g. in the analysis worker."""
    if _SessionLocal is None:
        raise RuntimeError("Database is not initialised")
    return _SessionLocal


def get_db() -> Iterator[Session]:
    if _SessionLocal is None:
        raise RuntimeError("Database is not initialised")
    with _SessionLocal() as session:
        yield session
