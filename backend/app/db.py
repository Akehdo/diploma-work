"""Database engine and session handling."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, inspect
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
    add_missing_columns(_engine)
    return _engine


def add_missing_columns(engine: Engine) -> list[str]:
    """Add columns that were added to a model after its table was created.

    Until Alembic, this covers the one kind of schema change made so far: new
    columns with a constant string default. Anything else must fail loudly.
    """
    inspector = inspect(engine)
    added = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                default = column.server_default.arg if column.server_default is not None else None
                if not isinstance(default, str):
                    raise RuntimeError(f"Cannot add {table.name}.{column.name} automatically: no string server default")
                literal = default.replace("'", "''")
                conn.exec_driver_sql(
                    f"ALTER TABLE {table.name} ADD COLUMN {column.name} "
                    f"{column.type.compile(engine.dialect)} NOT NULL DEFAULT '{literal}'"
                )
                added.append(f"{table.name}.{column.name}")
    return added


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
