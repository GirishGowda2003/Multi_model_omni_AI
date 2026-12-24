from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.models import Base


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        if ":memory:" in url or url.rstrip("/") == "sqlite://":
            engine = create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        else:
            path = url.split("///", 1)[-1]
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _fk(dbapi_conn, _):  # SQLite ignores FKs unless asked
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        return engine
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=10)


def _ensure_columns(engine: Engine) -> None:
    """Safely add newly introduced columns on existing databases without data loss."""
    insp = inspect(engine)
    if "conversations" not in insp.get_table_names():
        return
    cols = {c["name"] for c in insp.get_columns("conversations")}
    bool_default = "0" if engine.dialect.name == "sqlite" else "FALSE"
    additions = {
        "topic": "VARCHAR(120)",
        "summary": "TEXT",
        "pinned": f"BOOLEAN DEFAULT {bool_default}",
    }
    with engine.begin() as conn:
        for name, ddl in additions.items():
            if name not in cols:
                conn.execute(text(f"ALTER TABLE conversations ADD COLUMN {name} {ddl}"))


def init_db(engine: Engine) -> sessionmaker:
    Base.metadata.create_all(engine)
    _ensure_columns(engine)
    return sessionmaker(engine, expire_on_commit=False)
