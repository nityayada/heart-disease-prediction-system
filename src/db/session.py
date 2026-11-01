"""Database engine, session factory and schema bootstrap.

Run ``python -m src.db.session`` to create any missing tables.
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base

_settings = get_settings()

engine: Engine = create_engine(
    _settings.database_url,
    echo=_settings.sql_echo,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    expire_on_commit=False,
)


def get_session() -> Iterator[Session]:
    """Yield a session for dependency injection (FastAPI) or ``with`` blocks."""
    with SessionLocal() as session:
        yield session


def init_db() -> None:
    """Create all tables if they do not exist. Safe to run repeatedly."""
    Base.metadata.create_all(bind=engine)


def drop_db() -> None:
    """Drop all tables. Destructive; intended for local development only."""
    Base.metadata.drop_all(bind=engine)


def is_available() -> bool:
    """Return True when the database is reachable."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001 - any connection failure means "not available"
        return False
    return True


if __name__ == "__main__":
    init_db()
    tables = ", ".join(sorted(Base.metadata.tables))
    print(f"Schema ready on {_settings.database_url}")
    print(f"Tables: {tables}")
