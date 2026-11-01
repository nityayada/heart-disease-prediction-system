"""Shared pytest fixtures.

Database-dependent tests are skipped automatically when PostgreSQL is not
reachable, so the suite stays useful on a machine without Docker running.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from src.db.session import SessionLocal, is_available

requires_db = pytest.mark.skipif(
    not is_available(),
    reason="PostgreSQL is not reachable; run `make db` first",
)


@pytest.fixture
def db_session() -> Iterator[Session]:
    """Provide a transaction-scoped session that is rolled back afterwards."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
