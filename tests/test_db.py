"""Tests for the database layer that need a running PostgreSQL instance."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.db.session import init_db
from tests.conftest import requires_db


@requires_db
def test_init_db_creates_every_table(db_session: Session) -> None:
    init_db()
    rows = db_session.execute(
        text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        )
    ).scalars()
    assert set(rows) == {"clean_patients", "model_runs", "predictions", "raw_patients"}


@requires_db
def test_raw_patient_columns_are_varchar_in_postgres(db_session: Session) -> None:
    rows = db_session.execute(
        text(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = 'raw_patients' AND column_name <> 'raw_row_num'"
        )
    ).all()
    for column_name, data_type in rows:
        assert data_type in {
            "character varying",
            "integer",
            "timestamp with time zone",
        }, f"{column_name} is {data_type}"
