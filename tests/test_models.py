"""Tests for the ORM schema.

These assert the design decisions that the rest of the project relies on:
raw data is stored as text, the raw key is unique per site and row, and the
cleaned target is required.
"""

from __future__ import annotations

from sqlalchemy import Boolean, String, UniqueConstraint

import src.config as config
from src.db.models import Base, CleanPatient, ModelRun, Prediction, RawPatient


def test_all_four_tables_are_registered() -> None:
    assert set(Base.metadata.tables) == {
        "raw_patients",
        "clean_patients",
        "model_runs",
        "predictions",
    }


def test_raw_patient_columns_are_all_text() -> None:
    table = RawPatient.__table__
    for column in config.RAW_COLUMNS:
        assert column in table.c, f"missing raw column: {column}"
    for column in (*config.RAW_COLUMNS, "source_site", "raw_row_num"):
        type_ = table.c[column].type
        is_text = isinstance(type_, String)
        is_int = column == "raw_row_num" and not isinstance(type_, String)
        assert is_text or is_int, f"raw column {column} must not be coerced ({type_!r})"


def test_raw_rows_are_unique_per_site_and_line_number() -> None:
    constraints = [c for c in RawPatient.__table__.constraints if isinstance(c, UniqueConstraint)]
    assert len(constraints) == 1
    assert [col.name for col in constraints[0].columns] == ["source_site", "raw_row_num"]


def test_clean_patient_links_to_raw_and_requires_a_target() -> None:
    table = CleanPatient.__table__
    assert table.c.target.nullable is False
    assert table.c.raw_id.unique is True
    fks = list(table.c.raw_id.foreign_keys)
    assert len(fks) == 1
    assert fks[0].column.table.name == "raw_patients"


def test_clean_patient_flags_duplicates_without_deleting_them() -> None:
    column = CleanPatient.__table__.c.is_duplicate
    assert column.nullable is False
    assert isinstance(column.type, Boolean)


def test_prediction_links_to_model_run() -> None:
    table = Prediction.__table__
    fks = list(table.c.model_run_id.foreign_keys)
    assert len(fks) == 1
    assert fks[0].column.table.name == "model_runs"
    assert ModelRun.__tablename__ == "model_runs"
