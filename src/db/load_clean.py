"""Clean ``raw_patients`` into ``clean_patients`` and write the audit trail.

Steps performed by ``python -m src.db.load_clean``:

1. read the raw table as text,
2. apply the rules in ``src.cleaning``,
3. upsert the result into ``clean_patients`` (keyed on ``raw_id``),
4. export ``data/processed/clean_patients.csv`` for anyone without Postgres,
5. write ``reports/cleaning_log.md`` and ``cleaning_log.json``.

Use ``--verify`` to print the stored counts without writing anything.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src import config
from src.cleaning import FEATURES, CleaningLog, run_cleaning
from src.config import (
    BINARY_TARGET_COLUMN,
    RAW_COLUMNS,
    SOURCE_SITE_COLUMN,
)
from src.db.models import CleanPatient, RawPatient
from src.db.session import SessionLocal, init_db

CSV_NAME = "clean_patients.csv"
LOG_MD_NAME = "cleaning_log.md"
LOG_JSON_NAME = "cleaning_log.json"


class CleanLoadError(RuntimeError):
    """Raised when cleaning cannot produce a usable dataset."""


@dataclass(frozen=True)
class WriteResult:
    """Outcome of writing the cleaned frame to the database."""

    rows: int
    inserted: int
    updated: int
    pruned: int

    def describe(self) -> str:
        return (
            f"clean_patients: rows={self.rows} inserted={self.inserted} "
            f"updated={self.updated} pruned={self.pruned}"
        )


def fetch_raw_frame(session: Session) -> pd.DataFrame:
    """Read ``raw_patients`` as an all-text frame, ordered by site and line."""
    columns = [
        RawPatient.id.label("raw_id"),
        RawPatient.source_site,
        RawPatient.raw_row_num,
        *[getattr(RawPatient, column) for column in RAW_COLUMNS],
    ]
    rows = session.execute(
        select(*columns).order_by(RawPatient.source_site, RawPatient.raw_row_num)
    ).all()
    if not rows:
        raise CleanLoadError("raw_patients is empty; run `make load` first")
    return pd.DataFrame(rows, columns=["raw_id", SOURCE_SITE_COLUMN, "raw_row_num", *RAW_COLUMNS])


def frame_to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a frame to plain Python dicts, turning NA into ``None``."""
    records: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False, name=None):
        record: dict[str, Any] = {}
        for column, value in zip(frame.columns, row, strict=True):
            if value is None or pd.isna(value):
                record[column] = None
            elif hasattr(value, "item"):
                record[column] = value.item()
            else:
                record[column] = value
        records.append(record)
    return records


def write_clean(session: Session, cleaned: pd.DataFrame) -> WriteResult:
    """Upsert the cleaned frame on ``raw_id`` and prune rows that vanished."""
    records = frame_to_records(cleaned)
    raw_ids = [record["raw_id"] for record in records]

    existing = set(session.scalars(select(CleanPatient.raw_id)).all())
    inserted = sum(1 for raw_id in raw_ids if raw_id not in existing)
    updated = len(raw_ids) - inserted

    statement = insert(CleanPatient).values(records)
    update_columns = {
        column: statement.excluded[column] for column in cleaned.columns if column != "raw_id"
    }
    session.execute(statement.on_conflict_do_update(index_elements=["raw_id"], set_=update_columns))

    pruned = 0
    if existing - set(raw_ids):
        result = session.execute(delete(CleanPatient).where(CleanPatient.raw_id.notin_(raw_ids)))
        pruned = result.rowcount or 0

    return WriteResult(rows=len(records), inserted=inserted, updated=updated, pruned=pruned)


def export_csv(cleaned: pd.DataFrame) -> str:
    """Write the portable CSV export used when Postgres is unavailable."""
    config.ensure_directories()
    path = config.PROCESSED_DIR / CSV_NAME
    cleaned.to_csv(path, index=False)
    return str(path)


def write_reports(cleaned: pd.DataFrame, log: CleaningLog) -> tuple[str, str]:
    """Write the human-readable and machine-readable cleaning logs."""
    config.ensure_directories()
    markdown_path = config.REPORTS_DIR / LOG_MD_NAME
    json_path = config.REPORTS_DIR / LOG_JSON_NAME

    markdown_path.write_text(log.to_markdown(), encoding="utf-8")
    json_path.write_text(json.dumps(log.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")
    return str(markdown_path), str(json_path)


def verify() -> bool:
    """Print stored counts, target split, missingness and FK integrity."""
    with SessionLocal() as session:
        total = session.scalar(select(func.count()).select_from(CleanPatient)) or 0
        disease = (
            session.scalar(
                select(func.count()).select_from(CleanPatient).where(CleanPatient.target == 1)
            )
            or 0
        )
        duplicates = (
            session.scalar(
                select(func.count()).select_from(CleanPatient).where(CleanPatient.is_duplicate)
            )
            or 0
        )
        orphans = (
            session.scalar(
                select(func.count())
                .select_from(CleanPatient)
                .outerjoin(RawPatient, RawPatient.id == CleanPatient.raw_id)
                .where(RawPatient.id.is_(None))
            )
            or 0
        )
        missing = {
            column: session.scalar(
                select(func.count())
                .select_from(CleanPatient)
                .where(getattr(CleanPatient, column).is_(None))
            )
            or 0
            for column in FEATURES
        }

        print(f"rows            {total}")
        print(f"target 1 / 0    {disease} / {total - disease}")
        print(f"is_duplicate    {duplicates}")
        print(f"orphaned rows   {orphans}")
        print("\nmissing values after cleaning")
        for column, count in missing.items():
            print(f"  {column:<9} {count:>4}")

        return total > 0 and orphans == 0 and 0 < disease < total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="only report stored counts")
    args = parser.parse_args(argv)

    if args.verify:
        return 0 if verify() else 1

    init_db()
    with SessionLocal() as session:
        raw = fetch_raw_frame(session)
        cleaned, log = run_cleaning(raw)

        if cleaned[BINARY_TARGET_COLUMN].nunique() < 2:
            raise CleanLoadError("Cleaned data has only one target class")

        result = write_clean(session, cleaned)
        session.commit()

    csv_path = export_csv(cleaned)
    markdown_path, json_path = write_reports(cleaned, log)

    print(result.describe())
    print(f"exported  {csv_path}")
    print(f"log       {markdown_path}")
    print(f"log       {json_path}")
    print(f"log entries: {len(log.entries)}")
    print()
    return 0 if verify() else 1


if __name__ == "__main__":
    raise SystemExit(main())
