"""Load the four raw UCI files into ``raw_patients``.

The loader is deliberately dumb: every field is inserted as text, exactly as it
appears in the file (``?`` placeholders, ``63.0`` vs ``28`` formatting
included). Interpretation belongs to the cleaning stage.

The load is idempotent. Rows are keyed by ``(source_site, raw_row_num)``, so
re-running updates the existing records instead of duplicating them, and rows
that no longer exist in a shrunken file are pruned.

Usage::

    python -m src.db.load_raw            # load all four files
    python -m src.db.load_raw --verify   # only report row counts per site
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.config import (
    EXPECTED_ROW_COUNTS,
    RAW_COLUMNS,
    RAW_DIR,
    RAW_ROW_NUM_COLUMN,
    SITE_FILES,
    SOURCE_SITE_COLUMN,
    ensure_directories,
)
from src.db.models import RawPatient
from src.db.session import SessionLocal, init_db


class LoadError(RuntimeError):
    """Raised when a raw file cannot be loaded."""


def _validate_field_counts(path: Path) -> None:
    """Reject files with malformed records before pandas can pad or drop them.

    ``read_csv`` silently fills short rows with empty strings, which would turn
    a truncated record into a plausible-looking one. Counting fields first keeps
    that decision explicit.
    """
    bad: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            count = len(line.split(","))
            if count != len(RAW_COLUMNS):
                bad.append((line_number, count))

    if bad:
        preview = ", ".join(f"line {line} has {count}" for line, count in bad[:5])
        more = "" if len(bad) <= 5 else f" (+{len(bad) - 5} more)"
        raise LoadError(f"{path.name} has malformed records: {preview}{more}")


@dataclass(frozen=True)
class LoadResult:
    """What happened to one site during a load."""

    site: str
    rows_read: int
    inserted: int
    updated: int
    pruned: int

    def describe(self) -> str:
        return (
            f"{self.site:<12} read={self.rows_read:<4} inserted={self.inserted:<4} "
            f"updated={self.updated:<4} pruned={self.pruned}"
        )


def read_site_frame(site: str, path: Path) -> pd.DataFrame:
    """Read one raw file as strings, adding the site label and line number.

    ``dtype=str`` together with ``na_filter=False`` keeps every token intact:
    pandas must not turn ``?`` into NaN or ``0`` into a float before we have
    recorded what the file actually said.
    """
    if not path.exists():
        raise LoadError(f"Missing raw file for site {site!r}: {path}")

    _validate_field_counts(path)

    frame = pd.read_csv(
        path,
        header=None,
        names=list(RAW_COLUMNS),
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8",
        skip_blank_lines=True,
    )

    if frame.shape[1] != len(RAW_COLUMNS):
        raise LoadError(
            f"{path.name} produced {frame.shape[1]} columns, expected {len(RAW_COLUMNS)}"
        )
    if frame.empty:
        raise LoadError(f"{path.name} contains no records")

    frame[SOURCE_SITE_COLUMN] = site
    frame[RAW_ROW_NUM_COLUMN] = range(1, len(frame) + 1)
    return frame


def frame_to_records(frame: pd.DataFrame) -> list[dict[str, str | int]]:
    """Convert a site frame into plain Python dicts ready for the insert."""
    columns = [*RAW_COLUMNS, SOURCE_SITE_COLUMN, RAW_ROW_NUM_COLUMN]
    return frame[columns].to_dict(orient="records")  # type: ignore[return-value]


def load_site(session: Session, site: str, frame: pd.DataFrame, prune: bool = True) -> LoadResult:
    """Upsert one site's records and optionally prune stale rows."""
    records = frame_to_records(frame)
    row_numbers = {record[RAW_ROW_NUM_COLUMN] for record in records}

    existing = set(
        session.scalars(select(RawPatient.raw_row_num).where(RawPatient.source_site == site)).all()
    )
    inserted = len(row_numbers - existing)
    updated = len(row_numbers & existing)

    statement = insert(RawPatient).values(records)
    update_columns = {
        column: statement.excluded[column] for column in (*RAW_COLUMNS, RAW_ROW_NUM_COLUMN)
    }
    session.execute(
        statement.on_conflict_do_update(
            index_elements=[SOURCE_SITE_COLUMN, RAW_ROW_NUM_COLUMN],
            set_=update_columns,
        )
    )

    pruned = 0
    if prune:
        result = session.execute(
            delete(RawPatient).where(
                RawPatient.source_site == site,
                RawPatient.raw_row_num > len(records),
            )
        )
        pruned = result.rowcount or 0

    return LoadResult(
        site=site,
        rows_read=len(records),
        inserted=inserted,
        updated=updated,
        pruned=pruned,
    )


def load_all(prune: bool = True) -> list[LoadResult]:
    """Create the schema if needed, then load every site in one transaction."""
    ensure_directories()
    init_db()

    results: list[LoadResult] = []
    with SessionLocal() as session:
        for site, filename in SITE_FILES.items():
            frame = read_site_frame(site, RAW_DIR / filename)
            results.append(load_site(session, site, frame, prune=prune))
        session.commit()
    return results


def count_by_site() -> dict[str, int]:
    """Return the number of rows per site currently stored in ``raw_patients``."""
    with SessionLocal() as session:
        rows = session.execute(
            select(RawPatient.source_site, func.count())
            .group_by(RawPatient.source_site)
            .order_by(RawPatient.source_site)
        ).all()
    return dict(rows)


def verify(expected: dict[str, int] = EXPECTED_ROW_COUNTS) -> bool:
    """Compare stored counts with the documented UCI counts."""
    actual = count_by_site()
    sites = sorted(expected)
    width = max(len(site) for site in sites) + 2
    print(f"{'site':<{width}}{'expected':>10}{'stored':>10}   status")
    ok = True
    for site in sites:
        stored = actual.get(site, 0)
        status = "ok" if stored == expected[site] else "MISMATCH"
        ok = ok and stored == expected[site]
        print(f"{site:<{width}}{expected[site]:>10}{stored:>10}   {status}")
    unexpected = set(actual) - set(expected)
    if unexpected:
        ok = False
        print(f"Unexpected sites present: {sorted(unexpected)}")
    print(f"\nTotal stored: {sum(actual.values())} (expected {sum(expected.values())})")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="only report row counts")
    parser.add_argument("--no-prune", action="store_true", help="keep rows not in the files")
    args = parser.parse_args(argv)

    if args.verify:
        return 0 if verify() else 1

    for result in load_all(prune=not args.no_prune):
        print(result.describe())
    print()
    return 0 if verify() else 1


if __name__ == "__main__":
    raise SystemExit(main())
