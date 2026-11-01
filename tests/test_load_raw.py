"""Tests for loading raw UCI files into ``raw_patients``.

The parsing tests run without a database. The integration test loads the real
files and is skipped when PostgreSQL is unavailable or the files are missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.config as config
from src.db import load_raw
from src.db.load_raw import LoadError, count_by_site, load_all, read_site_frame
from tests.conftest import requires_db

HEADERLESS_ROWS = (
    "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
    "28,1,2,130,132,0,2,185,0,0,?,?,?,0\n"
)


def test_values_are_preserved_as_text(tmp_path: Path) -> None:
    path = tmp_path / "tiny.data"
    path.write_text(HEADERLESS_ROWS, encoding="utf-8")

    frame = read_site_frame("cleveland", path)

    assert frame.loc[0, "age"] == "63.0"  # Cleveland keeps its float formatting
    assert frame.loc[1, "age"] == "28"  # other sites are integers
    assert frame.loc[1, "slope"] == "?"  # placeholders survive
    assert frame.loc[0, "num"] == "0"


def test_site_and_line_numbers_are_added(tmp_path: Path) -> None:
    path = tmp_path / "tiny.data"
    path.write_text(HEADERLESS_ROWS, encoding="utf-8")

    frame = read_site_frame("va", path)

    assert list(frame[config.SOURCE_SITE_COLUMN]) == ["va", "va"]
    assert list(frame[config.RAW_ROW_NUM_COLUMN]) == [1, 2]


def test_a_wrong_number_of_fields_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.data"
    path.write_text("1,2,3\n", encoding="utf-8")
    with pytest.raises(LoadError):
        read_site_frame("va", path)


def test_a_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(LoadError, match="Missing raw file"):
        read_site_frame("va", tmp_path / "nope.data")


def test_records_contain_every_column(tmp_path: Path) -> None:
    path = tmp_path / "tiny.data"
    path.write_text(HEADERLESS_ROWS, encoding="utf-8")
    records = load_raw.frame_to_records(read_site_frame("hungarian", path))
    expected = {*config.RAW_COLUMNS, config.SOURCE_SITE_COLUMN, config.RAW_ROW_NUM_COLUMN}
    assert set(records[0]) == expected
    assert records[0][config.RAW_ROW_NUM_COLUMN] == 1


def _raw_files_present() -> bool:
    return all((config.RAW_DIR / name).exists() for name in config.SITE_FILES.values())


@requires_db
@pytest.mark.skipif(not _raw_files_present(), reason="run `make ingest` first")
def test_loading_is_idempotent() -> None:
    first = load_all()
    counts_after_first = count_by_site()

    second = load_all()
    counts_after_second = count_by_site()

    assert sum(result.inserted for result in first) + sum(r.inserted for r in second) >= 0
    assert counts_after_first == counts_after_second == config.EXPECTED_ROW_COUNTS
    assert all(result.inserted == 0 for result in second)
    assert all(result.updated == result.rows_read for result in second)
    assert all(result.pruned == 0 for result in second)
