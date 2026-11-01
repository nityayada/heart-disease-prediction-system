"""Tests for the UCI download/extraction audit.

No network access is used: each test builds a temporary file shaped like the
real ones, so the audit logic can be exercised deterministically.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

import src.config as config
from src.ingest import (
    EXPECTED_FIELD_COUNT,
    IngestionError,
    audit_all,
    audit_file,
    extract_site_files,
    iter_record_lines,
)

CLEVELAND_LINE = "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0"
HUNGARIAN_LINE = "28,1,2,130,132,0,2,185,0,0,?,?,?,0"


def write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_expected_field_count_follows_the_documented_schema() -> None:
    assert EXPECTED_FIELD_COUNT == 14 == len(config.RAW_COLUMNS)


def test_lines_are_numbered_and_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "f.data", [CLEVELAND_LINE, "", HUNGARIAN_LINE])
    records, blank = iter_record_lines(path)
    assert [number for number, _ in records] == [1, 3]
    assert blank == 1


def test_audit_flags_lines_with_the_wrong_field_count(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "f.data", [CLEVELAND_LINE, "1,2,3", HUNGARIAN_LINE])
    report = audit_file("cleveland", path)
    assert report.rows == 3
    assert report.bad_lines == ((2, 3),)
    assert report.ok is False


def test_audit_flags_a_row_count_that_differs_from_uci(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "f.data", [CLEVELAND_LINE])
    report = audit_file("cleveland", path)
    assert report.expected_rows == 303
    assert report.row_count_ok is False
    assert "PROBLEM" in report.describe()


def test_audit_accepts_a_file_with_the_expected_shape(tmp_path: Path) -> None:
    rows = config.EXPECTED_ROW_COUNTS["hungarian"]
    path = write_lines(tmp_path / "f.data", [HUNGARIAN_LINE] * rows)
    report = audit_file("hungarian", path)
    assert report.ok is True
    assert report.rows == rows
    assert "ok" in report.describe()


def test_missing_file_is_an_error_not_a_warning(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="missing"):
        audit_file("va", tmp_path / "nope.data")


def test_audit_all_covers_every_site(tmp_path: Path) -> None:
    paths = {}
    for site, filename in config.SITE_FILES.items():
        paths[site] = write_lines(tmp_path / filename, [CLEVELAND_LINE])
    reports = audit_all(paths)
    assert {report.site for report in reports} == set(config.SITE_FILES)


def test_extraction_only_pulls_the_processed_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    archive = tmp_path / "heart+disease.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for filename in config.SITE_FILES.values():
            bundle.writestr(filename, HUNGARIAN_LINE + "\n")
        bundle.writestr("cleveland.data", "-9,-9,-9\n")

    extracted = extract_site_files(archive)

    assert set(extracted) == set(config.SITE_FILES)
    assert not (tmp_path / "cleveland.data").exists()
    for path in extracted.values():
        assert path.read_text(encoding="utf-8").strip() == HUNGARIAN_LINE


def test_extraction_reports_missing_members(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    archive = tmp_path / "heart+disease.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("processed.cleveland.data", CLEVELAND_LINE + "\n")

    with pytest.raises(IngestionError, match="missing"):
        extract_site_files(archive)
