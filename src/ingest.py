"""Download the UCI Heart Disease archive and audit the four raw site files.

This module never interprets the data. It fetches dataset 45 from the UCI
Machine Learning Repository, extracts the four ``processed.*.data`` files into
``data/raw/``, and checks that each file is structurally what we expect:

* the file exists and is not empty,
* every record has exactly 14 comma-separated fields,
* the number of records matches the count documented by UCI.

Any deviation is reported with line numbers instead of being silently repaired.
Run ``python -m src.ingest`` to download, extract and audit in one go.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from src import config

ARCHIVE_NAME = "heart+disease.zip"
EXPECTED_FIELD_COUNT = len(config.RAW_COLUMNS)
USER_AGENT = "heart-disease-prediction-system/0.1 (educational project)"


class IngestionError(RuntimeError):
    """Raised when the archive or one of its files cannot be used as-is."""


@dataclass(frozen=True)
class FileReport:
    """Structural audit of a single site file."""

    site: str
    filename: str
    rows: int
    expected_rows: int
    bad_lines: tuple[tuple[int, int], ...] = ()
    blank_lines: int = 0

    @property
    def row_count_ok(self) -> bool:
        return self.rows == self.expected_rows

    @property
    def ok(self) -> bool:
        return self.row_count_ok and not self.bad_lines

    def describe(self) -> str:
        status = "ok" if self.ok else "PROBLEM"
        detail = f"{self.rows} rows (expected {self.expected_rows})"
        if self.blank_lines:
            detail += f", {self.blank_lines} blank line(s) skipped"
        if self.bad_lines:
            shown = ", ".join(f"line {line}={count}" for line, count in self.bad_lines[:5])
            more = "" if len(self.bad_lines) <= 5 else f" (+{len(self.bad_lines) - 5} more)"
            detail += f", bad field counts: {shown}{more}"
        return f"{self.site:<12} {self.filename:<28} {status:<8} {detail}"


def archive_path() -> Path:
    """Location of the cached download."""
    return config.RAW_DIR / ARCHIVE_NAME


def sha256_of(path: Path) -> str:
    """Return the hex sha256 of a file, in chunks to stay memory-safe."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(url: str | None = None, force: bool = False) -> Path:
    """Download the UCI archive to ``data/raw/`` unless it is already cached."""
    config.ensure_directories()
    destination = archive_path()
    if destination.exists() and not force:
        return destination

    request = urllib.request.Request(
        url or config.UCI_DOWNLOAD_URL, headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed https URL
        payload = response.read()

    if not payload.startswith(b"PK"):
        raise IngestionError(
            f"The response from {url or config.UCI_DOWNLOAD_URL} is not a zip archive "
            f"(got {len(payload)} bytes starting with {payload[:16]!r})."
        )

    destination.write_bytes(payload)
    return destination


def extract_site_files(archive: Path | None = None, force: bool = False) -> dict[str, Path]:
    """Extract the four ``processed.*.data`` files into ``data/raw/``.

    Only the processed files are extracted; the archive also ships the older
    ``-9``-encoded variants and a ``.names`` description file, which are not
    used by this project.
    """
    archive = archive or archive_path()
    if not archive.exists():
        raise IngestionError(f"No archive at {archive}; run download_archive() first.")

    extracted: dict[str, Path] = {}
    with zipfile.ZipFile(archive) as bundle:
        members = {Path(name).name: name for name in bundle.namelist()}
        missing = [name for name in config.SITE_FILES.values() if name not in members]
        if missing:
            available = ", ".join(sorted(members)) or "<empty archive>"
            raise IngestionError(f"Archive is missing {missing}. Available members: {available}")

        for site, filename in config.SITE_FILES.items():
            target = config.RAW_DIR / filename
            if target.exists() and not force:
                extracted[site] = target
                continue
            with bundle.open(members[filename]) as source:
                target.write_bytes(source.read())
            extracted[site] = target
    return extracted


def iter_record_lines(path: Path) -> tuple[list[tuple[int, str]], int]:
    """Return non-empty lines with their 1-based line number, plus blank count."""
    records: list[tuple[int, str]] = []
    blank = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                blank += 1
                continue
            records.append((line_number, line))
    return records, blank


def audit_file(site: str, path: Path) -> FileReport:
    """Check field counts and row count for one site file."""
    if not path.exists():
        raise IngestionError(f"Expected raw file is missing: {path}")

    records, blank = iter_record_lines(path)
    bad_lines = tuple(
        (line_number, len(line.split(",")))
        for line_number, line in records
        if len(line.split(",")) != EXPECTED_FIELD_COUNT
    )
    return FileReport(
        site=site,
        filename=path.name,
        rows=len(records),
        expected_rows=config.EXPECTED_ROW_COUNTS[site],
        bad_lines=bad_lines,
        blank_lines=blank,
    )


def audit_all(paths: dict[str, Path] | None = None) -> list[FileReport]:
    """Audit every site file, using the cached files in ``data/raw/`` by default."""
    if paths is None:
        paths = {site: config.RAW_DIR / name for site, name in config.SITE_FILES.items()}
    return [audit_file(site, paths[site]) for site in config.SITE_FILES]


def run(force: bool = False) -> list[FileReport]:
    """Download, extract and audit. Raises if any file looks wrong."""
    archive = download_archive(force=force)
    print(f"Archive: {archive} ({archive.stat().st_size:,} bytes)")
    print(f"sha256:  {sha256_of(archive)}")

    paths = extract_site_files(archive, force=force)
    reports = audit_all(paths)

    print("\nStructural audit")
    for report in reports:
        print("  " + report.describe())

    failed = [report for report in reports if not report.ok]
    if failed:
        raise IngestionError(
            "Ingestion audit failed for "
            + ", ".join(report.site for report in failed)
            + ". Inspect data/raw/ and decide how to proceed; nothing was modified."
        )

    total = sum(report.rows for report in reports)
    print(f"\nAll four files are structurally valid: {total} records total.")
    return reports


if __name__ == "__main__":
    run()
