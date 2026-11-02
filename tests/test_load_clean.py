"""Integration tests for the raw -> clean database round-trip."""

from __future__ import annotations

from sqlalchemy import func, select

import src.config as config
from src.cleaning import run_cleaning
from src.db.load_clean import fetch_raw_frame, write_clean
from src.db.models import CleanPatient, RawPatient
from src.db.session import SessionLocal
from tests.conftest import requires_db


def _raw_files_present() -> bool:
    return all((config.RAW_DIR / name).exists() for name in config.SITE_FILES.values())


@requires_db
def test_clean_frame_matches_the_profiled_expectations() -> None:
    with SessionLocal() as session:
        raw = fetch_raw_frame(session)

    cleaned, log = run_cleaning(raw)

    assert len(cleaned) == config.TOTAL_EXPECTED_ROWS == 920
    assert int(cleaned["target"].sum()) == 509
    assert int(cleaned["chol"].isna().sum()) == 202
    assert int(cleaned["trestbps"].isna().sum()) == 60
    assert int(cleaned["ca"].isna().sum()) == 611
    assert int(cleaned["thal"].isna().sum()) == 486
    assert int(cleaned["slope"].isna().sum()) == 309
    assert int(cleaned["is_duplicate"].sum()) == 2
    assert log.details["rows_in"] == log.details["rows_out"] == 920
    assert set(config.SITE_FILES) == set(cleaned["source_site"].unique())


@requires_db
def test_clean_values_stay_inside_the_codebook() -> None:
    with SessionLocal() as session:
        cleaned, _ = run_cleaning(fetch_raw_frame(session))

    assert cleaned["cp"].dropna().between(1, 4).all()
    assert cleaned["thal"].dropna().isin([3, 6, 7]).all()
    assert cleaned["ca"].dropna().between(0, 3).all()
    assert cleaned["sex"].dropna().isin([0, 1]).all()
    assert cleaned["target"].isin([0, 1]).all()


@requires_db
def test_writing_is_idempotent_and_prunes_stale_rows() -> None:
    with SessionLocal() as session:
        raw = fetch_raw_frame(session)
    cleaned, _ = run_cleaning(raw)

    with SessionLocal() as session:
        write_clean(session, cleaned)
        session.commit()
        first_total = session.scalar(select(func.count()).select_from(CleanPatient))

    with SessionLocal() as session:
        result = write_clean(session, cleaned)
        session.commit()
        second_total = session.scalar(select(func.count()).select_from(CleanPatient))

    assert first_total == second_total == 920
    assert result.inserted == 0
    assert result.updated == 920
    assert result.pruned == 0


@requires_db
def test_no_cleaned_row_is_orphaned() -> None:
    with SessionLocal() as session:
        orphans = session.scalar(
            select(func.count())
            .select_from(CleanPatient)
            .outerjoin(RawPatient, RawPatient.id == CleanPatient.raw_id)
            .where(RawPatient.id.is_(None))
        )
    assert orphans == 0


@requires_db
def test_source_site_is_carried_through() -> None:
    with SessionLocal() as session:
        counts = dict(
            session.execute(
                select(CleanPatient.source_site, func.count())
                .group_by(CleanPatient.source_site)
                .order_by(CleanPatient.source_site)
            ).all()
        )
    assert counts == config.EXPECTED_ROW_COUNTS


@requires_db
def test_nulls_reach_postgres_rather_than_sentinels() -> None:
    with SessionLocal() as session:
        null_chol = session.scalar(
            select(func.count()).select_from(CleanPatient).where(CleanPatient.chol.is_(None))
        )
        zero_chol = session.scalar(
            select(func.count()).select_from(CleanPatient).where(CleanPatient.chol == 0)
        )
        zero_trestbps = session.scalar(
            select(func.count()).select_from(CleanPatient).where(CleanPatient.trestbps == 0)
        )

    assert null_chol == 202
    assert zero_chol == 0
    assert zero_trestbps == 0
