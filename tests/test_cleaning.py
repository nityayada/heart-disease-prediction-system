"""Unit tests for the cleaning rules.

Every test builds a tiny text frame shaped like ``raw_patients``, so the rules
can be checked without a database.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.cleaning import (
    OUTPUT_COLUMNS,
    CleaningError,
    CleaningLog,
    add_binary_target,
    flag_duplicates,
    placeholder_counts,
    run_cleaning,
)

BASE_ROW: dict[str, str] = {
    "age": "63.0",
    "sex": "1.0",
    "cp": "1.0",
    "trestbps": "145.0",
    "chol": "233.0",
    "fbs": "1.0",
    "restecg": "2.0",
    "thalach": "150.0",
    "exang": "0.0",
    "oldpeak": "2.3",
    "slope": "3.0",
    "ca": "0.0",
    "thal": "6.0",
    "num": "0",
}


def make_raw(rows: list[dict[str, str]] | None = None) -> pd.DataFrame:
    """Build a raw-shaped frame; each row overrides ``BASE_ROW``."""
    records = [{**BASE_ROW, **(row or {})} for row in (rows or [{}])]
    frame = pd.DataFrame(records)
    frame.insert(0, "raw_id", range(1, len(frame) + 1))
    frame.insert(1, "source_site", "cleveland")
    return frame


def issues(log: CleaningLog) -> list[str]:
    return [entry.issue for entry in log.entries]


def test_placeholders_become_null_and_are_logged() -> None:
    raw = make_raw([{"chol": "?"}, {"ca": "?"}, {}])
    cleaned, log = run_cleaning(raw)

    assert cleaned["chol"].isna().sum() == 1
    assert cleaned["ca"].isna().sum() == 1
    assert "Missing-value placeholders" in issues(log)
    entry = next(e for e in log.entries if e.issue == "Missing-value placeholders")
    assert entry.rows_affected == 2
    assert entry.cells_affected == 2


def test_minus_nine_sentinel_is_treated_as_missing() -> None:
    raw = make_raw([{"age": "-9"}])
    cleaned, log = run_cleaning(raw)

    assert cleaned["age"].isna().sum() == 1
    assert "Negative sentinel values" in issues(log)


def test_cleveland_float_format_is_cast_without_loss() -> None:
    raw = make_raw([{"age": "63.0", "num": "2"}])
    cleaned, _ = run_cleaning(raw)

    assert cleaned.loc[0, "age"] == 63
    assert str(cleaned["age"].dtype) == "Int64"
    assert str(cleaned["oldpeak"].dtype) == "float64"


def test_fractional_value_in_an_integer_column_is_rejected() -> None:
    raw = make_raw([{"age": "63.5"}])
    with pytest.raises(CleaningError, match="fractional values"):
        run_cleaning(raw)


def test_impossible_cholesterol_zero_becomes_missing() -> None:
    raw = make_raw([{"chol": "0"}, {"chol": "0.0"}, {"chol": "200"}])
    cleaned, log = run_cleaning(raw)

    assert cleaned["chol"].isna().tolist() == [True, True, False]
    entry = next(e for e in log.entries if e.issue == "Impossible zero in `chol`")
    assert entry.rows_affected == 2


def test_impossible_trestbps_zero_becomes_missing() -> None:
    raw = make_raw([{"trestbps": "0"}])
    cleaned, log = run_cleaning(raw)

    assert cleaned["trestbps"].isna().all()
    assert "Impossible zero in `trestbps`" in issues(log)


def test_target_is_binarised_but_severity_is_kept() -> None:
    raw = make_raw([{"num": "0"}, {"num": "1"}, {"num": "3"}, {"num": "4"}])
    cleaned, log = run_cleaning(raw)

    assert cleaned["target"].tolist() == [0, 1, 1, 1]
    assert cleaned["num"].tolist() == [0, 1, 3, 4]
    assert log.details["target_disease"] == 3
    assert log.details["target_healthy"] == 1


def test_duplicates_are_flagged_and_kept() -> None:
    raw = make_raw([{}, {}])
    cleaned, log = run_cleaning(raw)

    assert len(cleaned) == 2
    assert cleaned["is_duplicate"].tolist() == [False, True]
    assert log.details["duplicates_flagged"] == 1


def test_different_rows_are_not_flagged_as_duplicates() -> None:
    raw = make_raw([{}, {"age": "40.0"}])
    cleaned, _ = run_cleaning(raw)

    assert cleaned["is_duplicate"].tolist() == [False, False]


def test_negative_oldpeak_is_kept_and_documented() -> None:
    raw = make_raw([{"oldpeak": "-1.5"}])
    cleaned, log = run_cleaning(raw)

    assert cleaned.loc[0, "oldpeak"] == pytest.approx(-1.5)
    assert "Negative `oldpeak` values" in issues(log)


def test_outliers_are_reported_not_modified() -> None:
    raw = make_raw(
        [
            {"chol": "200.0"},
            {"chol": "210.0"},
            {"chol": "220.0"},
            {"chol": "230.0"},
            {"chol": "600.0"},
        ]
    )
    cleaned, log = run_cleaning(raw)

    assert cleaned.loc[4, "chol"] == pytest.approx(600.0)
    assert "Distribution outliers (IQR rule)" in issues(log)
    assert log.details["outliers"]["chol"]["count"] >= 1


def test_undocumented_category_code_is_rejected() -> None:
    raw = make_raw([{"cp": "5"}])
    with pytest.raises(CleaningError, match="unexpected codes"):
        run_cleaning(raw)


def test_implausible_measurement_is_rejected() -> None:
    raw = make_raw([{"chol": "900"}])
    with pytest.raises(CleaningError, match="outside"):
        run_cleaning(raw)


def test_missing_required_column_is_rejected() -> None:
    raw = make_raw().drop(columns=["chol"])
    with pytest.raises(CleaningError, match="missing required columns"):
        run_cleaning(raw)


def test_empty_frame_is_rejected() -> None:
    raw = make_raw().iloc[0:0]
    with pytest.raises(CleaningError, match="empty"):
        run_cleaning(raw)


def test_row_count_and_links_are_preserved() -> None:
    raw = make_raw([{}, {}, {}])
    cleaned, _ = run_cleaning(raw)

    assert len(cleaned) == len(raw)
    assert cleaned["raw_id"].tolist() == [1, 2, 3]
    assert cleaned["source_site"].tolist() == ["cleveland"] * 3


def test_output_columns_are_fixed() -> None:
    cleaned, _ = run_cleaning(make_raw())
    assert tuple(cleaned.columns) == OUTPUT_COLUMNS


def test_nothing_is_imputed() -> None:
    raw = make_raw([{"chol": "?"}, {"thal": "?"}, {"ca": "?"}])
    cleaned, _ = run_cleaning(raw)

    assert cleaned["chol"].isna().sum() == 1
    assert cleaned["thal"].isna().sum() == 1
    assert cleaned["ca"].isna().sum() == 1


def test_placeholder_counts_read_the_raw_strings() -> None:
    raw = make_raw([{"chol": "?"}, {"thal": "-9"}, {}])
    assert placeholder_counts(raw)["chol"] == 1
    assert placeholder_counts(raw)["thal"] == 1
    assert placeholder_counts(raw)["age"] == 0


def test_markdown_log_contains_the_decision_table() -> None:
    _, log = run_cleaning(make_raw())
    markdown = log.to_markdown()

    assert "# Data cleaning log" in markdown
    assert "| # | Issue | Action | Reason |" in markdown
    assert "No imputation is performed here" in markdown
    assert markdown.count("|") > 20


def test_json_log_is_serialisable() -> None:
    _, log = run_cleaning(make_raw())
    payload = log.to_dict()

    assert payload["summary"]["rows_in"] == 1
    assert payload["entries"]
    assert all({"issue", "action", "reason", "rows_affected"} <= set(e) for e in payload["entries"])


def test_duplicate_helper_does_not_mutate_input() -> None:
    raw = make_raw([{}, {}])
    original = raw.copy()
    flag_duplicates(raw, CleaningLog())

    pd.testing.assert_frame_equal(raw, original)


def test_target_is_required() -> None:
    raw = make_raw().astype({"num": "object"})
    raw.loc[0, "num"] = None
    with pytest.raises(CleaningError, match="missing values"):
        add_binary_target(raw, CleaningLog())
