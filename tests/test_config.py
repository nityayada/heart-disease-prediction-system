"""Tests for the project configuration constants."""

from __future__ import annotations

import src.config as config


def test_raw_columns_are_the_fourteen_documented_fields() -> None:
    assert len(config.RAW_COLUMNS) == 14
    assert len(set(config.RAW_COLUMNS)) == 14
    assert config.RAW_COLUMNS[-1] == config.TARGET_COLUMN
    assert "source_site" not in config.RAW_COLUMNS


def test_every_site_has_a_file_label_and_expected_count() -> None:
    assert len(config.SITE_FILES) == 4
    assert set(config.SITE_FILES) == set(config.SITE_LABELS) == set(config.EXPECTED_ROW_COUNTS)


def test_expected_row_counts_match_the_uci_documentation() -> None:
    assert config.EXPECTED_ROW_COUNTS == {
        "cleveland": 303,
        "hungarian": 294,
        "switzerland": 123,
        "va": 200,
    }
    assert config.TOTAL_EXPECTED_ROWS == 920


def test_feature_groups_partition_the_thirteen_predictors() -> None:
    declared = (
        set(config.CONTINUOUS_FEATURES)
        | set(config.BINARY_FEATURES)
        | set(config.CATEGORICAL_FEATURES)
    )
    expected = set(config.RAW_COLUMNS) - {config.TARGET_COLUMN}
    assert declared == expected
    # No feature may belong to two groups.
    total = (
        len(config.CONTINUOUS_FEATURES)
        + len(config.BINARY_FEATURES)
        + len(config.CATEGORICAL_FEATURES)
    )
    assert total == 13


def test_settings_load_from_dotenv_without_error() -> None:
    settings = config.get_settings()
    assert settings.database_url.startswith("postgresql+psycopg://")
