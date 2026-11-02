"""Tests for the deterministic split and modelling-frame loading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.config as config
from src.splits import (
    DataSplit,
    SplitError,
    get_or_create_split,
    load_modelling_frame,
    load_split,
    make_split,
    partition,
    save_split,
    site_balance,
)
from tests.conftest import requires_db


def make_frame(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "clean_id": np.arange(1, n + 1),
            "source_site": rng.choice(["cleveland", "hungarian", "switzerland", "va"], n),
            "target": rng.integers(0, 2, n),
        }
    )


def test_split_sizes_follow_the_test_fraction() -> None:
    split = make_split(make_frame(100))
    assert len(split.train_ids) == 80
    assert len(split.test_ids) == 20


def test_split_is_deterministic() -> None:
    frame = make_frame()
    assert make_split(frame).train_ids == make_split(frame).train_ids


def test_different_seeds_give_different_splits() -> None:
    frame = make_frame()
    assert make_split(frame, seed=1).test_ids != make_split(frame, seed=2).test_ids


def test_split_is_disjoint_and_complete() -> None:
    frame = make_frame()
    split = make_split(frame)
    assert set(split.train_ids) & set(split.test_ids) == set()
    assert set(split.train_ids) | set(split.test_ids) == set(frame["clean_id"])


def test_split_is_target_stratified() -> None:
    frame = make_frame(1000)
    split = make_split(frame)
    overall = frame["target"].mean()
    test_rate = frame.loc[frame["clean_id"].isin(split.test_ids), "target"].mean()
    assert abs(overall - test_rate) < 0.02


def test_overlapping_ids_are_rejected() -> None:
    split = DataSplit(train_ids=(1, 2, 3), test_ids=(3, 4))
    with pytest.raises(SplitError, match="overlap"):
        split.verify({1, 2, 3, 4})


def test_unknown_ids_are_rejected() -> None:
    split = DataSplit(train_ids=(1, 2), test_ids=(99,))
    with pytest.raises(SplitError, match="absent"):
        split.verify({1, 2, 3})


def test_omitted_rows_are_rejected() -> None:
    split = DataSplit(train_ids=(1,), test_ids=(2,))
    with pytest.raises(SplitError, match="omits"):
        split.verify({1, 2, 3})


def test_missing_id_column_is_rejected() -> None:
    with pytest.raises(SplitError, match="must contain"):
        make_split(pd.DataFrame({"target": [0, 1]}))


def test_save_and_load_round_trip(tmp_path) -> None:
    split = make_split(make_frame())
    path = tmp_path / "split.json"
    save_split(split, str(path))

    restored = load_split(str(path))
    assert restored == split


def test_partition_returns_disjoint_frames() -> None:
    frame = make_frame()
    split = make_split(frame)
    train, test = partition(frame, split)

    assert len(train) + len(test) == len(frame)
    assert set(train["clean_id"]) & set(test["clean_id"]) == set()
    assert set(train["clean_id"]) == set(split.train_ids)


def test_get_or_create_split_reuses_the_saved_file(tmp_path) -> None:
    frame = make_frame()
    path = tmp_path / "split.json"
    first = get_or_create_split(frame, str(path))
    second = get_or_create_split(frame, str(path))
    assert first.train_ids == second.train_ids


def test_site_balance_counts_rows_and_disease() -> None:
    frame = make_frame(200)
    balance = site_balance(frame)
    assert balance["rows"].sum() == len(frame)
    assert balance["disease"].sum() == frame["target"].sum()
    assert (balance["rows"] == balance["disease"] + balance["healthy"]).all()


@requires_db
def test_modelling_frame_excludes_flagged_duplicates() -> None:
    frame = load_modelling_frame()
    assert len(frame) == 918
    assert int(frame["target"].sum()) == 508
    assert set(config.SITE_FILES).issubset(set(frame["source_site"]))


@requires_db
def test_duplicates_can_be_included_explicitly() -> None:
    assert len(load_modelling_frame(include_duplicates=True)) == 920


@requires_db
def test_modelling_frame_has_typed_columns() -> None:
    frame = load_modelling_frame()
    assert str(frame["ca"].dtype) == "Int64"
    assert str(frame["chol"].dtype) == "float64"
    assert frame["chol"].isna().any()
