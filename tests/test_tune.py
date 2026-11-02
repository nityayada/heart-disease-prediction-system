"""Tests for the Phase 4 search and threshold selection.

The threshold tests are the important ones: the rule is "highest precision that
still clears the recall floor", and an off-by-one there would quietly change the
operating point the web app uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from src.db.models import ModelRun
from src.db.session import SessionLocal
from src.features import FEATURE_COLUMNS
from src.tune import (
    THRESHOLD_GRID,
    families,
    operating_point,
    select_threshold,
    threshold_table,
    to_jsonable,
    tune_family,
)
from tests.conftest import requires_db


def scores_with_known_behaviour() -> tuple[np.ndarray, np.ndarray]:
    """Ten records where the ranking, not the scale, is what matters."""
    truth = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    scores = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    return truth, scores


def test_threshold_table_covers_the_grid() -> None:
    truth, scores = scores_with_known_behaviour()
    table = threshold_table(truth, scores)

    assert len(table) == len(THRESHOLD_GRID)
    assert list(table.columns) == [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fbeta2",
    ]
    assert table["threshold"].between(0.05, 0.95).all()


def test_recall_falls_and_precision_rises_with_the_threshold() -> None:
    truth, scores = scores_with_known_behaviour()
    table = threshold_table(truth, scores)

    assert table["recall"].iloc[0] >= table["recall"].iloc[-1]
    assert table["precision"].iloc[0] <= table["precision"].iloc[-1]
    assert table["recall"].is_monotonic_decreasing


def test_threshold_meets_the_recall_floor_and_maximises_precision() -> None:
    truth, scores = scores_with_known_behaviour()
    table = threshold_table(truth, scores)
    threshold, met = select_threshold(table, recall_floor=0.9)

    assert met
    feasible = table[table["recall"] >= 0.9]
    chosen = table[table["threshold"] == threshold].iloc[0]

    assert chosen["recall"] >= 0.9
    assert chosen["precision"] == pytest.approx(feasible["precision"].max())
    # Among equally precise thresholds the highest one is preferred: fewer
    # false positives for the same recall.
    assert threshold == pytest.approx(feasible["threshold"].max())


def test_unreachable_floor_falls_back_to_best_f2() -> None:
    # One positive scores below the lowest grid point, so recall can never
    # reach 0.9 no matter which threshold is picked.
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.4, 0.5, 0.02])
    table = threshold_table(truth, scores)

    threshold, met = select_threshold(table, recall_floor=0.9)

    assert not met
    best_f2 = table["fbeta2"].max()
    assert table[table["threshold"] == threshold]["fbeta2"].iloc[0] == pytest.approx(best_f2)


def test_operating_point_reports_every_metric() -> None:
    truth, scores = scores_with_known_behaviour()
    table = threshold_table(truth, scores)
    point = operating_point(table, 0.65)

    assert set(point) == {"accuracy", "precision", "recall", "f1", "fbeta2"}
    assert all(isinstance(value, float) for value in point.values())
    assert point["recall"] == pytest.approx(0.8)


def test_families_have_unique_names_tags_and_prefixed_params() -> None:
    candidates = families(positive_rate=0.55)

    assert [family.name for family in candidates] == ["logistic", "random_forest", "xgboost"]
    assert len({family.run_tag for family in candidates}) == 3
    assert len({family.model_name for family in candidates}) == 3

    for family in candidates:
        assert family.param_distributions
        assert all(key.startswith("model__") for key in family.param_distributions)


def test_balanced_weight_option_follows_the_class_ratio() -> None:
    xgboost = next(family for family in families(positive_rate=0.8) if family.name == "xgboost")
    weights = xgboost.param_distributions["model__scale_pos_weight"]

    assert 1.0 in weights
    assert min(weights) == pytest.approx(0.25)


def synthetic_data(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.normal(55, 9, n),
            "trestbps": rng.normal(131, 17, n),
            "chol": rng.normal(246, 51, n),
            "thalach": rng.normal(149, 23, n),
            "oldpeak": rng.normal(1.0, 1.1, n),
            "sex": rng.integers(0, 2, n),
            "cp": rng.integers(1, 5, n),
            "fbs": rng.integers(0, 2, n),
            "restecg": rng.integers(0, 3, n),
            "exang": rng.integers(0, 2, n),
            "slope": rng.integers(1, 4, n),
            "ca": rng.integers(0, 4, n),
            "thal": rng.choice([3, 6, 7], n),
        }
    )[list(FEATURE_COLUMNS)]
    target = pd.Series((frame["thalach"] < 145).astype(int))
    return frame, target


def test_tune_family_returns_a_fitted_candidate_and_threshold() -> None:
    features, target = synthetic_data()
    logistic = families(positive_rate=float(target.mean()))[0]

    run = tune_family(logistic, features, target, n_iter=2, n_splits=3)

    assert run.family == "logistic"
    assert run.model_name == "LogisticRegression"
    assert run.threshold in THRESHOLD_GRID
    assert len(run.oof) == len(target)
    assert not np.isnan(run.oof).any()
    assert run.oof.min() >= 0.0 and run.oof.max() <= 1.0
    assert run.cv_metrics["roc_auc_mean"] > 0.8
    assert run.cv_results.shape[0] == 2
    assert run.pipeline.predict_proba(features).shape == (len(features), 2)


def test_float_thresholds_are_rounded_to_the_grid() -> None:
    assert all(round(value, 2) == value for value in THRESHOLD_GRID)
    assert THRESHOLD_GRID[0] == 0.05
    assert THRESHOLD_GRID[-1] == 0.95


def test_jsonable_handles_numpy_values() -> None:
    converted = to_jsonable(
        {
            "int": np.int64(3),
            "float": np.float64(1.5),
            "list": [np.int32(2)],
            "nested": {"x": np.bool_(True)},
        }
    )

    assert converted == {"int": 3, "float": 1.5, "list": [2], "nested": {"x": True}}
    assert type(converted["int"]) is int


@requires_db
def test_phase4_runs_are_stored_with_an_operating_point() -> None:
    with SessionLocal() as session:
        rows = session.scalars(select(ModelRun).where(ModelRun.run_tag.like("phase4:%"))).all()
    if not rows:  # the search has not been run yet in this environment
        pytest.skip("run `make tune` first")

    assert {row.run_tag for row in rows} == {
        "phase4:logistic",
        "phase4:random_forest",
        "phase4:xgboost",
    }
    for row in rows:
        assert row.threshold == pytest.approx(row.cv_metrics["operating_point"]["threshold"])
        assert 0.05 <= row.threshold <= 0.95
        assert row.cv_metrics["operating_point"]["recall_floor_met"] is True
        # test_metrics is filled in by Phase 5; before that it must stay SQL NULL.
        assert row.test_metrics is None or "roc_auc" in row.test_metrics
