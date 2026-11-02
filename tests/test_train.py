"""Tests for cross-validation, metrics and run logging."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sqlalchemy import delete, func, select

from src.db.models import ModelRun
from src.db.session import SessionLocal
from src.features import FEATURE_COLUMNS
from src.train import (
    METRICS,
    baseline_experiments,
    compute_metrics,
    cross_validate,
    log_model_run,
)
from tests.conftest import requires_db


def test_perfect_predictions_score_one() -> None:
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = compute_metrics(y_true, scores)
    for metric in METRICS:
        assert metrics[metric] == pytest.approx(1.0)


def test_inverted_predictions_score_zero_auc() -> None:
    metrics = compute_metrics(np.array([0, 1]), np.array([0.9, 0.1]))
    assert metrics["roc_auc"] == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(0.0)


def test_threshold_controls_precision_and_recall() -> None:
    y_true = np.array([0, 1, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.9])

    strict = compute_metrics(y_true, scores, threshold=0.5)
    loose = compute_metrics(y_true, scores, threshold=0.3)

    assert loose["recall"] >= strict["recall"]
    assert strict["precision"] >= loose["precision"]


def test_metrics_are_all_present() -> None:
    metrics = compute_metrics(np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.6]))
    assert set(metrics) == set(METRICS)
    assert all(isinstance(value, float) for value in metrics.values())


def synthetic_data(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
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


def test_cross_validation_produces_out_of_fold_predictions() -> None:
    features, target = synthetic_data()
    pipeline = LogisticRegression(max_iter=1000)

    summary, oof = cross_validate(pipeline, features, target)

    assert oof.shape == (len(target),)
    assert not np.isnan(oof).any()
    assert oof.min() >= 0.0 and oof.max() <= 1.0
    assert all(f"{metric}_{stat}" in summary for metric in METRICS for stat in ("mean", "std"))


def test_cross_validation_finds_a_real_signal() -> None:
    features, target = synthetic_data()
    summary, _ = cross_validate(LogisticRegression(max_iter=1000), features, target)
    assert summary["roc_auc_mean"] > 0.85
    assert summary["roc_auc_std"] < 0.1


def test_dummy_baseline_stays_at_chance() -> None:
    features, target = synthetic_data()
    summary, _ = cross_validate(DummyClassifier(strategy="prior"), features, target)
    assert summary["roc_auc_mean"] == pytest.approx(0.5, abs=1e-9)


def test_baseline_matrix_has_seven_unique_runs() -> None:
    experiments = baseline_experiments()
    assert len(experiments) == 7
    assert len({experiment.run_tag for experiment in experiments}) == 7
    assert sum(experiment.model_name == "DummyClassifier" for experiment in experiments) == 1

    imputers = {e.numeric_imputer for e in experiments if e.model_name == "LogisticRegression"}
    indicators = {e.add_indicators for e in experiments if e.model_name == "LogisticRegression"}
    assert imputers == {"median", "knn", "iterative"}
    assert indicators == {False, True}


@requires_db
def test_log_model_run_upserts_instead_of_appending() -> None:
    tag = "test:log-model-run"
    with SessionLocal() as session:
        try:
            first = log_model_run(
                session,
                model_name="TestModel",
                run_tag=tag,
                params={"seed": 42},
                cv_metrics={"roc_auc_mean": 0.5},
            )
            session.commit()
            second = log_model_run(
                session,
                model_name="TestModel",
                run_tag=tag,
                params={"seed": 42},
                cv_metrics={"roc_auc_mean": 0.6},
            )
            session.commit()

            assert first == second
            stored = session.get(ModelRun, first)
            assert stored is not None
            assert stored.cv_metrics["roc_auc_mean"] == 0.6

            count = session.scalar(
                select(func.count()).select_from(ModelRun).where(ModelRun.run_tag == tag)
            )
            assert count == 1
        finally:
            session.execute(delete(ModelRun).where(ModelRun.run_tag == tag))
            session.commit()


@requires_db
def test_phase3_runs_are_stored() -> None:
    with SessionLocal() as session:
        rows = session.scalars(select(ModelRun).where(ModelRun.run_tag.like("phase3:%"))).all()
    if not rows:  # the matrix has not been run yet in this environment
        pytest.skip("run `make train` first")
    assert {row.model_name for row in rows} == {"DummyClassifier", "LogisticRegression"}
    assert all(row.cv_metrics is not None for row in rows)
    assert all(row.test_metrics is None for row in rows)
