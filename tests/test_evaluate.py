"""Tests for Phase 5 evaluation, model selection and SHAP plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sqlalchemy import select

from src.config import RANDOM_SEED
from src.db.models import ModelRun
from src.db.session import SessionLocal
from src.evaluate import (
    Candidate,
    binary_metrics,
    bootstrap_ci,
    choose_final,
    error_rows,
    global_importance,
    leave_one_site_out,
    load_candidates,
    metadata_payload,
    plot_confusion,
    plot_curves,
    shap_values,
)
from src.features import FEATURE_COLUMNS, build_pipeline, feature_names
from src.tune import to_jsonable
from tests.conftest import requires_db


def synthetic_frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sites = np.array(["cleveland", "hungarian", "switzerland", "va"])
    frame = pd.DataFrame(
        {
            "clean_id": np.arange(1, n + 1),
            "source_site": sites[np.arange(n) % len(sites)],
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
    )
    # Alternate positive and negative within each site so no fold is one-class.
    frame["target"] = ((np.arange(n) // 4) % 2).astype(int)
    return frame


def fitted_pipeline(frame: pd.DataFrame):
    pipeline = build_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_SEED))
    pipeline.fit(frame[list(FEATURE_COLUMNS)], frame["target"])
    return pipeline


def make_candidate(frame: pd.DataFrame, threshold: float = 0.4) -> Candidate:
    return Candidate(
        family="logistic",
        model_name="LogisticRegression",
        run_tag="phase4:logistic",
        pipeline=fitted_pipeline(frame),
        threshold=threshold,
    )


def test_binary_metrics_count_every_cell() -> None:
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.7, 0.2])  # one FP and one FN at 0.5

    metrics = binary_metrics(truth, scores, 0.5)

    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 1, 1)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["n"] == 4
    assert metrics["positives"] == 2


def test_metrics_at_a_low_threshold_catch_everything() -> None:
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.7, 0.2])

    metrics = binary_metrics(truth, scores, 0.05)

    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 0.5
    assert metrics["fn"] == 0


def test_bootstrap_interval_is_ordered_and_contains_the_estimate() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 200)
    scores = np.clip(truth * 0.4 + rng.normal(0.3, 0.2, 200), 0, 1)

    intervals = bootstrap_ci(truth, scores, 0.5, iterations=200)
    point = binary_metrics(truth, scores, 0.5)

    for metric in ("roc_auc", "recall", "precision"):
        assert intervals[f"{metric}_low"] <= point[metric] <= intervals[f"{metric}_high"]
        assert intervals[f"{metric}_low"] <= intervals[f"{metric}_high"]


def test_choice_prefers_recall_floor_then_loso() -> None:
    metrics = pd.DataFrame(
        {
            "family": ["logistic", "random_forest", "xgboost"],
            "recall": [0.93, 0.92, 0.80],
            "brier": [0.10, 0.11, 0.09],
        }
    )
    loso = pd.DataFrame(
        {"family": ["logistic", "random_forest", "xgboost"], "roc_auc": [0.866, 0.857, 0.900]}
    )

    # xgboost has the best LOSO score but misses the recall floor.
    assert choose_final(metrics, loso, min_recall=0.85) == "logistic"


def test_choice_breaks_ties_on_brier() -> None:
    metrics = pd.DataFrame(
        {
            "family": ["logistic", "random_forest"],
            "recall": [0.93, 0.94],
            "brier": [0.10, 0.08],
        }
    )
    loso = pd.DataFrame({"family": ["logistic", "random_forest"], "roc_auc": [0.87, 0.87]})

    assert choose_final(metrics, loso) == "random_forest"


def test_choice_falls_back_when_nothing_clears_the_floor() -> None:
    metrics = pd.DataFrame(
        {"family": ["logistic", "xgboost"], "recall": [0.70, 0.60], "brier": [0.2, 0.1]}
    )
    loso = pd.DataFrame({"family": ["logistic", "xgboost"], "roc_auc": [0.80, 0.90]})

    assert choose_final(metrics, loso, min_recall=0.85) == "xgboost"


def test_leave_one_site_out_holds_each_site_out_once() -> None:
    frame = synthetic_frame()
    candidate = make_candidate(frame)

    per_site, pooled = leave_one_site_out(candidate, frame)

    assert set(per_site["site"]) == set(frame["source_site"].unique())
    assert per_site["n"].sum() == len(frame)
    assert pooled["n"] == len(frame)
    assert pooled["tn"] + pooled["fp"] + pooled["fn"] + pooled["tp"] == len(frame)
    assert 0.0 <= pooled["roc_auc"] <= 1.0


def test_global_importance_is_ranked() -> None:
    rng = np.random.default_rng(0)
    values = pd.DataFrame(rng.normal(size=(10, 3)), columns=["a", "b", "c"])

    importance = global_importance(values, "logistic")

    assert list(importance["rank"]) == [1, 2, 3]
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    assert (importance["family"] == "logistic").all()


def test_shap_values_align_with_transformed_feature_names() -> None:
    frame = synthetic_frame(40)
    pipeline = fitted_pipeline(frame)

    values = shap_values(pipeline, frame[list(FEATURE_COLUMNS)])

    assert values.shape == (40, len(feature_names(pipeline)))
    assert list(values.columns) == feature_names(pipeline)
    assert np.isfinite(values.to_numpy()).all()


def test_error_rows_separate_false_negatives_from_false_positives() -> None:
    test_frame = synthetic_frame(40).drop(columns="target")
    predictions = pd.DataFrame(
        {
            "family": "logistic",
            "test_index": np.arange(40),
            "clean_id": np.arange(1, 41),
            "source_site": test_frame["source_site"],
            "y_true": np.tile([1, 0], 20),
            "y_score": np.tile([0.2, 0.9], 20),
            "y_pred": np.tile([0, 1], 20),
        }
    )

    errors = error_rows(predictions, test_frame.assign(target=np.tile([1, 0], 20)))

    assert len(errors) == 40
    assert errors["error"].iloc[0] == "false_negative"
    assert errors.iloc[0]["y_true"] == 1
    assert "oldpeak" in errors.columns


def test_metadata_is_json_serialisable() -> None:
    frame = synthetic_frame(40)
    candidate = make_candidate(frame)

    payload = metadata_payload(
        candidate,
        train_rows=30,
        full_rows=40,
        test_metrics={"roc_auc": np.float64(0.9), "recall": 0.93},
        loso_metrics={"roc_auc": 0.87},
        min_recall=0.85,
    )

    encoded = json.dumps(to_jsonable(payload))
    restored = json.loads(encoded)

    assert restored["family"] == "logistic"
    assert restored["threshold"] == 0.4
    assert restored["trained_on"]["rows"] == 40
    assert "not a medical device" in restored["disclaimer"]


def test_plots_write_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 60)
    scores = np.clip(truth * 0.4 + rng.normal(0.3, 0.2, 60), 0, 1)
    predictions = pd.DataFrame(
        {
            "family": "logistic",
            "y_true": truth,
            "y_score": scores,
            "y_pred": (scores >= 0.4).astype(int),
        }
    )

    confusion_path = tmp_path / "confusion.png"
    curves_path = tmp_path / "curves.png"
    plot_confusion(predictions, confusion_path)
    plot_curves(predictions, curves_path)

    assert confusion_path.stat().st_size > 0
    assert curves_path.stat().st_size > 0


@requires_db
def test_phase5_artifacts_are_recorded() -> None:
    with SessionLocal() as session:
        tested = session.scalars(select(ModelRun).where(ModelRun.run_tag.like("phase4:%"))).all()
        loso = session.scalars(select(ModelRun).where(ModelRun.run_tag.like("phase5:loso-%"))).all()

    if not loso:  # evaluation has not been run in this environment
        pytest.skip("run `make evaluate` first")

    assert {row.run_tag for row in loso} == {
        "phase5:loso-logistic",
        "phase5:loso-random_forest",
        "phase5:loso-xgboost",
    }
    assert all(row.test_metrics is not None for row in tested)
    assert all(row.test_metrics is None for row in loso)
    assert all(row.cv_metrics["roc_auc"] > 0.5 for row in loso)


@requires_db
def test_candidates_load_with_their_thresholds() -> None:
    if not (Path("models") / "phase4_logistic.joblib").exists():
        pytest.skip("run `make tune` first")

    candidates = load_candidates()

    assert [candidate.family for candidate in candidates] == [
        "logistic",
        "random_forest",
        "xgboost",
    ]
    assert all(0.0 < candidate.threshold < 0.5 for candidate in candidates)
