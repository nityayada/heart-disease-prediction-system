"""Tests for the preprocessing pipeline.

The most important test here is ``test_imputer_is_fitted_on_training_data_only``:
it is the guard against the leakage the whole project is organised around.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MISSING_CATEGORY,
    NUMERIC_FEATURES,
    build_categorical_imputer,
    build_numeric_imputer,
    build_pipeline,
    build_preprocessor,
    feature_matrix,
    feature_names,
    missing_indicator_names,
)


def make_features(rows: list[dict[str, object]]) -> pd.DataFrame:
    base: dict[str, object] = {
        "age": 55.0,
        "trestbps": 130.0,
        "chol": 240.0,
        "thalach": 150.0,
        "oldpeak": 1.0,
        "sex": 1,
        "cp": 4,
        "fbs": 0,
        "restecg": 2,
        "exang": 0,
        "slope": 2,
        "ca": 0,
        "thal": 3,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_feature_groups_partition_the_predictors() -> None:
    assert len(NUMERIC_FEATURES) == 5
    assert len(CATEGORICAL_FEATURES) == 8
    assert set(FEATURE_COLUMNS) == set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    assert len(set(FEATURE_COLUMNS)) == 13


def test_feature_matrix_selects_and_orders_columns() -> None:
    frame = make_features([{}]).assign(target=0, extra=1)
    matrix = feature_matrix(frame)
    assert list(matrix.columns) == list(FEATURE_COLUMNS)
    assert "target" not in matrix.columns


def test_feature_matrix_raises_on_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing feature columns"):
        feature_matrix(make_features([{}]).drop(columns=["chol"]))


@pytest.mark.parametrize("strategy", ["median", "knn", "iterative"])
def test_every_imputer_builds_a_working_pipeline(strategy: str) -> None:
    features = make_features([{"chol": None}, {"chol": 200.0}, {}, {}])
    target = pd.Series([1, 0, 1, 0])

    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000), numeric_imputer=strategy, add_indicators=True
    )
    pipeline.fit(features, target)

    probabilities = pipeline.predict_proba(features)[:, 1]
    assert probabilities.shape == (4,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_imputer_is_fitted_on_training_data_only() -> None:
    """A missing value must be filled with the TRAIN median, never the combined one."""
    train = pd.DataFrame({"age": [10.0, 20.0]})  # median 15
    test = pd.DataFrame({"age": [np.nan]})  # combined median would be 15 too

    imputer = build_numeric_imputer("median")
    imputer.fit(train)
    filled = imputer.transform(test)

    assert filled[0, 0] == pytest.approx(15.0)

    # Use a test value that would move the combined median, to prove the point.
    train = pd.DataFrame({"age": [10.0, 20.0]})
    test = pd.DataFrame({"age": [np.nan, 1000.0]})
    imputer = build_numeric_imputer("median")
    imputer.fit(train)
    filled = imputer.transform(test)
    assert filled[0, 0] == pytest.approx(15.0)
    assert filled[0, 0] != pytest.approx(np.median([10.0, 20.0, 1000.0]))


def test_numeric_indicators_appear_when_requested() -> None:
    features = make_features([{"chol": None}, {"chol": 200.0}, {}, {}])
    pipeline = build_pipeline(DummyClassifier(), add_indicators=True)
    pipeline.fit(features, pd.Series([0, 1, 0, 1]))

    indicators = [name for name in feature_names(pipeline) if "indicator" in str(name).lower()]
    assert indicators


def test_numeric_indicators_are_absent_when_not_requested() -> None:
    features = make_features([{"chol": None}, {"chol": 200.0}, {}, {}])
    pipeline = build_pipeline(DummyClassifier(), add_indicators=False)
    pipeline.fit(features, pd.Series([0, 1, 0, 1]))

    names = feature_names(pipeline)
    assert not [name for name in names if "indicator" in str(name).lower()]
    assert not missing_indicator_names(pipeline)


def test_categorical_missingness_becomes_its_own_level() -> None:
    features = make_features([{"ca": None}, {"ca": 1}, {"ca": 2}])
    pipeline = build_pipeline(DummyClassifier(), add_indicators=True)
    pipeline.fit(features, pd.Series([0, 1, 1]))

    assert any(MISSING_CATEGORY in str(name) for name in feature_names(pipeline))


def test_categorical_imputer_without_indicators_uses_most_frequent() -> None:
    features = make_features([{"ca": None}, {"ca": 2}, {"ca": 2}])
    pipeline = build_pipeline(DummyClassifier(), add_indicators=False)
    pipeline.fit(features, pd.Series([0, 1, 1]))

    assert not any(MISSING_CATEGORY in str(name) for name in feature_names(pipeline))


def test_unseen_category_does_not_crash_the_pipeline() -> None:
    train = make_features([{"cp": 1}, {"cp": 2}, {"cp": 1}])
    unseen = make_features([{"cp": 4}])

    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(train, pd.Series([0, 1, 0]))

    assert pipeline.predict_proba(unseen).shape == (1, 2)


def test_preprocessor_accepts_mixed_dtypes_from_form_input() -> None:
    """The web app will hand over Python ints and None; the pipeline must cope."""
    train = make_features([{}, {}])
    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(train, pd.Series([0, 1]))

    form_row = pd.DataFrame(
        [
            {
                "age": 61,
                "trestbps": 145,
                "chol": 250,
                "thalach": 160,
                "oldpeak": 0.8,
                "sex": 1,
                "cp": 3,
                "fbs": 0,
                "restecg": 1,
                "exang": 0,
                "slope": 2,
                "ca": None,
                "thal": 7,
            }
        ]
    )
    assert pipeline.predict_proba(form_row).shape == (1, 2)


def test_missing_category_constant_is_not_a_real_code() -> None:
    assert MISSING_CATEGORY not in {"0", "1", "2", "3", "4", "6", "7"}


def test_categorical_imputer_is_configurable() -> None:
    assert isinstance(build_categorical_imputer(True), SimpleImputer)
    assert build_categorical_imputer(True).fill_value == MISSING_CATEGORY
    assert build_categorical_imputer(False).strategy == "most_frequent"


def test_preprocessor_output_is_dense() -> None:
    features = make_features([{}, {}])
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    assert transformed.shape[0] == 2
    assert transformed.dtype == np.float64 or transformed.dtype == np.float32


def test_unknown_imputer_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown imputer"):
        build_numeric_imputer("magic")  # type: ignore[arg-type]
