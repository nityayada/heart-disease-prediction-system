"""Tests for risk banding, SHAP aggregation and model loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.predictor import (
    FEATURE_LABELS,
    Predictor,
    _describe,
    feature_for_column,
    load_predictor,
    risk_level,
)
from app.schemas import PatientInput
from src.config import BEST_PIPELINE_PATH, MODEL_METADATA_PATH, RANDOM_SEED
from src.features import FEATURE_COLUMNS, build_pipeline, feature_names

VALID = {
    "age": 61,
    "sex": 1,
    "cp": 3,
    "trestbps": 145,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 160,
    "exang": 0,
    "oldpeak": 0.8,
    "slope": 2,
    "ca": 0,
    "thal": 7,
}


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.00, "low"),
        (0.20, "low"),
        (0.204, "low"),
        (0.205, "medium"),
        (0.40, "medium"),
        (0.41, "high"),
        (0.90, "high"),
        (1.00, "high"),
    ],
)
def test_risk_level_is_tied_to_the_threshold(probability: float, expected: str) -> None:
    assert risk_level(probability, threshold=0.41) == expected


def test_risk_bands_scale_with_a_different_threshold() -> None:
    assert risk_level(0.49, threshold=0.60) == "medium"
    assert risk_level(0.59, threshold=0.60) == "medium"
    assert risk_level(0.60, threshold=0.60) == "high"
    assert risk_level(0.29, threshold=0.60) == "low"


@pytest.mark.parametrize(
    ("column", "feature"),
    [
        ("age", "age"),
        ("chol", "chol"),
        ("missingindicator_chol", "chol"),
        ("sex_1", "sex"),
        ("cp_4", "cp"),
        ("thal___missing__", "thal"),
        ("ca_3", "ca"),
    ],
)
def test_transformed_columns_map_back_to_features(column: str, feature: str) -> None:
    assert feature_for_column(column) == feature


def test_unknown_column_is_rejected() -> None:
    with pytest.raises(ValueError, match="Cannot map"):
        feature_for_column("source_site_cleveland")


def test_describe_uses_clinical_language() -> None:
    assert _describe("cp", 4) == "asymptomatic"
    assert _describe("sex", 0) == "female"
    assert _describe("age", 61) == "61 years"
    assert _describe("trestbps", 145) == "145 mm Hg"
    assert _describe("chol", None) == "not recorded"


def test_every_feature_has_a_label() -> None:
    assert set(FEATURE_LABELS) == set(FEATURE_COLUMNS)


def synthetic_frame(n: int = 90, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.integers(35, 80, n).astype(float),
            "trestbps": rng.integers(100, 180, n).astype(float),
            "chol": rng.integers(150, 320, n).astype(float),
            "thalach": rng.integers(100, 190, n).astype(float),
            "oldpeak": rng.uniform(0, 3, n),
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
    score = frame["oldpeak"] + (frame["age"] > 55) * 0.4 + rng.normal(0, 0.2, n)
    target = (score > 1.4).astype(int)
    frame["target"] = target
    return frame


@pytest.fixture(scope="module")
def fitted_predictor() -> Predictor:
    frame = synthetic_frame().sample(frac=1.0, random_state=RANDOM_SEED)
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), add_indicators=True)
    pipeline.fit(frame[list(FEATURE_COLUMNS)], frame["target"])
    metadata = {
        "model_name": "LogisticRegression",
        "family": "logistic",
        "threshold": 0.41,
        "features": list(FEATURE_COLUMNS),
        "reported_test_metrics": {"recall": 0.93, "roc_auc": 0.935},
        "trained_on": {"rows": len(frame)},
    }
    return Predictor(pipeline=pipeline, metadata=metadata, background=frame[list(FEATURE_COLUMNS)])


def test_predictor_returns_probability_and_band(fitted_predictor: Predictor) -> None:
    result = fitted_predictor.predict(PatientInput.model_validate(VALID))

    assert 0.0 <= result.probability <= 1.0
    assert result.risk_level in {"low", "medium", "high"}
    assert result.threshold == 0.41
    assert result.positive is (result.probability >= 0.41)
    assert result.percent == round(result.probability * 100, 1)


def test_predictor_groups_shap_to_at_most_five_factors(fitted_predictor: Predictor) -> None:
    result = fitted_predictor.predict(PatientInput.model_validate(VALID))

    assert 1 <= len(result.factors) <= 5
    assert all(factor.feature in FEATURE_COLUMNS for factor in result.factors)
    assert {factor.direction for factor in result.factors} <= {"increases", "decreases"}
    magnitudes = [abs(factor.contribution) for factor in result.factors]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_predictor_copes_with_missing_optional_values(fitted_predictor: Predictor) -> None:
    payload = {key: value for key, value in VALID.items() if key not in {"chol", "ca", "thal"}}
    result = fitted_predictor.predict(PatientInput.model_validate(payload))

    assert 0.0 <= result.probability <= 1.0
    details = {factor.feature: factor.detail for factor in result.factors}
    assert all(detail != "" for detail in details.values())


def test_predictor_model_info_comes_from_metadata(fitted_predictor: Predictor) -> None:
    info = fitted_predictor.model_info()

    assert info.model_name == "LogisticRegression"
    assert info.threshold == 0.41
    assert info.holdout_recall == pytest.approx(0.93)
    assert info.trained_rows == 90


def test_metadata_feature_mismatch_is_fatal(fitted_predictor: Predictor) -> None:
    with pytest.raises(ValueError, match="features do not match"):
        Predictor(
            pipeline=fitted_predictor.pipeline,
            metadata={"threshold": 0.41, "features": ["age", "sex"]},
        )


def test_load_predictor_reports_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make evaluate"):
        load_predictor(model_path=tmp_path / "missing.joblib", use_background=False)


def test_load_predictor_round_trips_saved_metadata(
    tmp_path: Path, fitted_predictor: Predictor
) -> None:
    import joblib

    model_path = tmp_path / "pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(fitted_predictor.pipeline, model_path)
    metadata_path.write_text(json.dumps(fitted_predictor.metadata), encoding="utf-8")

    loaded = load_predictor(
        model_path=model_path, metadata_path=metadata_path, use_background=False
    )
    result = loaded.predict(PatientInput.model_validate(VALID))
    assert 0.0 <= result.probability <= 1.0


@pytest.mark.skipif(
    not BEST_PIPELINE_PATH.exists() or not MODEL_METADATA_PATH.exists(),
    reason="run `make evaluate` to produce the deployment artifacts",
)
def test_deployed_pipeline_scores_a_known_patient() -> None:
    predictor = load_predictor(use_background=False)
    result = predictor.predict(PatientInput.model_validate(VALID))

    assert predictor.threshold == pytest.approx(0.41)
    assert 0.0 <= result.probability <= 1.0
    assert len(result.factors) == 5
    assert feature_names(predictor.pipeline)
