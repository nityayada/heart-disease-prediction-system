"""Feature groups and the preprocessing pipeline.

Imputation and scaling live inside the pipeline so they are fitted on training
data only. Nothing here reads data directly: callers pass a frame, which keeps
the module pure and testable without a database.

The pipeline has two branches:

* numeric — impute (median / KNN / iterative) then standardise;
* categorical — fill with the most frequent value, or with an explicit
  ``__missing__`` level when missing indicators are requested, then one-hot
  encode with ``handle_unknown="ignore"`` so unseen codes at prediction time do
  not crash the app.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 - registers the imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED

NUMERIC_FEATURES: tuple[str, ...] = ("age", "trestbps", "chol", "thalach", "oldpeak")
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
)
FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Explicit level used when categorical missingness should be visible to the model.
MISSING_CATEGORY = "__missing__"
KNN_NEIGHBOURS = 5

ImputerName = Literal["median", "knn", "iterative"]


def build_numeric_imputer(
    strategy: ImputerName = "median", add_indicator: bool = False
) -> BaseEstimator:
    """Return the numeric imputer for a named strategy."""
    if strategy == "median":
        transformer: BaseEstimator = SimpleImputer(strategy="median", add_indicator=add_indicator)
    elif strategy == "knn":
        transformer = KNNImputer(n_neighbors=KNN_NEIGHBOURS, add_indicator=add_indicator)
    elif strategy == "iterative":
        transformer = IterativeImputer(
            random_state=RANDOM_SEED, max_iter=10, add_indicator=add_indicator
        )
    else:  # pragma: no cover - guarded by the Literal type
        raise ValueError(f"Unknown imputer strategy: {strategy!r}")
    return transformer


def _as_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert categorical values to strings while preserving missing values.

    OneHotEncoder requires a single dtype across a column, and the imputers need
    to be able to insert a ``__missing__`` level. Stringifying inside the
    pipeline means callers can pass Int64, float, str or NaN and still get the
    same encoding — important for the web app, which builds its row from form
    input.
    """
    converted = frame.copy()
    for column in converted.columns:
        present = converted[column].notna()
        converted[column] = converted[column].astype("string").astype(object)
        converted.loc[~present, column] = np.nan
    return converted


def build_categorical_imputer(add_indicator: bool = False) -> BaseEstimator:
    """Return the categorical imputer.

    With indicators on, missing values get their own ``__missing__`` level, which
    the encoder turns into a feature column. Without them, the most frequent
    value is used and no trace of the gap remains.
    """
    if add_indicator:
        return SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)
    return SimpleImputer(strategy="most_frequent")


def build_preprocessor(
    numeric_imputer: ImputerName = "median", add_indicators: bool = False
) -> ColumnTransformer:
    """Assemble the full preprocessing transformer."""
    numeric = Pipeline(
        steps=[
            ("impute", build_numeric_imputer(numeric_imputer, add_indicator=add_indicators)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("stringify", FunctionTransformer(_as_strings, feature_names_out="one-to-one")),
            ("impute", build_categorical_imputer(add_indicator=add_indicators)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_FEATURES)),
            ("cat", categorical, list(CATEGORICAL_FEATURES)),
        ],
        verbose_feature_names_out=False,
        remainder="drop",
    )


def build_pipeline(
    estimator: BaseEstimator,
    numeric_imputer: ImputerName = "median",
    add_indicators: bool = False,
) -> Pipeline:
    """Wrap an estimator with the preprocessing pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_imputer, add_indicators)),
            ("model", estimator),
        ]
    )


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the 13 model inputs, preserving column order."""
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Frame is missing feature columns: {sorted(missing)}")
    return frame[list(FEATURE_COLUMNS)]


def feature_names(pipeline: Pipeline) -> list[str]:
    """Output column names after preprocessing (useful for SHAP in Phase 5)."""
    preprocessor = pipeline.named_steps["preprocess"]
    return list(preprocessor.get_feature_names_out())


def missing_indicator_names(pipeline: Pipeline) -> list[str]:
    """Names of the columns that exist only because a value was missing."""
    return [
        name
        for name in feature_names(pipeline)
        if "indicator" in name or MISSING_CATEGORY in str(name)
    ]
