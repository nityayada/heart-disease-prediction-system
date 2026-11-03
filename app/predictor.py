"""Model loading, risk banding and per-patient explanations.

The app loads the pipeline once at startup. Everything else is request-local:
the patient row is passed through the saved preprocessing pipeline, scored, and
explained with SHAP. Contributions are aggregated back to the 13 original
features, so the page can say "chest pain type: asymptomatic" instead of
"cp_4".
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from app.schemas import FactorOut, ModelInfo, PatientInput
from src.config import (
    BEST_PIPELINE_PATH,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
)
from src.features import FEATURE_COLUMNS, feature_names
from src.splits import load_modelling_frame

logger = logging.getLogger(__name__)

# "High" is the validated decision threshold; "medium" is the lower half of the
# band below it. Keeping the boundary tied to the model prevents the UI from
# drifting away from the model that was actually evaluated.
MEDIUM_BAND = 0.5
MAX_FACTORS = 5
BACKGROUND_ROWS = 200

FEATURE_LABELS: dict[str, str] = {
    "age": "Age",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "thalach": "Maximum heart rate",
    "oldpeak": "ST depression (oldpeak)",
    "sex": "Sex",
    "cp": "Chest pain type",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG",
    "exang": "Exercise-induced angina",
    "slope": "ST segment slope",
    "ca": "Major vessels coloured",
    "thal": "Thalassemia",
}

LEVEL_LABELS: dict[str, dict[int, str]] = {
    "sex": {0: "female", 1: "male"},
    "cp": {
        1: "typical angina",
        2: "atypical angina",
        3: "non-anginal pain",
        4: "asymptomatic",
    },
    "fbs": {0: "120 mg/dl or below", 1: "above 120 mg/dl"},
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "no", 1: "yes"},
    "slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
    "ca": {0: "none", 1: "one", 2: "two", 3: "three"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
}

UNITS: dict[str, str] = {
    "age": "years",
    "trestbps": "mm Hg",
    "chol": "mg/dl",
    "thalach": "bpm",
    "oldpeak": "mm",
}

CATEGORICAL_FEATURES: frozenset[str] = frozenset(LEVEL_LABELS)


@dataclass(frozen=True)
class Prediction:
    """A scored patient, ready for either the HTML page or the JSON API."""

    probability: float
    risk_level: str
    threshold: float
    positive: bool
    factors: tuple[FactorOut, ...]

    @property
    def percent(self) -> float:
        return round(self.probability * 100, 1)


def risk_level(probability: float, threshold: float) -> str:
    """Map a probability to low / medium / high using the validated threshold."""
    if probability >= threshold:
        return "high"
    if probability >= threshold * MEDIUM_BAND:
        return "medium"
    return "low"


def feature_for_column(column: str) -> str:
    """Map a transformed column back to its original feature.

    ``cp_4`` and ``thal___missing__`` both belong to ``cp`` and ``thal``;
    ``missingindicator_chol`` belongs to ``chol``.
    """
    if column.startswith("missingindicator_"):
        feature = column.removeprefix("missingindicator_")
    else:
        feature = next(
            (name for name in FEATURE_COLUMNS if column == name or column.startswith(f"{name}_")),
            None,
        )
    if feature is None or feature not in FEATURE_COLUMNS:
        raise ValueError(f"Cannot map transformed column {column!r} to a feature")
    return feature


def _describe(feature: str, value: float | int | None) -> str:
    """Human-readable value for the factor list."""
    if value is None:
        return "not recorded"
    if feature in CATEGORICAL_FEATURES:
        return LEVEL_LABELS[feature].get(int(value), str(value))
    unit = UNITS.get(feature)
    return f"{value:g} {unit}" if unit else f"{value:g}"


class Predictor:
    """The saved pipeline plus everything needed to explain one patient."""

    def __init__(
        self,
        pipeline: Any,
        metadata: dict[str, Any],
        background: pd.DataFrame | None = None,
    ) -> None:
        declared = list(metadata.get("features", []))
        if declared and declared != list(FEATURE_COLUMNS):
            raise ValueError(
                "model metadata features do not match the pipeline inputs: "
                f"{declared} != {list(FEATURE_COLUMNS)}"
            )

        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = float(metadata["threshold"])
        self.feature_names = feature_names(pipeline)
        self._preprocessor = pipeline.named_steps["preprocess"]
        self._model = pipeline.named_steps["model"]
        self._explainer = self._build_explainer(background)

    def _build_explainer(self, background: pd.DataFrame | None) -> Any:
        try:
            if isinstance(self._model, LogisticRegression):
                if background is None:
                    masker = np.zeros((1, len(self.feature_names)))
                else:
                    masker = self._preprocessor.transform(background[list(FEATURE_COLUMNS)])
                return shap.LinearExplainer(self._model, masker, feature_names=self.feature_names)
            return shap.TreeExplainer(self._model, feature_names=self.feature_names)
        except Exception:  # noqa: BLE001 - explanation must never block prediction
            logger.warning("SHAP explainer unavailable; using coefficient fallback", exc_info=True)
            return None

    def _contributions(self, features: pd.DataFrame) -> np.ndarray:
        transformed = np.asarray(self._preprocessor.transform(features))
        if self._explainer is not None:
            values = self._explainer.shap_values(transformed)
            array = np.asarray(values[1] if isinstance(values, list) else values)
            if array.ndim == 3:  # (rows, features, classes)
                array = array[:, :, 1]
            return array[0]

        coefficients = getattr(self._model, "coef_", None)
        if coefficients is None:
            return np.zeros(len(self.feature_names))
        return transformed[0] * coefficients[0]

    def _group(self, contributions: np.ndarray, patient: PatientInput) -> list[FactorOut]:
        totals = dict.fromkeys(FEATURE_COLUMNS, 0.0)
        for column, value in zip(self.feature_names, contributions, strict=True):
            totals[feature_for_column(column)] += float(value)

        values = patient.to_features()
        factors = [
            FactorOut(
                feature=feature,
                label=FEATURE_LABELS[feature],
                detail=_describe(feature, values[feature]),
                contribution=round(total, 4),
                direction="increases" if total >= 0 else "decreases",
            )
            for feature, total in totals.items()
        ]
        factors.sort(key=lambda factor: abs(factor.contribution), reverse=True)
        return factors[:MAX_FACTORS]

    def predict(self, patient: PatientInput) -> Prediction:
        """Score one patient and return the probability, band and explanations."""
        features = pd.DataFrame([patient.to_features()], columns=list(FEATURE_COLUMNS))
        probability = float(self.pipeline.predict_proba(features)[0, 1])
        factors = self._group(self._contributions(features), patient)

        return Prediction(
            probability=probability,
            risk_level=risk_level(probability, self.threshold),
            threshold=self.threshold,
            positive=probability >= self.threshold,
            factors=tuple(factors),
        )

    def model_info(self) -> ModelInfo:
        metrics = self.metadata.get("reported_test_metrics") or {}
        trained_on = self.metadata.get("trained_on") or {}
        return ModelInfo(
            model_name=str(self.metadata.get("model_name", "unknown")),
            family=str(self.metadata.get("family", "unknown")),
            threshold=self.threshold,
            holdout_recall=_optional_float(metrics.get("recall")),
            holdout_roc_auc=_optional_float(metrics.get("roc_auc")),
            trained_rows=_optional_int(trained_on.get("rows")),
        )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def build_background(limit: int = BACKGROUND_ROWS) -> pd.DataFrame | None:
    """A sample of real rows for the SHAP masker; usually ~100 ms at startup."""
    try:
        frame = load_modelling_frame()
    except Exception:  # noqa: BLE001 - the app still works with a zero masker
        logger.warning("could not load SHAP background from the database", exc_info=True)
        return None

    sample = frame.sample(n=min(limit, len(frame)), random_state=RANDOM_SEED)
    return sample[list(FEATURE_COLUMNS)]


def load_predictor(
    model_path: Path = BEST_PIPELINE_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    use_background: bool = True,
) -> Predictor:
    """Load the pipeline that ``make evaluate`` saved."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} is missing; run `make evaluate` before starting the app"
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} is missing; run `make evaluate` before starting the app"
        )

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    background = build_background() if use_background else None
    return Predictor(pipeline=pipeline, metadata=metadata, background=background)
