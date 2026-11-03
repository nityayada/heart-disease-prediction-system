"""Pydantic schemas for the prediction form and the JSON API.

Ranges come from the PRD (FR-16, FR-17) and are deliberately slightly wider
than the training data where clinically sensible. The three high-missingness
fields — ``chol``, ``ca`` and ``thal`` — are optional: the pipeline imputes them
and treats missingness as signal, so the form should not force a guess.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.features import FEATURE_COLUMNS

_INTEGER = re.compile(r"[+-]?\d+")

DISCLAIMER = (
    "This is an educational demonstration trained on a small, decades-old "
    "public dataset. It is not a medical device and must not be used for "
    "diagnosis, treatment or any clinical decision. Always consult a clinician."
)

RiskLevel = Literal["low", "medium", "high"]


class PatientInput(BaseModel):
    """One patient's clinical measurements, exactly the model's inputs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    age: int = Field(..., ge=18, le=100, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="0 = female, 1 = male")
    cp: Literal[1, 2, 3, 4] = Field(..., description="Chest pain type")
    trestbps: float = Field(..., ge=80, le=250, description="Resting systolic BP (mm Hg)")
    chol: float | None = Field(
        default=None, ge=100, le=600, description="Serum cholesterol (mg/dl)"
    )
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(..., description="Resting ECG result")
    thalach: float = Field(..., ge=60, le=220, description="Maximum heart rate achieved (bpm)")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina")
    oldpeak: float = Field(
        ..., ge=-3.0, le=7.0, description="ST depression induced by exercise relative to rest"
    )
    slope: Literal[1, 2, 3] = Field(..., description="Slope of the peak exercise ST segment")
    ca: Literal[0, 1, 2, 3] | None = Field(
        default=None, description="Major vessels coloured by fluoroscopy"
    )
    thal: Literal[3, 6, 7] | None = Field(default=None, description="Thalassemia result")

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric_strings(cls, data: Any) -> Any:
        """Turn form values like ``"3"`` into ``3`` before literal validation.

        Pydantic does not coerce strings for ``Literal[int, ...]`` fields, and
        HTML forms always deliver strings. Blank values become ``None`` so the
        optional fields stay missing instead of failing.
        """
        if not isinstance(data, dict):
            return data
        coerced: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, str):
                text = value.strip()
                if text == "":
                    coerced[key] = None
                elif _INTEGER.fullmatch(text):
                    coerced[key] = int(text)
                else:
                    coerced[key] = text
            else:
                coerced[key] = value
        return coerced

    def to_features(self) -> dict[str, float | int | None]:
        """Return the 13 model inputs in the order the pipeline expects."""
        values = self.model_dump()
        return {name: values[name] for name in FEATURE_COLUMNS}


class FactorOut(BaseModel):
    """One grouped SHAP contribution, in clinical language."""

    feature: str
    label: str
    detail: str
    contribution: float
    direction: Literal["increases", "decreases"]


class ModelInfo(BaseModel):
    """Provenance shown next to every prediction."""

    model_name: str
    family: str
    threshold: float
    holdout_recall: float | None = None
    holdout_roc_auc: float | None = None
    trained_rows: int | None = None


class PredictionResponse(BaseModel):
    """The JSON contract of ``POST /predict``."""

    probability: float = Field(..., ge=0.0, le=1.0)
    percent: float = Field(..., ge=0.0, le=100.0)
    risk_level: RiskLevel
    threshold: float = Field(..., ge=0.0, le=1.0)
    positive: bool
    factors: list[FactorOut]
    model: ModelInfo
    disclaimer: str = DISCLAIMER
