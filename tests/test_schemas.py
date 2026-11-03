"""Tests for the Pydantic request/response contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import DISCLAIMER, PatientInput, PredictionResponse
from src.features import FEATURE_COLUMNS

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


@pytest.fixture
def valid_payload() -> dict[str, object]:
    return dict(VALID)


def test_valid_patient_keeps_model_column_order(valid_payload: dict[str, object]) -> None:
    patient = PatientInput.model_validate(valid_payload)
    features = patient.to_features()

    assert tuple(features) == FEATURE_COLUMNS
    assert features["age"] == 61
    assert features["thal"] == 7


def test_optional_fields_default_to_missing(valid_payload: dict[str, object]) -> None:
    for field in ("chol", "ca", "thal"):
        payload = {key: value for key, value in valid_payload.items() if key != field}
        patient = PatientInput.model_validate(payload)
        assert patient.to_features()[field] is None


def test_explicit_null_is_allowed_for_optional_fields(valid_payload: dict[str, object]) -> None:
    patient = PatientInput.model_validate({**valid_payload, "chol": None, "ca": None, "thal": None})
    assert patient.chol is None
    assert patient.ca is None
    assert patient.thal is None


def test_inclusive_boundaries_are_accepted(valid_payload: dict[str, object]) -> None:
    PatientInput.model_validate(
        {**valid_payload, "age": 18, "trestbps": 80, "chol": 100, "thalach": 60, "oldpeak": -3.0}
    )
    PatientInput.model_validate(
        {**valid_payload, "age": 100, "trestbps": 250, "chol": 600, "thalach": 220, "oldpeak": 7.0}
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", 17),
        ("age", 101),
        ("trestbps", 79),
        ("chol", 99),
        ("thalach", 221),
        ("oldpeak", 7.1),
        ("sex", 2),
        ("cp", 0),
        ("cp", 5),
        ("restecg", 3),
        ("slope", 0),
        ("ca", 4),
        ("thal", 4),
    ],
)
def test_out_of_range_values_are_rejected(
    valid_payload: dict[str, object], field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        PatientInput.model_validate({**valid_payload, field: value})


def test_missing_required_field_is_rejected(valid_payload: dict[str, object]) -> None:
    payload = {key: value for key, value in valid_payload.items() if key != "thalach"}
    with pytest.raises(ValidationError):
        PatientInput.model_validate(payload)


def test_extra_fields_are_rejected(valid_payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PatientInput.model_validate({**valid_payload, "source_site": "cleveland"})


def test_strings_are_stripped_and_coerced(valid_payload: dict[str, object]) -> None:
    patient = PatientInput.model_validate({**valid_payload, "age": " 61 ", "sex": "1"})
    assert patient.age == 61
    assert patient.sex == 1


def test_response_requires_probability_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        PredictionResponse(
            probability=1.2,
            percent=120,
            risk_level="high",
            threshold=0.41,
            positive=True,
            factors=[],
            model={  # type: ignore[arg-type]
                "model_name": "stub",
                "family": "logistic",
                "threshold": 0.41,
            },
        )


def test_disclaimer_mentions_medical_limits() -> None:
    assert "not a medical device" in DISCLAIMER
    assert "clinician" in DISCLAIMER
