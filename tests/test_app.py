"""Tests for the FastAPI routes, payload parsing and prediction logging."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.main import create_app
from app.predictor import Prediction
from app.schemas import DISCLAIMER, FactorOut, ModelInfo
from src.config import BEST_PIPELINE_PATH, MODEL_METADATA_PATH
from src.db.models import Prediction as PredictionRow
from src.db.session import SessionLocal
from tests.conftest import requires_db

FORM = {
    "age": "61",
    "sex": "1",
    "cp": "3",
    "trestbps": "145",
    "chol": "250",
    "fbs": "0",
    "restecg": "1",
    "thalach": "160",
    "exang": "0",
    "oldpeak": "0.8",
    "slope": "2",
    "ca": "0",
    "thal": "7",
}

FACTORS = (
    FactorOut(
        feature="cp",
        label="Chest pain type",
        detail="asymptomatic",
        contribution=0.52,
        direction="increases",
    ),
    FactorOut(
        feature="thalach",
        label="Maximum heart rate",
        detail="160 bpm",
        contribution=-0.31,
        direction="decreases",
    ),
)


class StubPredictor:
    """A predictor with fixed output so API tests do not need the real model."""

    threshold = 0.41
    metadata = {"run_tag": "test:stub"}

    def predict(self, patient) -> Prediction:  # noqa: ANN001 - mirrors the real signature
        assert patient.age == 61
        return Prediction(
            probability=0.72,
            risk_level="high",
            threshold=0.41,
            positive=True,
            factors=FACTORS,
        )

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model_name="StubLogistic",
            family="logistic",
            threshold=0.41,
            holdout_recall=0.93,
            holdout_roc_auc=0.935,
            trained_rows=918,
        )


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app(predictor=StubPredictor())) as test_client:
        yield test_client


def test_index_shows_form_units_and_disclaimer(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    body = response.text
    assert 'name="age"' in body
    assert 'name="chol"' in body
    assert "mm Hg" in body
    assert "mg/dl" in body
    assert "optional" in body.lower()
    assert DISCLAIMER in body


def test_index_marks_high_missingness_fields_optional(client: TestClient) -> None:
    body = client.get("/").text

    for field in ("chol", "ca", "thal"):
        start = body.index(f'<label for="{field}">')
        label = body[start : body.index("</label>", start)]
        assert "optional" in label.lower()


def test_health_reports_model_and_database(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["threshold"] == 0.41
    assert isinstance(body["database"], bool)


def test_predict_returns_html_by_default(client: TestClient) -> None:
    response = client.post("/predict", data=FORM)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "72.0" in body
    assert "High risk" in body
    assert "What pushed this estimate" in body
    assert "Chest pain type" in body
    assert DISCLAIMER in body


def test_predict_returns_json_with_format_parameter(client: TestClient) -> None:
    response = client.post("/predict", data=FORM, params={"format": "json"})

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(0.72)
    assert body["percent"] == pytest.approx(72.0)
    assert body["risk_level"] == "high"
    assert body["positive"] is True
    assert len(body["factors"]) == 2
    assert body["model"]["model_name"] == "StubLogistic"
    assert body["disclaimer"] == DISCLAIMER


def test_predict_accepts_a_raw_json_body(client: TestClient) -> None:
    payload = {key: int(value) if value.isdigit() else value for key, value in FORM.items()}
    payload["ca"] = None
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_predict_honours_json_accept_header(client: TestClient) -> None:
    response = client.post("/predict", data=FORM, headers={"accept": "application/json"})

    assert response.status_code == 200
    assert response.json()["risk_level"] == "high"


def test_blank_optional_fields_are_treated_as_missing(client: TestClient) -> None:
    payload = {**FORM, "chol": "", "ca": "", "thal": ""}
    response = client.post("/predict", data=payload, params={"format": "json"})

    assert response.status_code == 200


def test_invalid_form_rerenders_with_field_errors(client: TestClient) -> None:
    response = client.post("/predict", data={**FORM, "age": "12"})

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Check the form" in body
    assert "Age" in body
    assert DISCLAIMER in body


def test_invalid_json_returns_422_details(client: TestClient) -> None:
    response = client.post("/predict", data={**FORM, "age": "12"}, params={"format": "json"})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item["loc"][-1] == "age" for item in detail)


def test_unknown_field_is_rejected(client: TestClient) -> None:
    response = client.post("/predict", data={**FORM, "source_site": "cleveland"})

    assert response.status_code == 422


def test_malformed_json_body_is_a_client_error(client: TestClient) -> None:
    response = client.post(
        "/predict", content=b"not json", headers={"content-type": "application/json"}
    )

    assert response.status_code >= 400


def test_non_object_json_body_is_rejected(client: TestClient) -> None:
    response = client.post("/predict", json=[1, 2, 3], params={"format": "json"})

    assert response.status_code == 422


def test_prediction_is_fast_with_a_warm_model(client: TestClient) -> None:
    client.post("/predict", data=FORM)

    started = time.perf_counter()
    response = client.post("/predict", data=FORM, params={"format": "json"})
    elapsed = time.perf_counter() - started

    assert response.status_code == 200
    assert elapsed < 1.0


@requires_db
def test_prediction_is_logged_to_the_database(client: TestClient) -> None:
    with SessionLocal() as session:
        before = session.scalar(select(PredictionRow.id).order_by(PredictionRow.id.desc()))

    response = client.post("/predict", data=FORM, params={"format": "json"})
    assert response.status_code == 200

    with SessionLocal() as session:
        row = session.scalars(
            select(PredictionRow)
            .where(PredictionRow.id > (before or 0))
            .order_by(PredictionRow.id.desc())
        ).first()
        assert row is not None
        try:
            assert row.probability == pytest.approx(0.72)
            assert row.risk_level == "high"
            assert row.input_features["age"] == 61
            assert row.input_features["chol"] == 250.0
        finally:
            session.execute(delete(PredictionRow).where(PredictionRow.id == row.id))
            session.commit()


@pytest.mark.skipif(
    not BEST_PIPELINE_PATH.exists() or not MODEL_METADATA_PATH.exists(),
    reason="run `make evaluate` to produce the deployment artifacts",
)
def test_real_model_serves_a_prediction() -> None:
    with TestClient(create_app()) as client:
        response = client.post("/predict", data=FORM, params={"format": "json"})

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_level"] in {"low", "medium", "high"}
    assert len(body["factors"]) == 5
    assert body["model"]["model_name"] == "LogisticRegression"
