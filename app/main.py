"""FastAPI application: form, prediction endpoint, health check.

Run it with ``make app`` (uvicorn on port 8000). The model is loaded once in the
lifespan handler; every prediction is logged to the ``predictions`` table.

``POST /predict`` accepts either a browser form or a JSON body and returns HTML
by default. Add ``?format=json`` (or send ``Accept: application/json``) for the
JSON contract, which is also what a JSON request gets automatically.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.predictor import Predictor, load_predictor
from app.schemas import DISCLAIMER, ModelInfo, PatientInput, PredictionResponse
from src.db.models import ModelRun, Prediction
from src.db.session import SessionLocal, is_available

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
TEMPLATE_DIR = APP_DIR / "templates"

templates = Jinja2Templates(directory=TEMPLATE_DIR)


def create_app(predictor: Predictor | None = None) -> FastAPI:
    """Build the application; ``predictor`` lets tests inject a stub."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active = predictor if predictor is not None else load_predictor()
        application.state.predictor = active
        application.state.model_run_id = _resolve_model_run_id(active)
        yield

    application = FastAPI(
        title="Heart Disease Risk Prediction",
        description=(
            "Educational demo: a scikit-learn pipeline trained on the UCI Heart "
            "Disease dataset. Not a medical device."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "index.html", {"values": {}, "errors": {}, "disclaimer": DISCLAIMER}
        )

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        active = getattr(request.app.state, "predictor", None)
        return {
            "status": "ok" if active is not None else "degraded",
            "model_loaded": active is not None,
            "threshold": getattr(active, "threshold", None),
            "database": is_available(),
        }

    @application.post("/predict", response_model=None)
    async def predict(request: Request) -> Response:
        wants_json = _wants_json(request)
        payload, raw = await _read_payload(request)
        if payload is None:
            return JSONResponse(
                status_code=400, content={"detail": "Request body is not valid JSON."}
            )

        try:
            patient = PatientInput.model_validate(payload)
        except ValidationError as exc:
            return _invalid_response(request, exc, raw, wants_json)

        active: Predictor = request.app.state.predictor
        result = active.predict(patient)
        model = active.model_info()
        _log_prediction(
            patient, result.probability, result.risk_level, request.app.state.model_run_id
        )

        if wants_json:
            response = PredictionResponse(
                probability=result.probability,
                percent=result.percent,
                risk_level=result.risk_level,
                threshold=result.threshold,
                positive=result.positive,
                factors=list(result.factors),
                model=model,
            )
            return JSONResponse(content=jsonable_encoder(response))

        return templates.TemplateResponse(request, "result.html", _result_context(result, model))

    return application


def _wants_json(request: Request) -> bool:
    """Explicit ``format`` wins; otherwise fall back to content negotiation."""
    requested = request.query_params.get("format", "").lower()
    if requested == "json":
        return True
    if requested == "html":
        return False
    accept = request.headers.get("accept", "")
    return "application/json" in accept and "text/html" not in accept


async def _read_payload(request: Request) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Read a JSON body or an urlencoded form, dropping blank optional fields.

    Returns ``None`` as the payload when a declared JSON body cannot be parsed,
    so the caller can answer 400 instead of letting the decoder error escape.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
        try:
            body = await request.json()
        except ValueError:
            return None, {}
        if not isinstance(body, dict):
            return {}, {}
        return dict(body), {}

    form = await request.form()
    raw = {key: str(value) for key, value in form.items()}
    payload = {key: value for key, value in raw.items() if value.strip() != ""}
    return payload, raw


def _invalid_response(
    request: Request,
    exc: ValidationError,
    raw: dict[str, str],
    wants_json: bool,
) -> HTMLResponse | JSONResponse:
    errors: dict[str, str] = {}
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"]) or "form"
        errors[field] = error["msg"]

    if wants_json:
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(exc.errors(include_url=False))},
        )
    return templates.TemplateResponse(
        request,
        "index.html",
        {"values": raw, "errors": errors, "disclaimer": DISCLAIMER},
        status_code=422,
    )


def _result_context(result: Any, model: ModelInfo) -> dict[str, Any]:
    largest = max((abs(factor.contribution) for factor in result.factors), default=0.0)
    scale = largest if largest > 0 else 1.0
    factors = [
        {
            "label": factor.label,
            "detail": factor.detail,
            "contribution": factor.contribution,
            "direction": factor.direction,
            "width": round(abs(factor.contribution) / scale * 100, 1),
        }
        for factor in result.factors
    ]
    return {
        "probability": result.probability,
        "percent": result.percent,
        "risk": result.risk_level,
        "threshold": result.threshold,
        "threshold_percent": round(result.threshold * 100, 1),
        "positive": result.positive,
        "factors": factors,
        "model": model.model_dump(),
        "disclaimer": DISCLAIMER,
    }


def _resolve_model_run_id(predictor: Any) -> int | None:
    """Link logged predictions to the ``model_runs`` row that produced them."""
    run_tag = (getattr(predictor, "metadata", None) or {}).get("run_tag")
    if not run_tag:
        return None
    try:
        with SessionLocal() as session:
            row = session.scalar(select(ModelRun).where(ModelRun.run_tag == run_tag))
            return None if row is None else int(row.id)
    except (SQLAlchemyError, OSError):
        logger.warning("could not resolve model_run_id for %s", run_tag, exc_info=True)
        return None


def _log_prediction(
    patient: PatientInput,
    probability: float,
    risk: str,
    model_run_id: int | None,
) -> None:
    """Persist the prediction; a database hiccup must not lose the result."""
    try:
        with SessionLocal() as session:
            session.add(
                Prediction(
                    input_features=patient.to_features(),
                    probability=probability,
                    risk_level=risk,
                    model_run_id=model_run_id,
                )
            )
            session.commit()
    except (SQLAlchemyError, OSError):
        logger.warning("could not log prediction", exc_info=True)


app = create_app()
