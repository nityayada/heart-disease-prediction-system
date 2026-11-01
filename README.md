# Heart Disease Prediction System

An end-to-end machine learning project that estimates the likelihood of heart
disease from routine clinical measurements. It covers the full lifecycle: raw
UCI data ingestion into PostgreSQL, cleaning with a written audit trail,
leak-free model training and comparison, and a web app that turns a patient
form into a risk estimate with an explanation.

> **Disclaimer:** This is an educational project. It is **not** a medical
> device and must not be used for diagnosis, treatment or any clinical decision.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Setup, Python environment, Postgres, raw ingestion | ingestion verified (920 rows) |
| 2 | EDA and cleaning with a cleaning log | not started |
| 3 | Preprocessing pipeline and baselines | not started |
| 4 | Random Forest / XGBoost and tuning | not started |
| 5 | Evaluation, leave-one-site-out, SHAP | not started |
| 6 | FastAPI web application | not started |
| 7 | Documentation and polish | not started |

## Stack

Python 3.11, pandas/NumPy, scikit-learn, XGBoost, SHAP, PostgreSQL 16 +
SQLAlchemy 2.x, FastAPI + Jinja2, pytest, ruff/black.

## Data

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
(dataset id 45): four hospital datasets (Cleveland, Hungarian, Switzerland,
VA Long Beach) with 14 columns and a severity target `num` in 0-4. The raw
files are kept unmodified under `data/raw/`; the target is binarised as
`num > 0` during cleaning.

## Setup

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env      # adjust credentials if you like
make setup                # create .venv and install pinned dependencies
make db                   # start PostgreSQL 16 in Docker
make init-db              # create the four tables
make ingest               # download the four UCI files and audit them
make load                 # load them into raw_patients
make verify               # row counts per site must match UCI documentation
make test
```

`make help` lists every target. Stop the database with `make db-down`; data
survives in the `pgdata` volume.

## Repository layout

```
src/config.py         paths, settings, dataset constants
src/ingest.py         download, extract and structurally audit the raw files
src/db/models.py      ORM models for the four tables
src/db/load_raw.py    idempotent load of raw files into raw_patients
src/db/session.py     engine, session factory, schema bootstrap
tests/                unit tests for config, schema, ingestion and loading
data/raw/             original UCI files, never edited
reports/              cleaning log, metrics and figures
models/               saved pipeline and metadata
```

## Limitations

Small dataset (920 rows), strong site-to-site distribution shift, and no
clinical validation. Results are indicative, not diagnostic.
