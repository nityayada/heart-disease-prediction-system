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
| 2 | EDA and cleaning with a cleaning log | cleaned 920 rows, 11 logged decisions |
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
make clean-data           # build clean_patients and reports/cleaning_log.md
make notebooks            # re-execute the notebooks and regenerate figures
make test
```

`make help` lists every target. Stop the database with `make db-down`; data
survives in the `pgdata` volume.

## Repository layout

```
src/config.py         paths, settings, dataset constants
src/ingest.py         download, extract and structurally audit the raw files
src/cleaning.py       cleaning rules, decision log and missingness report
src/db/models.py      ORM models for the four tables
src/db/load_raw.py    idempotent load of raw files into raw_patients
src/db/load_clean.py  raw -> clean round-trip, CSV export and report writing
src/db/session.py     engine, session factory, schema bootstrap
notebooks/            01_eda and 02_cleaning (thin wrappers around src/)
tests/                unit and integration tests for every stage above
data/raw/             original UCI files, never edited
reports/              cleaning log, metrics and figures
models/               saved pipeline and metadata
```

## Data cleaning in one table

| Issue | Decision | Rows |
|---|---|---|
| `?` placeholders | → NULL | 621 |
| `chol = 0` (impossible) | → NULL | 172 |
| `trestbps = 0` (impossible) | → NULL | 1 |
| `63.0` vs `28` formatting | cast to integers, lossless | 303 |
| Severity `num` 0-4 | binarise: `num > 0` → 1 | 920 |
| Exact duplicates | flagged, not deleted | 2 |
| Negative `oldpeak` | kept as measured | 12 |
| IQR outliers | reported, never clipped | 68 |

No imputation happens in the data layer: missing values stay NULL so that the
modelling pipeline can fit them on training data only. Full reasoning is in
[`reports/cleaning_log.md`](reports/cleaning_log.md).

## Limitations

- **Small dataset:** 920 records, only 299 with every feature measured.
- **Severe site shift:** disease prevalence ranges from 36.1% (Hungarian) to
  93.5% (Switzerland, with just 8 healthy patients). A pooled model partly learns
  hospital identity, so leave-one-site-out results are reported with their raw
  confusion counts.
- **Missingness is not random:** `ca` is 66% missing and its absence identifies
  "not Cleveland" with 98.5% accuracy, making missing indicators a site proxy.
- **No clinical validation.** Results are indicative, not diagnostic.
