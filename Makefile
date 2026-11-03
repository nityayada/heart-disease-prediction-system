PY := .venv/bin/python
COMPOSE := docker compose

.PHONY: help setup db db-down db-shell db-check init-db ingest load verify clean-data train tune evaluate app notebooks requirements test lint format dirs

help:
	@echo "setup      Install Python 3.11 dependencies with uv"
	@echo "db         Start PostgreSQL and wait until healthy"
	@echo "db-down    Stop PostgreSQL (data is kept in the volume)"
	@echo "db-shell   Open a psql shell inside the container"
	@echo "db-check   Show tables and row counts"
	@echo "init-db    Create missing tables"
	@echo "ingest     Download the UCI archive and audit the four raw files"
	@echo "load       Load raw files into raw_patients (idempotent)"
	@echo "verify     Compare stored row counts with the UCI documentation"
	@echo "clean-data Clean raw_patients into clean_patients and write the log"
	@echo "train      Cross-validate the baselines on the training partition"
	@echo "tune       Tune LR, Random Forest and XGBoost and select thresholds"
	@echo "evaluate   Score the holdout, run leave-one-site-out and SHAP"
	@echo "app        Serve the FastAPI web app on http://127.0.0.1:8000"
	@echo "requirements  Re-export the pinned runtime requirements from uv.lock"
	@echo "notebooks  Execute the notebooks and regenerate figures"
	@echo "test       Run the test suite"
	@echo "lint       Run ruff and black in check mode"
	@echo "format     Apply black and ruff fixes"
	@echo "dirs       Recreate the data/model/report directories"

setup:
	uv sync

db:
	$(COMPOSE) up -d --wait db
	@$(COMPOSE) ps db

db-down:
	$(COMPOSE) down

db-shell:
	$(COMPOSE) exec db sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

db-check:
	@$(COMPOSE) exec -T db sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB" -c "\dt"'
	@$(COMPOSE) exec -T db sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB" -c "SELECT source_site, COUNT(*) FROM raw_patients GROUP BY 1 ORDER BY 1;"' || true

init-db:
	$(PY) -m src.db.session

ingest:
	$(PY) -m src.ingest

load:
	$(PY) -m src.db.load_raw

verify:
	$(PY) -m src.db.load_raw --verify

clean-data:
	$(PY) -m src.db.load_clean

train:
	$(PY) -m src.train

tune:
	$(PY) -m src.tune

evaluate:
	$(PY) -m src.evaluate

app:
	$(PY) -m uvicorn app.main:app --reload --port 8000

requirements:
	uv export --no-dev --no-emit-project --format requirements-txt --no-hashes -o requirements.txt

notebooks:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_cleaning.ipynb notebooks/03_modeling.ipynb notebooks/04_tuning.ipynb notebooks/05_evaluation.ipynb

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests app
	$(PY) -m black --check src tests app

format:
	$(PY) -m ruff check --fix src tests app
	$(PY) -m black src tests app

dirs:
	$(PY) -c "import src.config as c; c.ensure_directories()"
