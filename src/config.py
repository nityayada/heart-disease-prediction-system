"""Central configuration: project paths, database settings and dataset constants.

Everything that other modules need to agree on (where data lives, how many rows
each UCI site has, which columns the raw files contain) is defined here exactly
once.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

BEST_PIPELINE_PATH = MODELS_DIR / "best_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Fixed everywhere so every split, search and model is comparable.
RANDOM_SEED = 42

# --- UCI dataset -----------------------------------------------------------
# ID 45 "Heart Disease" hosts the four raw site files bundled in one archive.
UCI_DATASET_ID = 45
UCI_DOWNLOAD_URL = f"https://archive.ics.uci.edu/static/public/{UCI_DATASET_ID}/heart+disease.zip"

# --- Schema constants ------------------------------------------------------
# The raw files have no header; these are the 14 documented columns, in order.
RAW_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
)

SOURCE_SITE_COLUMN = "source_site"
RAW_ROW_NUM_COLUMN = "raw_row_num"
TARGET_COLUMN = "num"
BINARY_TARGET_COLUMN = "target"

# --- Sites -----------------------------------------------------------------
SITE_FILES: dict[str, str] = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}

SITE_LABELS: dict[str, str] = {
    "cleveland": "Cleveland Clinic",
    "hungarian": "Hungarian Institute of Cardiology",
    "switzerland": "University Hospital Zurich, Basel and Bern",
    "va": "VA Medical Center, Long Beach",
}

# Row counts as documented by the UCI repository. Used to verify ingestion.
EXPECTED_ROW_COUNTS: dict[str, int] = {
    "cleveland": 303,
    "hungarian": 294,
    "switzerland": 123,
    "va": 200,
}

TOTAL_EXPECTED_ROWS = sum(EXPECTED_ROW_COUNTS.values())

# Type hints used by the cleaning stage (Phase 2), documented here so the raw
# layer's all-VARCHAR storage can be contrasted with the intended final types.
CONTINUOUS_FEATURES: tuple[str, ...] = ("age", "trestbps", "chol", "thalach", "oldpeak")
BINARY_FEATURES: tuple[str, ...] = ("sex", "fbs", "exang")
CATEGORICAL_FEATURES: tuple[str, ...] = ("cp", "restecg", "slope", "ca", "thal")


class Settings(BaseSettings):
    """Runtime settings, read from the environment or the project `.env` file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://heart:heart_dev_pw@localhost:5432/heart_db"
    sql_echo: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object (cached)."""
    return Settings()


def ensure_directories() -> None:
    """Create the data/model/report directories if they do not exist yet."""
    for path in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
