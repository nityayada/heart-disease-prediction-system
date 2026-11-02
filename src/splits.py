"""Deterministic train/test split and modelling-frame loading.

The split is persisted to ``models/split.json`` so every later phase works from
the exact same rows. Phase 3 and 4 only ever receive the training part; the
test part is reserved for the single evaluation in Phase 5.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import select

from src.config import BINARY_TARGET_COLUMN, MODELS_DIR, RANDOM_SEED, SOURCE_SITE_COLUMN
from src.db.models import CleanPatient
from src.db.session import SessionLocal

SPLIT_PATH = MODELS_DIR / "split.json"
TEST_SIZE = 0.2
ID_COLUMN = "clean_id"

Part = Literal["train", "test"]


class SplitError(ValueError):
    """Raised when a split is inconsistent with the data it is applied to."""


@dataclass(frozen=True)
class DataSplit:
    """Row identifiers for the two partitions."""

    train_ids: tuple[int, ...]
    test_ids: tuple[int, ...]
    seed: int = RANDOM_SEED
    test_size: float = TEST_SIZE

    @property
    def all_ids(self) -> set[int]:
        return set(self.train_ids) | set(self.test_ids)

    def ids(self, part: Part) -> tuple[int, ...]:
        return self.train_ids if part == "train" else self.test_ids

    def verify(self, available_ids: set[int]) -> None:
        """Check the split is disjoint and covers exactly the available rows."""
        overlap = set(self.train_ids) & set(self.test_ids)
        if overlap:
            raise SplitError(f"Train and test overlap on {len(overlap)} rows")
        unknown = self.all_ids - available_ids
        if unknown:
            raise SplitError(f"Split references {len(unknown)} rows absent from the data")
        missing = available_ids - self.all_ids
        if missing:
            raise SplitError(f"Split omits {len(missing)} rows present in the data")

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "test_size": self.test_size,
            "n_train": len(self.train_ids),
            "n_test": len(self.test_ids),
            "train_ids": list(self.train_ids),
            "test_ids": list(self.test_ids),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> DataSplit:
        return cls(
            train_ids=tuple(int(i) for i in payload["train_ids"]),  # type: ignore[union-attr]
            test_ids=tuple(int(i) for i in payload["test_ids"]),  # type: ignore[union-attr]
            seed=int(payload.get("seed", RANDOM_SEED)),
            test_size=float(payload.get("test_size", TEST_SIZE)),
        )


def load_modelling_frame(include_duplicates: bool = False) -> pd.DataFrame:
    """Load ``clean_patients`` with typed columns, minus flagged duplicates.

    Dropping the two duplicated records is a modelling decision, not a data
    one: the database keeps them for traceability, while training and
    cross-validation must not count the same patient twice.
    """
    columns = [
        CleanPatient.id.label(ID_COLUMN),
        CleanPatient.source_site,
        CleanPatient.age,
        CleanPatient.sex,
        CleanPatient.cp,
        CleanPatient.trestbps,
        CleanPatient.chol,
        CleanPatient.fbs,
        CleanPatient.restecg,
        CleanPatient.thalach,
        CleanPatient.exang,
        CleanPatient.oldpeak,
        CleanPatient.slope,
        CleanPatient.ca,
        CleanPatient.thal,
        CleanPatient.target,
        CleanPatient.num,
    ]
    query = select(*columns).order_by(CleanPatient.id)
    if not include_duplicates:
        query = query.where(CleanPatient.is_duplicate.is_(False))

    with SessionLocal() as session:
        rows = session.execute(query).all()
    if not rows:
        raise SplitError("clean_patients is empty; run `make clean-data` first")

    frame = pd.DataFrame(rows, columns=[column.name for column in columns])
    for column in ("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target", "num"):
        frame[column] = frame[column].astype("Int64")
    for column in ("age", "trestbps", "chol", "thalach", "oldpeak"):
        frame[column] = frame[column].astype("float64")
    return frame


def make_split(
    frame: pd.DataFrame, seed: int = RANDOM_SEED, test_size: float = TEST_SIZE
) -> DataSplit:
    """Create a target-stratified split over the given frame."""
    if ID_COLUMN not in frame.columns or BINARY_TARGET_COLUMN not in frame.columns:
        raise SplitError(f"Frame must contain {ID_COLUMN!r} and {BINARY_TARGET_COLUMN!r}")

    train_ids, test_ids = train_test_split(
        frame[ID_COLUMN],
        test_size=test_size,
        stratify=frame[BINARY_TARGET_COLUMN],
        random_state=seed,
    )
    split = DataSplit(
        train_ids=tuple(sorted(int(i) for i in train_ids)),
        test_ids=tuple(sorted(int(i) for i in test_ids)),
        seed=seed,
        test_size=test_size,
    )
    split.verify(set(frame[ID_COLUMN].tolist()))
    return split


def save_split(split: DataSplit, path: str | None = None) -> str:
    """Persist the split so later phases reuse exactly these rows."""
    target = path or SPLIT_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(split.to_dict(), handle, indent=2)
        handle.write("\n")
    return str(target)


def load_split(path: str | None = None) -> DataSplit:
    """Read a persisted split."""
    source = path or SPLIT_PATH
    with open(source, encoding="utf-8") as handle:
        return DataSplit.from_dict(json.load(handle))


def get_or_create_split(frame: pd.DataFrame, path: str | None = None) -> DataSplit:
    """Reuse the saved split when it still matches the data, otherwise rebuild."""
    try:
        split = load_split(path)
        split.verify(set(frame[ID_COLUMN].tolist()))
        return split
    except (FileNotFoundError, SplitError):
        split = make_split(frame)
        save_split(split, path)
        return split


def partition(frame: pd.DataFrame, split: DataSplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, test)`` frames for a verified split."""
    split.verify(set(frame[ID_COLUMN].tolist()))
    train = frame[frame[ID_COLUMN].isin(split.train_ids)].reset_index(drop=True)
    test = frame[frame[ID_COLUMN].isin(split.test_ids)].reset_index(drop=True)
    return train, test


def site_balance(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows and disease counts per site, for reporting."""
    return (
        frame.groupby(SOURCE_SITE_COLUMN, observed=True)
        .agg(rows=("target", "size"), disease=("target", "sum"))
        .assign(healthy=lambda d: d["rows"] - d["disease"])
    )
