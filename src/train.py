"""Cross-validated baselines and run logging.

``python -m src.train`` builds the persisted split, trains the Phase 3 matrix on
the training partition only, logs every run to ``model_runs`` and writes
``reports/cv_results.csv``.

The held-out test partition is loaded and deliberately not used: it is reserved
for the single evaluation in Phase 5.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src import config
from src.config import BINARY_TARGET_COLUMN, RANDOM_SEED
from src.db.models import ModelRun
from src.db.session import SessionLocal, init_db
from src.features import FEATURE_COLUMNS, ImputerName, build_pipeline
from src.splits import (
    DataSplit,
    get_or_create_split,
    load_modelling_frame,
    partition,
    site_balance,
)

N_SPLITS = 5
THRESHOLD = 0.5
METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
RESULTS_CSV = "cv_results.csv"


@dataclass(frozen=True)
class Experiment:
    """One row of the baseline matrix."""

    run_tag: str
    model_name: str
    estimator_factory: Callable[[], BaseEstimator]
    numeric_imputer: ImputerName
    add_indicators: bool
    notes: str


def baseline_experiments() -> list[Experiment]:
    """Dummy baseline plus Logistic Regression across the imputation matrix."""
    experiments = [
        Experiment(
            run_tag="phase3:dummy",
            model_name="DummyClassifier",
            estimator_factory=lambda: DummyClassifier(strategy="prior"),
            numeric_imputer="median",
            add_indicators=False,
            notes="Predicts the training prior; reference point for every metric.",
        )
    ]
    for imputer in ("median", "knn", "iterative"):
        for add_indicators in (False, True):
            suffix = "idx" if add_indicators else "noidx"
            experiments.append(
                Experiment(
                    run_tag=f"phase3:lr-{imputer}-{suffix}",
                    model_name="LogisticRegression",
                    estimator_factory=lambda: LogisticRegression(
                        max_iter=2000, random_state=RANDOM_SEED
                    ),
                    numeric_imputer=imputer,
                    add_indicators=add_indicators,
                    notes=(
                        f"numeric imputer={imputer}; "
                        f"missing indicators={'on' if add_indicators else 'off'}"
                    ),
                )
            )
    return experiments


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray,
    threshold: float = THRESHOLD,
) -> dict[str, float]:
    """Threshold-aware and ranking metrics from predicted probabilities."""
    y_true_array = np.asarray(y_true)
    predicted = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true_array, predicted)),
        "precision": float(precision_score(y_true_array, predicted, zero_division=0)),
        "recall": float(recall_score(y_true_array, predicted, zero_division=0)),
        "f1": float(f1_score(y_true_array, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_array, y_score)),
        "pr_auc": float(average_precision_score(y_true_array, y_score)),
    }


def cross_validate(
    pipeline: BaseEstimator,
    features: pd.DataFrame,
    target: pd.Series,
    n_splits: int = N_SPLITS,
) -> tuple[dict[str, float], np.ndarray]:
    """Stratified k-fold CV returning flat mean/std metrics and OOF scores."""
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    folds: list[dict[str, float]] = []
    oof = np.full(len(target), np.nan)

    for train_index, valid_index in splitter.split(features, target):
        model = clone(pipeline)
        model.fit(features.iloc[train_index], target.iloc[train_index])
        probabilities = model.predict_proba(features.iloc[valid_index])[:, 1]
        oof[valid_index] = probabilities
        folds.append(compute_metrics(target.iloc[valid_index], probabilities))

    summary: dict[str, float] = {}
    for metric in METRICS:
        values = np.array([fold[metric] for fold in folds])
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std())
    return summary, oof


def log_model_run(
    session: Session,
    *,
    model_name: str,
    run_tag: str,
    params: dict[str, object],
    cv_metrics: dict[str, float],
    threshold: float = THRESHOLD,
    notes: str = "",
) -> int:
    """Insert or update a run keyed by ``(model_name, run_tag)``."""
    statement = insert(ModelRun).values(
        model_name=model_name,
        run_tag=run_tag,
        params=params,
        cv_metrics=cv_metrics,
        test_metrics=None,
        threshold=threshold,
        notes=notes,
    )
    statement = statement.on_conflict_do_update(
        index_elements=["model_name", "run_tag"],
        set_={
            "params": statement.excluded.params,
            "cv_metrics": statement.excluded.cv_metrics,
            "threshold": statement.excluded.threshold,
            "notes": statement.excluded.notes,
        },
    ).returning(ModelRun.id)
    return int(session.execute(statement).scalar_one())


def run_baselines() -> pd.DataFrame:
    """Run the whole matrix on the training partition and persist the results."""
    frame = load_modelling_frame()
    split = get_or_create_split(frame)
    train_frame, test_frame = partition(frame, split)

    # The test partition is intentionally untouched until Phase 5.
    del test_frame

    features = train_frame[list(FEATURE_COLUMNS)]
    target = train_frame[BINARY_TARGET_COLUMN].astype(int)

    init_db()
    rows: list[dict[str, object]] = []
    with SessionLocal() as session:
        for experiment in baseline_experiments():
            pipeline = build_pipeline(
                experiment.estimator_factory(),
                numeric_imputer=experiment.numeric_imputer,
                add_indicators=experiment.add_indicators,
            )
            summary, _oof = cross_validate(pipeline, features, target)

            params = {
                "numeric_imputer": experiment.numeric_imputer,
                "add_indicators": experiment.add_indicators,
                "n_splits": N_SPLITS,
                "seed": RANDOM_SEED,
                "n_train": len(features),
                "n_features_in": len(FEATURE_COLUMNS),
            }
            log_model_run(
                session,
                model_name=experiment.model_name,
                run_tag=experiment.run_tag,
                params=params,
                cv_metrics=summary,
                notes=experiment.notes,
            )
            rows.append(
                {
                    "run_tag": experiment.run_tag,
                    "model": experiment.model_name,
                    "imputer": experiment.numeric_imputer,
                    "indicators": experiment.add_indicators,
                    **summary,
                }
            )
        session.commit()

    results = pd.DataFrame(rows)
    write_results(results, split, train_frame)
    return results


def write_results(results: pd.DataFrame, split: DataSplit, train_frame: pd.DataFrame) -> str:
    """Write the CV table next to the other reports."""
    config.ensure_directories()
    path = config.REPORTS_DIR / RESULTS_CSV
    results.sort_values("roc_auc_mean", ascending=False).to_csv(path, index=False)
    return str(path)


def print_report(results: pd.DataFrame, split: DataSplit, train_frame: pd.DataFrame) -> None:
    """Print the split summary and the CV table."""
    print(
        f"split: {len(split.train_ids)} train / {len(split.test_ids)} test "
        f"(seed={split.seed}); CV runs on the training partition only\n"
    )
    print("site balance (training partition)")
    print(site_balance(train_frame).to_string())
    print()

    display = results.sort_values("roc_auc_mean", ascending=False)
    columns = [
        "run_tag",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "roc_auc_std",
        "pr_auc_mean",
    ]
    print(display[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    results = run_baselines()
    frame = load_modelling_frame()
    split = get_or_create_split(frame)
    train_frame, _test = partition(frame, split)
    print_report(results, split, train_frame)
    print(f"\nwrote {config.REPORTS_DIR / RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
