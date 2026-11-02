"""Phase 4: tuned Logistic Regression, Random Forest and XGBoost.

``python -m src.tune`` runs a randomised search for each family on the training
partition, picks a recall-oriented decision threshold from out-of-fold scores,
logs the result to ``model_runs`` and writes three report tables.

The test partition is loaded but never used: Phase 5 owns the single evaluation.
Thresholds are chosen from out-of-fold predictions, so no holdout information
influences either the hyperparameters or the operating point.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from src import config
from src.config import BINARY_TARGET_COLUMN, MODELS_DIR, RANDOM_SEED
from src.db.session import SessionLocal, init_db
from src.features import FEATURE_COLUMNS, build_pipeline
from src.splits import get_or_create_split, load_modelling_frame, partition, site_balance
from src.train import N_SPLITS, cross_validate, log_model_run

N_ITER = 40
RECALL_FLOOR = 0.90
THRESHOLD_GRID: tuple[float, ...] = tuple(round(value / 100, 2) for value in range(5, 96))
SUMMARY_CSV = "tuning_summary.csv"
SEARCH_CSV = "tuning_results.csv"
THRESHOLD_CSV = "threshold_analysis.csv"


@dataclass(frozen=True)
class Family:
    """One model family and the space it is tuned over."""

    name: str
    model_name: str
    run_tag: str
    estimator_factory: Callable[[], BaseEstimator]
    param_distributions: dict[str, Any]
    notes: str


@dataclass(frozen=True)
class TunedRun:
    """Everything one family produced, in the order it was computed."""

    family: str
    model_name: str
    run_tag: str
    best_params: dict[str, Any]
    cv_metrics: dict[str, float]
    threshold: float
    threshold_table: pd.DataFrame
    recall_floor_met: bool
    oof: np.ndarray
    pipeline: BaseEstimator
    cv_results: pd.DataFrame
    seconds: float


def families(positive_rate: float = 0.5) -> list[Family]:
    """The three candidate families, with a balanced weight option each.

    ``positive_rate`` only affects XGBoost's ``scale_pos_weight``: the balanced
    value is ``n_negative / n_positive``. For this dataset positives are the
    majority (~55%), so that value is below 1 and shrinks their weight.
    """
    negative_positive_ratio = (1.0 - positive_rate) / max(positive_rate, 1e-9)

    return [
        Family(
            name="logistic",
            model_name="LogisticRegression",
            run_tag="phase4:logistic",
            estimator_factory=lambda: LogisticRegression(max_iter=5000, random_state=RANDOM_SEED),
            param_distributions={
                "model__C": loguniform(0.01, 10.0),
                "model__class_weight": [None, "balanced"],
            },
            notes="Linear reference, tuned over regularisation strength and class weights.",
        ),
        Family(
            name="random_forest",
            model_name="RandomForestClassifier",
            run_tag="phase4:random_forest",
            estimator_factory=lambda: RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1),
            param_distributions={
                "model__n_estimators": randint(200, 601),
                "model__max_depth": [4, 6, 8, 10, 14, None],
                "model__min_samples_leaf": randint(1, 21),
                "model__max_features": ["sqrt", 0.3, 0.5],
                "model__class_weight": [None, "balanced"],
            },
            notes="Non-linear ensemble; regularised through depth, leaf size and features.",
        ),
        Family(
            name="xgboost",
            model_name="XGBClassifier",
            run_tag="phase4:xgboost",
            estimator_factory=lambda: XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_SEED,
                n_jobs=1,
            ),
            param_distributions={
                "model__n_estimators": randint(200, 601),
                "model__max_depth": randint(2, 7),
                "model__learning_rate": loguniform(0.01, 0.15),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__min_child_weight": randint(1, 11),
                "model__scale_pos_weight": [1.0, float(negative_positive_ratio)],
            },
            notes="Boosted trees; class weighting is tuned rather than assumed.",
        ),
    ]


def threshold_table(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLD_GRID,
) -> pd.DataFrame:
    """Precision, recall, F1 and F2 for every candidate threshold."""
    truth = np.asarray(y_true)
    scores = np.asarray(y_score)
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float(accuracy_score(truth, predicted)),
                "precision": float(precision_score(truth, predicted, zero_division=0)),
                "recall": float(recall_score(truth, predicted, zero_division=0)),
                "f1": float(f1_score(truth, predicted, zero_division=0)),
                "fbeta2": float(fbeta_score(truth, predicted, beta=2, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def select_threshold(table: pd.DataFrame, recall_floor: float = RECALL_FLOOR) -> tuple[float, bool]:
    """Pick the highest-precision threshold that still clears the recall floor.

    Precision rises with the threshold and recall falls, so among all thresholds
    that meet the floor the best precision sits at the high end. When the floor
    is unreachable the model cannot hit the target at any threshold, and the
    fallback is the best F2 — recall weighted twice as heavily as precision.
    """
    feasible = table[table["recall"] >= recall_floor]
    if not feasible.empty:
        best = feasible.sort_values(["precision", "threshold"], ascending=[False, False]).iloc[0]
        return float(best["threshold"]), True

    best = table.sort_values(["fbeta2", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"]), False


def operating_point(table: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Metrics at the chosen threshold, rounded only for display elsewhere."""
    row = table[table["threshold"] == threshold].iloc[0]
    return {key: float(row[key]) for key in ("accuracy", "precision", "recall", "f1", "fbeta2")}


def to_jsonable(value: Any) -> Any:
    """Convert NumPy scalars and containers into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    return value


def tune_family(
    family: Family,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    n_iter: int = N_ITER,
    recall_floor: float = RECALL_FLOOR,
    n_splits: int = N_SPLITS,
) -> TunedRun:
    """Search one family, then derive its operating point from out-of-fold scores."""
    pipeline = build_pipeline(
        family.estimator_factory(), numeric_imputer="median", add_indicators=True
    )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=family.param_distributions,
        n_iter=n_iter,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="roc_auc",
        cv=splitter,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        error_score="raise",
    )

    started = time.perf_counter()
    search.fit(features, target)
    cv_metrics, oof = cross_validate(search.best_estimator_, features, target, n_splits=n_splits)
    table = threshold_table(target, oof)
    threshold, floor_met = select_threshold(table, recall_floor)

    return TunedRun(
        family=family.name,
        model_name=family.model_name,
        run_tag=family.run_tag,
        best_params=to_jsonable(search.best_params_),
        cv_metrics=cv_metrics,
        threshold=threshold,
        threshold_table=table,
        recall_floor_met=floor_met,
        oof=oof,
        pipeline=search.best_estimator_,
        cv_results=pd.DataFrame(search.cv_results_),
        seconds=time.perf_counter() - started,
    )


def search_rows(run: TunedRun) -> list[dict[str, Any]]:
    """One row per searched candidate, for ``tuning_results.csv``."""
    rows: list[dict[str, Any]] = []
    for _, candidate in run.cv_results.iterrows():
        rows.append(
            {
                "family": run.family,
                "run_tag": run.run_tag,
                "rank": int(candidate["rank_test_roc_auc"]),
                "roc_auc_mean": float(candidate["mean_test_roc_auc"]),
                "roc_auc_std": float(candidate["std_test_roc_auc"]),
                "pr_auc_mean": float(candidate["mean_test_pr_auc"]),
                "pr_auc_std": float(candidate["std_test_pr_auc"]),
                "mean_fit_seconds": float(candidate["mean_fit_time"]),
                "selected": int(candidate["rank_test_roc_auc"]) == 1,
                "params": json.dumps(to_jsonable(candidate["params"]), sort_keys=True),
            }
        )
    return rows


def summary_row(run: TunedRun, n_iter: int, recall_floor: float) -> dict[str, Any]:
    """One row per family for ``tuning_summary.csv``."""
    point = operating_point(run.threshold_table, run.threshold)
    return {
        "family": run.family,
        "run_tag": run.run_tag,
        "roc_auc_mean": run.cv_metrics["roc_auc_mean"],
        "roc_auc_std": run.cv_metrics["roc_auc_std"],
        "pr_auc_mean": run.cv_metrics["pr_auc_mean"],
        "threshold": run.threshold,
        "accuracy": point["accuracy"],
        "precision": point["precision"],
        "recall": point["recall"],
        "f1": point["f1"],
        "fbeta2": point["fbeta2"],
        "recall_floor": recall_floor,
        "recall_floor_met": run.recall_floor_met,
        "n_iter": n_iter,
        "search_seconds": round(run.seconds, 1),
    }


def log_tuned_run(session: Session, run: TunedRun, n_iter: int, recall_floor: float) -> int:
    """Upsert a tuned family into ``model_runs``."""
    point = operating_point(run.threshold_table, run.threshold)
    cv_metrics = {
        **run.cv_metrics,
        "operating_point": {
            **point,
            "threshold": run.threshold,
            "recall_floor": recall_floor,
            "recall_floor_met": run.recall_floor_met,
        },
    }
    return log_model_run(
        session,
        model_name=run.model_name,
        run_tag=run.run_tag,
        params={
            "best_params": run.best_params,
            "n_iter": n_iter,
            "n_splits": N_SPLITS,
            "numeric_imputer": "median",
            "add_indicators": True,
            "seed": RANDOM_SEED,
            "scoring": "roc_auc (refit), pr_auc reported",
        },
        cv_metrics=cv_metrics,
        threshold=run.threshold,
        notes=(
            f"RandomizedSearchCV, {n_iter} draws; threshold chosen on out-of-fold "
            f"scores with a recall floor of {recall_floor:.2f}."
        ),
    )


def write_reports(
    runs: list[TunedRun], n_iter: int, recall_floor: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the search, summary and threshold tables next to the others."""
    config.ensure_directories()

    search = pd.DataFrame([row for run in runs for row in search_rows(run)]).sort_values(
        ["family", "rank"], ignore_index=True
    )
    search.to_csv(config.REPORTS_DIR / SEARCH_CSV, index=False)

    summary = pd.DataFrame([summary_row(run, n_iter, recall_floor) for run in runs])
    summary = summary.sort_values("roc_auc_mean", ascending=False, ignore_index=True)
    summary.to_csv(config.REPORTS_DIR / SUMMARY_CSV, index=False)

    threshold_frames: list[pd.DataFrame] = []
    for run in runs:
        frame = run.threshold_table.assign(family=run.family)
        frame["selected"] = frame["threshold"] == run.threshold
        threshold_frames.append(frame)
    thresholds = pd.concat(threshold_frames, ignore_index=True)
    thresholds.to_csv(config.REPORTS_DIR / THRESHOLD_CSV, index=False)
    return search, summary


def run_tuning(
    *,
    n_iter: int = N_ITER,
    recall_floor: float = RECALL_FLOOR,
    n_splits: int = N_SPLITS,
    save_pipelines: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune every family on the training partition and persist the outcome."""
    frame = load_modelling_frame()
    split = get_or_create_split(frame)
    train_frame, test_frame = partition(frame, split)

    # Reserved for Phase 5; referenced so the intent is explicit.
    del test_frame

    features = train_frame[list(FEATURE_COLUMNS)]
    target = train_frame[BINARY_TARGET_COLUMN].astype(int)

    init_db()
    runs: list[TunedRun] = []
    with SessionLocal() as session:
        for family in families(positive_rate=float(target.mean())):
            print(f"tuning {family.name} ({n_iter} draws x {n_splits} folds) ...", flush=True)
            run = tune_family(
                family,
                features,
                target,
                n_iter=n_iter,
                recall_floor=recall_floor,
                n_splits=n_splits,
            )
            if save_pipelines:
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump(run.pipeline, MODELS_DIR / f"phase4_{run.family}.joblib")
            log_tuned_run(session, run, n_iter, recall_floor)
            runs.append(run)
        session.commit()

    return write_reports(runs, n_iter, recall_floor)


def print_report(summary: pd.DataFrame, train_frame: pd.DataFrame) -> None:
    """Print the training balance and the tuned operating points."""
    print("\nsite balance (training partition)")
    print(site_balance(train_frame).to_string())
    print("\ntuned models (operating point from out-of-fold scores)")
    print(
        summary[
            [
                "family",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_mean",
                "threshold",
                "precision",
                "recall",
                "f1",
                "fbeta2",
                "recall_floor_met",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-iter", type=int, default=N_ITER, help="random draws per family")
    parser.add_argument(
        "--recall-floor",
        type=float,
        default=RECALL_FLOOR,
        help="minimum out-of-fold recall the threshold must reach",
    )
    parser.add_argument(
        "--no-save", action="store_true", help="skip writing joblib candidates to models/"
    )
    args = parser.parse_args(argv)

    _search, summary = run_tuning(
        n_iter=args.n_iter,
        recall_floor=args.recall_floor,
        save_pipelines=not args.no_save,
    )

    frame = load_modelling_frame()
    split = get_or_create_split(frame)
    train_frame, _test = partition(frame, split)
    print_report(summary, train_frame)
    print(f"\nwrote {config.REPORTS_DIR / SUMMARY_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
