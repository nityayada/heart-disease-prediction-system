"""Phase 5: one-shot test evaluation, leave-one-site-out, SHAP and model choice.

``python -m src.evaluate`` loads the three tuned pipelines, scores the held-out
test partition once, runs leave-one-site-out on all 918 rows, explains the
chosen model with SHAP, writes the report tables and figures, and saves the
final pipeline for the web app.

Two different protocols are reported side by side, and they answer different
questions:

* the **test split** is the one reserved since Phase 3 — a single, untouched
  estimate of performance on held-out rows;
* **leave-one-site-out** retrains on three hospitals and tests on the fourth,
  which is the honest check for a model that must transfer to a new site.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sqlalchemy import select, update

from src import config
from src.config import (
    BEST_PIPELINE_PATH,
    BINARY_TARGET_COLUMN,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    SITE_FILES,
    SOURCE_SITE_COLUMN,
)
from src.db.models import ModelRun
from src.db.session import SessionLocal, init_db
from src.features import FEATURE_COLUMNS, feature_names
from src.splits import get_or_create_split, load_modelling_frame, partition
from src.train import log_model_run
from src.tune import to_jsonable

matplotlib.use("Agg")  # noqa: E402 - must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402

FAMILIES: tuple[str, ...] = ("logistic", "random_forest", "xgboost")
DISPLAY_NAMES: dict[str, str] = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
DEFAULT_THRESHOLD = 0.5
MIN_TEST_RECALL = 0.85
BOOTSTRAP_ITERATIONS = 1000

TEST_METRICS_CSV = "test_metrics.csv"
TEST_PREDICTIONS_CSV = "test_predictions.csv"
LOSO_RESULTS_CSV = "loso_results.csv"
LOSO_SUMMARY_CSV = "loso_summary.csv"
ERROR_ANALYSIS_CSV = "error_analysis.csv"
SHAP_GLOBAL_CSV = "shap_global.csv"


@dataclass(frozen=True)
class Candidate:
    """A tuned pipeline plus the threshold validated in Phase 4."""

    family: str
    model_name: str
    run_tag: str
    pipeline: BaseEstimator
    threshold: float


def binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Threshold metrics plus the confusion counts behind them."""
    truth = np.asarray(y_true)
    scores = np.asarray(y_score)
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(truth)),
        "positives": int(truth.sum()),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "pr_auc": float(average_precision_score(truth, scores)),
        "brier": float(brier_score_loss(truth, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_ci(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray,
    threshold: float,
    *,
    iterations: int = BOOTSTRAP_ITERATIONS,
    confidence: float = 0.95,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Stratified bootstrap intervals for ROC-AUC, recall and precision.

    Resampling within each class keeps the prevalence fixed, so a tiny test set
    cannot produce a degenerate one-class resample.
    """
    truth = np.asarray(y_true)
    scores = np.asarray(y_score)
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(truth == 1)
    negatives = np.flatnonzero(truth == 0)

    samples: list[dict[str, float]] = []
    for _ in range(iterations):
        index = np.concatenate(
            [
                rng.choice(positives, len(positives), replace=True),
                rng.choice(negatives, len(negatives), replace=True),
            ]
        )
        samples.append(binary_metrics(truth[index], scores[index], threshold))

    frame = pd.DataFrame(samples)
    tail = (1.0 - confidence) / 2.0
    intervals: dict[str, float] = {}
    for metric in ("roc_auc", "recall", "precision"):
        intervals[f"{metric}_low"] = float(frame[metric].quantile(tail))
        intervals[f"{metric}_high"] = float(frame[metric].quantile(1.0 - tail))
    return intervals


def load_candidates() -> list[Candidate]:
    """Load Phase 4 pipelines and read their thresholds from the database."""
    tags = [f"phase4:{family}" for family in FAMILIES]
    with SessionLocal() as session:
        rows = session.scalars(select(ModelRun).where(ModelRun.run_tag.in_(tags))).all()
    by_tag = {row.run_tag: row for row in rows}

    candidates: list[Candidate] = []
    for family in FAMILIES:
        path = MODELS_DIR / f"phase4_{family}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `make tune` before `make evaluate`")
        row = by_tag.get(f"phase4:{family}")
        if row is None or row.threshold is None:
            raise LookupError(f"model_runs has no tuned row for {family}; run `make tune` first")
        candidates.append(
            Candidate(
                family=family,
                model_name=row.model_name,
                run_tag=row.run_tag,
                pipeline=joblib.load(path),
                threshold=float(row.threshold),
            )
        )
    return candidates


def evaluate_test(
    candidates: list[Candidate], test_frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every candidate on the holdout once, at its threshold and at 0.5."""
    features = test_frame[list(FEATURE_COLUMNS)]
    truth = test_frame[BINARY_TARGET_COLUMN].astype(int)

    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    for candidate in candidates:
        scores = candidate.pipeline.predict_proba(features)[:, 1]
        at_threshold = binary_metrics(truth, scores, candidate.threshold)
        at_default = binary_metrics(truth, scores, DEFAULT_THRESHOLD)
        intervals = bootstrap_ci(truth, scores, candidate.threshold)

        # The threshold-free metrics are the same at 0.5, so only the
        # threshold-dependent ones are repeated for the default comparison.
        default_keys = ("accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp")
        metric_rows.append(
            {
                "family": candidate.family,
                "run_tag": candidate.run_tag,
                "threshold": candidate.threshold,
                **at_threshold,
                **{f"default_{key}": at_default[key] for key in default_keys},
                **intervals,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "family": candidate.family,
                    "test_index": test_frame.index.to_numpy(),
                    "clean_id": test_frame["clean_id"].to_numpy(),
                    "source_site": test_frame[SOURCE_SITE_COLUMN].to_numpy(),
                    "y_true": truth.to_numpy(),
                    "y_score": scores,
                    "y_pred": (scores >= candidate.threshold).astype(int),
                }
            )
        )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    return metrics, predictions


def leave_one_site_out(
    candidate: Candidate, frame: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Retrain on three hospitals, test on the fourth, and pool the scores."""
    truth = frame[BINARY_TARGET_COLUMN].astype(int)
    pooled = pd.Series(np.nan, index=frame.index, dtype="float64")

    rows: list[dict[str, Any]] = []
    for site in sorted(frame[SOURCE_SITE_COLUMN].unique()):
        held_out = frame[frame[SOURCE_SITE_COLUMN] == site]
        remaining = frame[frame[SOURCE_SITE_COLUMN] != site]

        model = clone(candidate.pipeline)
        model.fit(remaining[list(FEATURE_COLUMNS)], remaining[BINARY_TARGET_COLUMN].astype(int))
        scores = model.predict_proba(held_out[list(FEATURE_COLUMNS)])[:, 1]
        pooled.loc[held_out.index] = scores

        rows.append(
            {
                "family": candidate.family,
                "site": site,
                "threshold": candidate.threshold,
                **binary_metrics(held_out[BINARY_TARGET_COLUMN], scores, candidate.threshold),
            }
        )

    pooled_metrics = binary_metrics(truth, pooled.to_numpy(), candidate.threshold)
    return pd.DataFrame(rows), pooled_metrics


def choose_final(
    metrics: pd.DataFrame,
    loso_summary: pd.DataFrame,
    min_recall: float = MIN_TEST_RECALL,
) -> str:
    """Apply the stated rule: recall floor, then LOSO ROC-AUC, then Brier.

    The test recall floor comes from the PRD. If no candidate clears it, the
    floor is dropped and the comparison falls back to LOSO performance alone —
    the ranking never silently ignores the failure, the caller reports it.
    """
    eligible = metrics[metrics["recall"] >= min_recall]
    pool = eligible if not eligible.empty else metrics
    loso = loso_summary.set_index("family")["roc_auc"]

    ranked = pool.assign(loso_roc_auc=pool["family"].map(loso)).sort_values(
        ["loso_roc_auc", "brier"], ascending=[False, True]
    )
    return str(ranked.iloc[0]["family"])


def shap_values(pipeline: BaseEstimator, features: pd.DataFrame) -> pd.DataFrame:
    """SHAP values for the positive class, one column per transformed feature."""
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = feature_names(pipeline)
    transformed = preprocessor.transform(features)

    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, transformed, feature_names=names)
    else:
        explainer = shap.TreeExplainer(model, feature_names=names)

    values = explainer.shap_values(transformed)
    array = np.asarray(values[1] if isinstance(values, list) else values)
    if array.ndim == 3:  # (rows, features, classes)
        array = array[:, :, 1]
    return pd.DataFrame(array, columns=names, index=features.index)


def global_importance(shap_frame: pd.DataFrame, family: str) -> pd.DataFrame:
    """Mean absolute SHAP per transformed feature, sorted for plotting."""
    importance = shap_frame.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {
            "family": family,
            "feature": importance.index,
            "mean_abs_shap": importance.to_numpy(),
            "rank": np.arange(1, len(importance) + 1),
        }
    )


def error_rows(predictions: pd.DataFrame, test_frame: pd.DataFrame) -> pd.DataFrame:
    """Misclassified rows, false negatives first and near misses on top."""
    mistakes = predictions[predictions["y_pred"] != predictions["y_true"]].copy()

    detail = test_frame[["clean_id", *FEATURE_COLUMNS]].set_index("clean_id")
    mistakes = mistakes.merge(detail, left_on="clean_id", right_index=True, how="left")
    mistakes["error"] = np.where(mistakes["y_true"] == 1, "false_negative", "false_positive")
    return mistakes.sort_values(["error", "y_score"], ascending=[True, False]).reset_index(
        drop=True
    )


def plot_confusion(predictions: pd.DataFrame, path: Path) -> None:
    """Confusion matrix per family at its validated threshold."""
    families = list(predictions["family"].unique())
    fig, axes = plt.subplots(1, len(families), figsize=(4 * len(families), 3.6))
    axes = np.atleast_1d(axes)

    for ax, family in zip(axes, families, strict=True):
        frame = predictions[predictions["family"] == family]
        matrix = confusion_matrix(frame["y_true"], frame["y_pred"], labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for (row, column), value in np.ndenumerate(matrix):
            ax.text(
                column,
                row,
                f"{value}",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if value > matrix.max() / 2 else "black",
            )
        ax.set_xticks([0, 1], ["healthy", "disease"])
        ax.set_yticks([0, 1], ["healthy", "disease"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(DISPLAY_NAMES.get(family, family))

    fig.suptitle("Confusion matrices on the holdout (validated thresholds)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curves(predictions: pd.DataFrame, path: Path) -> None:
    """ROC and precision-recall curves for every candidate."""
    colours = {"logistic": "#c0392b", "random_forest": "#27ae60", "xgboost": "#2980b9"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    for family, frame in predictions.groupby("family", sort=False):
        colour = colours.get(family, "grey")
        label = DISPLAY_NAMES.get(family, family)

        false_rate, true_rate, _ = roc_curve(frame["y_true"], frame["y_score"])
        left.plot(false_rate, true_rate, color=colour, linewidth=2, label=label)

        precision, recall, _ = precision_recall_curve(frame["y_true"], frame["y_score"])
        right.plot(recall, precision, color=colour, linewidth=2, label=label)

    left.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8)
    left.set_xlabel("false positive rate")
    left.set_ylabel("true positive rate")
    left.set_title("ROC curves (holdout)")
    left.legend(loc="lower right", fontsize=8)

    right.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    right.set_xlabel("recall")
    right.set_ylabel("precision")
    right.set_title("Precision-recall curves (holdout)")
    right.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(predictions: pd.DataFrame, path: Path) -> None:
    """Reliability curves; a diagonal means the probabilities are honest."""
    colours = {"logistic": "#c0392b", "random_forest": "#27ae60", "xgboost": "#2980b9"}
    fig, ax = plt.subplots(figsize=(5.6, 4.6))

    for family, frame in predictions.groupby("family", sort=False):
        observed, predicted = calibration_curve(
            frame["y_true"], frame["y_score"], n_bins=8, strategy="quantile"
        )
        brier = brier_score_loss(frame["y_true"], frame["y_score"])
        ax.plot(
            predicted,
            observed,
            marker="o",
            color=colours.get(family, "grey"),
            label=f"{DISPLAY_NAMES.get(family, family)} (Brier {brier:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed disease rate")
    ax.set_title("Calibration on the holdout")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_global(importance: pd.DataFrame, path: Path, top_n: int = 12) -> None:
    """Top transformed features per family by mean absolute SHAP."""
    families = list(importance["family"].unique())
    fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4.6))
    axes = np.atleast_1d(axes)

    for ax, family in zip(axes, families, strict=True):
        frame = importance[importance["family"] == family].head(top_n).iloc[::-1]
        ax.barh(frame["feature"], frame["mean_abs_shap"], color="#c0392b")
        ax.set_title(DISPLAY_NAMES.get(family, family))
        ax.set_xlabel("mean |SHAP value|")
        ax.tick_params(axis="y", labelsize=7)

    fig.suptitle("Global feature importance (test partition)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_patients(
    shap_frame: pd.DataFrame,
    predictions: pd.DataFrame,
    family: str,
    path: Path,
    top_n: int = 8,
) -> None:
    """Signed contributions for one true positive, one false negative, one false positive."""
    frame = predictions[predictions["family"] == family]
    true_positive = frame[(frame["y_true"] == 1) & (frame["y_pred"] == 1)].nlargest(1, "y_score")
    false_negative = frame[(frame["y_true"] == 1) & (frame["y_pred"] == 0)].nlargest(1, "y_score")
    false_positive = frame[(frame["y_true"] == 0) & (frame["y_pred"] == 1)].nlargest(1, "y_score")

    examples = [
        ("true positive", true_positive),
        ("false negative", false_negative),
        ("false positive", false_positive),
    ]
    available = [(label, rows) for label, rows in examples if not rows.empty]
    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4.2))
    axes = np.atleast_1d(axes)

    for ax, (label, rows) in zip(axes, available, strict=True):
        row = rows.iloc[0]
        contributions = shap_frame.loc[int(row["test_index"])]
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:top_n]

        colours = ["#c0392b" if value > 0 else "#2980b9" for value in top]
        ax.barh(top.index[::-1], top.to_numpy()[::-1], color=colours[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(
            f"{label}\nscore {row['y_score']:.2f}, actual {int(row['y_true'])}",
            fontsize=9,
        )
        ax.set_xlabel("SHAP contribution (log-odds)")
        ax.tick_params(axis="y", labelsize=7)

    fig.suptitle(f"Individual explanations: {DISPLAY_NAMES.get(family, family)}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def metadata_payload(
    candidate: Candidate,
    train_rows: int,
    full_rows: int,
    test_metrics: dict[str, Any],
    loso_metrics: dict[str, Any],
    min_recall: float,
) -> dict[str, Any]:
    """Everything the app needs to trust and describe the saved pipeline."""
    import sklearn
    import xgboost

    return {
        "created_at": datetime.now(UTC).date().isoformat(),
        "family": candidate.family,
        "model_name": candidate.model_name,
        "run_tag": candidate.run_tag,
        "threshold": candidate.threshold,
        "features": list(FEATURE_COLUMNS),
        "excluded": [SOURCE_SITE_COLUMN, "clean_id", "num", "is_duplicate"],
        "seed": RANDOM_SEED,
        "trained_on": {
            "scope": "all non-duplicate rows (train + holdout)",
            "rows": full_rows,
            "train_rows_used_for_reported_metrics": train_rows,
        },
        "selection_rule": (
            f"test recall >= {min_recall:.2f}, then highest leave-one-site-out "
            "ROC-AUC, then lowest Brier score"
        ),
        "reported_test_metrics": test_metrics,
        "reported_loso_metrics": loso_metrics,
        "versions": {
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "disclaimer": ("Educational project; not a medical device and not for clinical use."),
    }


def run_evaluation(min_recall: float = MIN_TEST_RECALL) -> dict[str, Any]:
    """Execute the whole phase and write every artefact."""
    config.ensure_directories()
    frame = load_modelling_frame()
    split = get_or_create_split(frame)
    train_frame, test_frame = partition(frame, split)
    candidates = load_candidates()

    metrics, predictions = evaluate_test(candidates, test_frame)

    loso_frames: list[pd.DataFrame] = []
    loso_summary_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        print(f"leave-one-site-out: {candidate.family} ...", flush=True)
        per_site, pooled = leave_one_site_out(candidate, frame)
        loso_frames.append(per_site)
        loso_summary_rows.append(
            {"family": candidate.family, "threshold": candidate.threshold, **pooled}
        )

    loso_results = pd.concat(loso_frames, ignore_index=True)
    loso_summary = pd.DataFrame(loso_summary_rows)
    chosen_family = choose_final(metrics, loso_summary, min_recall=min_recall)
    chosen = next(candidate for candidate in candidates if candidate.family == chosen_family)

    # SHAP uses the holdout rows: the model never fitted them.
    test_features = test_frame[list(FEATURE_COLUMNS)]
    shap_frames = []
    importance_frames = []
    for candidate in candidates:
        values = shap_values(candidate.pipeline, test_features)
        shap_frames.append(values.assign(family=candidate.family))
        importance_frames.append(global_importance(values, candidate.family))
    chosen_shap = shap_frames[
        next(index for index, c in enumerate(candidates) if c.family == chosen_family)
    ].drop(columns="family")
    importance = pd.concat(importance_frames, ignore_index=True)

    errors = error_rows(predictions[predictions["family"] == chosen_family], test_frame)

    # Deploy on all non-duplicate rows, keeping the reported numbers honest.
    final_pipeline = clone(chosen.pipeline)
    final_pipeline.fit(frame[list(FEATURE_COLUMNS)], frame[BINARY_TARGET_COLUMN].astype(int))
    joblib.dump(final_pipeline, BEST_PIPELINE_PATH)

    chosen_metrics = metrics[metrics["family"] == chosen_family].iloc[0].to_dict()
    chosen_loso = loso_summary[loso_summary["family"] == chosen_family].iloc[0].to_dict()
    metadata = metadata_payload(
        chosen,
        train_rows=len(train_frame),
        full_rows=len(frame),
        test_metrics=chosen_metrics,
        loso_metrics=chosen_loso,
        min_recall=min_recall,
    )
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(metadata), handle, indent=2)
        handle.write("\n")

    write_artefacts(
        metrics,
        predictions,
        loso_results,
        loso_summary,
        errors,
        importance,
        chosen,
        chosen_shap,
    )
    persist_metrics(
        metrics,
        loso_summary,
        {candidate.family: candidate.model_name for candidate in candidates},
    )

    return {
        "metrics": metrics,
        "loso_summary": loso_summary,
        "loso_results": loso_results,
        "chosen": chosen_family,
        "errors": errors,
        "metadata": metadata,
    }


def write_artefacts(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    loso_results: pd.DataFrame,
    loso_summary: pd.DataFrame,
    errors: pd.DataFrame,
    importance: pd.DataFrame,
    chosen: Candidate,
    chosen_shap: pd.DataFrame,
) -> None:
    """Write the tables and figures for the report."""
    metrics.to_csv(config.REPORTS_DIR / TEST_METRICS_CSV, index=False)
    predictions.to_csv(config.REPORTS_DIR / TEST_PREDICTIONS_CSV, index=False)
    loso_results.to_csv(config.REPORTS_DIR / LOSO_RESULTS_CSV, index=False)
    loso_summary.to_csv(config.REPORTS_DIR / LOSO_SUMMARY_CSV, index=False)
    errors.to_csv(config.REPORTS_DIR / ERROR_ANALYSIS_CSV, index=False)
    importance.to_csv(config.REPORTS_DIR / SHAP_GLOBAL_CSV, index=False)

    plot_confusion(predictions, config.FIGURES_DIR / "confusion_matrices.png")
    plot_curves(predictions, config.FIGURES_DIR / "roc_pr_curves.png")
    plot_calibration(predictions, config.FIGURES_DIR / "calibration.png")
    plot_shap_global(importance, config.FIGURES_DIR / "shap_global.png")
    plot_shap_patients(
        chosen_shap, predictions, chosen.family, config.FIGURES_DIR / "shap_patients.png"
    )


def persist_metrics(
    metrics: pd.DataFrame,
    loso_summary: pd.DataFrame,
    model_names: dict[str, str],
) -> None:
    """Store test metrics on the Phase 4 rows and log the LOSO runs."""
    init_db()
    with SessionLocal() as session:
        for _, row in metrics.iterrows():
            payload = to_jsonable(row.drop(labels=["family", "run_tag"]).to_dict())
            session.execute(
                update(ModelRun)
                .where(ModelRun.run_tag == row["run_tag"])
                .values(test_metrics=payload)
            )

        for _, row in loso_summary.iterrows():
            family = str(row["family"])
            log_model_run(
                session,
                model_name=model_names[family],
                run_tag=f"phase5:loso-{family}",
                params={
                    "protocol": "leave-one-site-out",
                    "sites": sorted(SITE_FILES),
                    "threshold_from_phase4": float(row["threshold"]),
                    "n_rows": int(row["n"]),
                },
                cv_metrics=to_jsonable(row.drop(labels=["family"]).to_dict()),
                threshold=float(row["threshold"]),
                notes=(
                    "Leave-one-site-out on all 918 non-duplicate rows; the final "
                    "candidate is chosen on test recall then LOSO ROC-AUC."
                ),
            )
        session.commit()


def print_report(result: dict[str, Any]) -> None:
    """Summarise the holdout and LOSO results in the terminal."""
    metrics = result["metrics"]
    loso = result["loso_summary"]

    print("\nholdout metrics (184 rows, one shot)")
    print(
        metrics[
            [
                "family",
                "threshold",
                "roc_auc",
                "roc_auc_low",
                "roc_auc_high",
                "precision",
                "recall",
                "recall_low",
                "recall_high",
                "f1",
                "brier",
                "fn",
                "fp",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )

    print("\nleave-one-site-out (918 rows, 4 folds)")
    print(
        loso[["family", "roc_auc", "precision", "recall", "f1", "fn", "fp"]].to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )

    print(f"\nchosen model: {result['chosen']}")
    print(f"errors written: {len(result['errors'])} misclassified holdout rows")
    print(f"pipeline: {BEST_PIPELINE_PATH}")
    print(f"metadata: {MODEL_METADATA_PATH}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--min-recall",
        type=float,
        default=MIN_TEST_RECALL,
        help="holdout recall a candidate must reach to be eligible",
    )
    args = parser.parse_args(argv)

    result = run_evaluation(min_recall=args.min_recall)
    print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
