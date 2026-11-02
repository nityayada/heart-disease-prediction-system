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
| 3 | Preprocessing pipeline and baselines | 7 CV runs, 100 tests green |
| 4 | Random Forest / XGBoost and tuning | 3 tuned families, recall-oriented thresholds |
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
make train                # cross-validate the baselines on the training split
make tune                 # tune LR/RF/XGBoost and select decision thresholds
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
src/splits.py         persisted train/test split and modelling-frame loading
src/features.py       feature groups and the leak-free preprocessing pipeline
src/train.py          cross-validated baseline matrix, metrics, run logging
src/tune.py           randomised search and recall-oriented threshold selection
notebooks/            01_eda, 02_cleaning, 03_modeling, 04_tuning (thin wrappers around src/)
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

## Baseline results (Phase 3)

918 modelling rows (the two flagged duplicates are held back). A target-stratified
80/20 split gives **734 train / 184 test** rows; the split is persisted to
`models/split.json`, and every number below is 5-fold cross-validation on the
training partition only. The test rows stay untouched until Phase 5.

| Run | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| LR, median + indicators | 0.808 | 0.819 | 0.840 | 0.828 | 0.895 ± 0.026 | 0.906 |
| LR, KNN + indicators | 0.811 | 0.821 | 0.842 | 0.831 | 0.894 ± 0.027 | 0.905 |
| LR, iterative + indicators | 0.809 | 0.821 | 0.840 | 0.829 | 0.895 ± 0.026 | 0.906 |
| LR, median, no indicators | 0.801 | 0.816 | 0.832 | 0.822 | 0.880 ± 0.020 | 0.888 |
| LR, KNN, no indicators | 0.804 | 0.810 | 0.847 | 0.827 | 0.880 ± 0.021 | 0.889 |
| LR, iterative, no indicators | 0.804 | 0.814 | 0.840 | 0.826 | 0.881 ± 0.020 | 0.889 |
| Dummy (prior) | 0.553 | 0.553 | 1.000 | 0.712 | 0.500 | 0.553 |

The dummy's 0.553 accuracy and 0.712 F1 are an artefact of the 55% prior: at a
0.5 threshold it labels everyone as diseased. Its 0.500 ROC-AUC is the honest
score, which is why ROC-AUC and PR-AUC drive the comparison.

Two findings:

- **Imputation choice does not matter here.** Median, KNN and iterative land
  within 0.002 ROC-AUC of each other, far inside one fold's standard deviation.
  Phase 4 uses the simplest option, median.
- **Missing indicators are worth about +0.015 ROC-AUC.** That is real but well
  under one fold's spread (~0.026). The `ca`-missingness site proxy is not
  handing the model a shortcut; it adds a little signal and the ablation shows
  the honest size of the effect. Phase 4 keeps them on, subject to the
  leave-one-site-out check.

Reproduce with `make train`; the table is written to
[`reports/cv_results.csv`](reports/cv_results.csv) and plotted in
[`reports/figures/cv_comparison.png`](reports/figures/cv_comparison.png).

## Tuned models (Phase 4)

Each family got a 40-draw `RandomizedSearchCV` over 5 stratified folds, still on
the 734 training rows only. Preprocessing stayed fixed at median imputation with
missing indicators on, so the search budget went to the model itself. Decision
thresholds come from out-of-fold scores: the highest precision among thresholds
that reach **recall ≥ 0.90**, which leaves margin above the PRD's 0.85 target.

| Family | ROC-AUC | PR-AUC | Threshold | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.897 ± 0.024 | 0.907 | 0.41 | 0.800 | 0.906 | 0.850 | 0.883 |
| XGBoost | 0.893 ± 0.023 | 0.897 | 0.40 | 0.794 | 0.901 | 0.844 | 0.878 |
| Random Forest | 0.890 ± 0.026 | 0.897 | 0.40 | 0.794 | 0.904 | 0.846 | 0.880 |

Precision/recall/F1/F2 are measured at each model's own threshold; ROC-AUC and
PR-AUC are threshold-free.

What the tuning showed:

- **No tree model beat the linear baseline.** The best tuned model gains about
  0.002 ROC-AUC over Phase 3, and all three families sit inside one fold's
  standard deviation of each other. On 734 rows and 13 coarse clinical features
  there is little non-linear structure left to find. Phase 5 chooses between them
  on the holdout and leave-one-site-out, not on this table.
- **Class weighting is data-dependent, so it was tuned.** Random Forest selected
  `class_weight="balanced"`; XGBoost selected `scale_pos_weight=1.0` and LR
  selected no weighting. Hard-coding either choice would have been arbitrary.
- **The 0.5 default is too conservative for a screening model.** At 0.5 recall
  is 0.82-0.85; the chosen ~0.40 thresholds recover ~0.90 recall for a precision
  cost of roughly 0.02-0.04. The thresholds are stored on each `model_runs` row
  and will be reused by the app.

The search, summary and full threshold sweep are in
[`reports/tuning_results.csv`](reports/tuning_results.csv),
[`reports/tuning_summary.csv`](reports/tuning_summary.csv) and
[`reports/threshold_analysis.csv`](reports/threshold_analysis.csv); the curves
are in [`reports/figures/threshold_tradeoff.png`](reports/figures/threshold_tradeoff.png).
Reproduce with `make tune` (`--n-iter` and `--recall-floor` are configurable).

## Limitations

- **Small dataset:** 920 records, only 299 with every feature measured.
- **Severe site shift:** disease prevalence ranges from 36.1% (Hungarian) to
  93.5% (Switzerland, with just 8 healthy patients). A pooled model partly learns
  hospital identity, so leave-one-site-out results are reported with their raw
  confusion counts.
- **Missingness is not random:** `ca` is 66% missing and its absence identifies
  "not Cleveland" with 98.5% accuracy, making missing indicators a site proxy.
  Phase 3 measures the effect rather than assuming it: the indicators add only
  ~0.015 ROC-AUC.
- **Pooled CV is optimistic:** every fold contains all four hospitals, so the
  model can learn site-specific patterns that would not transfer to a new
  hospital. Leave-one-site-out in Phase 5 is the honest test.
- **Threshold selection is optimistic too:** each model's threshold is chosen on
  the same out-of-fold scores used to report it. Phase 5 checks whether recall
  survives on rows the search never saw.
- **No clinical validation.** Results are indicative, not diagnostic.
