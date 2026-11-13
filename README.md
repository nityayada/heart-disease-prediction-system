# Heart Disease Prediction System

An end-to-end machine learning project that estimates the likelihood of heart
disease from routine clinical measurements. It covers the full lifecycle: raw
UCI data ingestion into PostgreSQL, cleaning with a written audit trail,
leak-free model training and comparison, and a web app that turns a patient
form into a risk estimate with an explanation.

> **Disclaimer:** This is an educational project. It is **not** a medical
> device and must not be used for diagnosis, treatment or any clinical decision.

## Key results

- **0.935 ROC-AUC / 0.931 recall / 0.841 precision** on 184 held-out patients,
  at the validated threshold of 0.41.
- **0.866 ROC-AUC under leave-one-site-out** across four hospitals, against
  0.935 pooled — the honest estimate of transfer to a new site.
- **Logistic regression beat Random Forest and XGBoost** on both holdout and
  transfer, so the simpler model ships.
- The gap is explained: 920 rows, heavy site shift (36% to 93.5% prevalence) and
  non-random missingness. The model is a demonstration, not a screening tool.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Setup, Python environment, Postgres, raw ingestion | ingestion verified (920 rows) |
| 2 | EDA and cleaning with a cleaning log | cleaned 920 rows, 11 logged decisions |
| 3 | Preprocessing pipeline and baselines | 7 CV runs, 100 tests green |
| 4 | Random Forest / XGBoost and tuning | 3 tuned families, recall-oriented thresholds |
| 5 | Evaluation, leave-one-site-out, SHAP | holdout 0.935 ROC-AUC, LOSO 0.866; logistic chosen |
| 6 | FastAPI web application | form, result page, JSON API, prediction logging; 190 tests |
| 7 | Documentation and polish | README, architecture, pinned requirements, lessons learned |

## Stack

Python 3.11, pandas/NumPy, scikit-learn, XGBoost, SHAP, PostgreSQL 16 +
SQLAlchemy 2.x, FastAPI + Jinja2, pytest, ruff/black.

## Architecture

```mermaid
flowchart LR
    A[UCI archive<br/>4 site files] --> B[(raw_patients<br/>920 rows, VARCHAR)]
    B --> C[Cleaning<br/>11 logged rules]
    C --> D[(clean_patients<br/>920 rows, typed)]
    D --> E[Stratified split<br/>734 train / 184 test]
    E --> F[Preprocessing pipeline<br/>impute, scale, one-hot]
    F --> G[LR / RF / XGBoost<br/>5-fold CV + tuning]
    G --> H[Holdout + LOSO<br/>thresholds + SHAP]
    H --> I[best_pipeline.joblib<br/>model_metadata.json]
    I --> J[FastAPI<br/>HTML + JSON]
    D --> J
    J --> K[(predictions)]
```

Preprocessing is part of the saved pipeline, so the web app and the holdout
evaluation apply exactly the same imputation, scaling and encoding. The split is
written to `models/split.json` and the reported metrics always name the fit they
came from.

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
make evaluate             # score the holdout, run LOSO and SHAP, save the model
make app                  # serve the web app on http://127.0.0.1:8000
make notebooks            # re-execute the notebooks and regenerate figures
make test
```

`make help` lists every target. Stop the database with `make db-down`; data
survives in the `pgdata` volume.

The Makefile is the reproducible path: `make train` and `make tune` log every
run to `model_runs`, and `make evaluate` writes the two artefacts the app loads.
Tuning and leave-one-site-out dominate the runtime. To install without uv, use
the pinned export `pip install -r requirements.txt`; regenerate it with
`make requirements`. The test and notebook tools live in the `dev` dependency
group (`uv sync` installs them by default).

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
src/evaluate.py       holdout metrics, leave-one-site-out, SHAP, final model choice
app/main.py           FastAPI application: routes, payload parsing, logging
app/schemas.py        Pydantic input ranges and the JSON response contract
app/predictor.py      model loading, risk bands, grouped SHAP explanations
app/templates/        Jinja2 form, result page and shared layout
app/static/           stylesheet for the form and result page
notebooks/            01_eda, 02_cleaning, 03_modeling, 04_tuning, 05_evaluation
tests/                unit and integration tests for every stage above
data/raw/             original UCI files, never edited
reports/              cleaning log, metrics, figures and screenshots
models/               best_pipeline.joblib (gitignored) and model_metadata.json
requirements.txt      pinned runtime export of uv.lock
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
training partition only. The test rows were reserved for the single evaluation
in Phase 5.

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
  there is little non-linear structure left to find. Phase 5 judged them on the
  holdout and leave-one-site-out instead of this table, and logistic regression
  won both.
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

## Holdout and transfer (Phase 5)

The 184 reserved rows were scored once, then each model was retrained on three
hospitals and tested on the fourth (leave-one-site-out, all 918 rows). Bootstrap
intervals are 1,000 stratified resamples.

| Model | Holdout ROC-AUC (95% CI) | Recall | Precision | F1 | Brier | LOSO ROC-AUC | LOSO recall | LOSO FP |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.935 (0.900-0.965) | 0.931 | 0.841 | 0.884 | 0.103 | 0.866 | 0.876 | 133 |
| XGBoost | 0.929 (0.890-0.961) | 0.941 | 0.814 | 0.873 | 0.105 | 0.829 | 0.915 | 213 |
| Random Forest | 0.924 (0.882-0.958) | 0.922 | 0.817 | 0.866 | 0.115 | 0.857 | 0.921 | 199 |

Metrics are at each model's validated threshold (0.40-0.41). At the 0.5 default
the logistic model's recall is 0.902; moving to 0.41 recovers 3 more diseased
patients for 2 extra false alarms. The overlapping intervals mean the holdout
alone cannot rank these models — the LOSO column is what separates them.

**Transfer is worse than pooled CV, and the gap is largest where the data is
thinnest.** Logistic Regression holds up on Cleveland (0.883 ROC-AUC) and
Hungarian (0.903), but falls to 0.731 on VA and 0.741 on Switzerland. Switzerland
is 93.5% diseased, so a model that mostly predicts "disease" scores well there
without clinical skill; its recall is 0.861 but the fold says little about
transfer. The tree models buy recall by flagging far more patients (213 false
positives for XGBoost), which is why they lose the LOSO comparison.

**Chosen model: Logistic Regression.** The rule was fixed before looking:
holdout recall >= 0.85, then highest LOSO ROC-AUC, then lowest Brier. It leads on
the first two. `models/best_pipeline.joblib` is refitted on all 918 non-duplicate
rows for deployment, while `models/model_metadata.json` records that the reported
metrics come from the 734-row training fit — never overstate what was measured.

**What drives predictions.** SHAP on the holdout puts `cp_4` (asymptomatic chest
pain) first by a wide margin, then `slope_2`, `oldpeak`, `ca_0` and `thalach`.
Missing indicators appear in the top ten (`thal__missing__`,
`missingindicator_chol`), consistent with the Phase 3 ablation: real but modest
signal, not a site shortcut.

**Errors.** 7 false negatives and 18 false positives on 184 rows. Missed cases
are concentrated in Hungarian patients (5 of 7): men with atypical or
asymptomatic chest pain and a high maximum heart rate. False positives are not
borderline calls — their median score is 0.72 — so the model is confidently
wrong on a few feature combinations rather than uniformly uncertain. Full rows
are in [`reports/error_analysis.csv`](reports/error_analysis.csv).

Artefacts: [`reports/test_metrics.csv`](reports/test_metrics.csv),
[`reports/loso_summary.csv`](reports/loso_summary.csv),
[`reports/loso_results.csv`](reports/loso_results.csv),
[`reports/shap_global.csv`](reports/shap_global.csv), and figures for confusion
matrices, ROC/PR curves, calibration, global SHAP and individual explanations.
Reproduce with `make evaluate`.

## Web application (Phase 6)

`make app` serves a FastAPI application on <http://127.0.0.1:8000>. The app
loads `models/best_pipeline.joblib` and `models/model_metadata.json` once at
startup, so it fails fast with a pointer to `make evaluate` if the artefacts are
missing. Every prediction is written to the `predictions` table; the rest of the
page keeps working if PostgreSQL is down.

![Prediction form](reports/screenshots/app_form.png)

The form asks for the 13 model inputs with clinical labels and units. `chol`,
`ca` and `thal` are optional — they are the high-missingness columns, and
leaving them blank sends `NULL` through the same imputation the model was
trained with instead of forcing a guess. All other fields are required and
validated on both sides: HTML `min`/`max` for the browser, Pydantic ranges for
the server.

![Prediction result](reports/screenshots/app_result.png)

The result page shows the probability, a risk band, the decision threshold, the
five largest SHAP contributions grouped back to original features, and the
holdout metrics from `model_metadata.json`. Bands are tied to the validated
threshold `T = 0.41` rather than arbitrary cutoffs:

| Band | Probability | Meaning |
|---|---|---|
| Low | `p < 0.205` | below half the threshold |
| Medium | `0.205 <= p < 0.41` | below the decision boundary |
| High | `p >= 0.41` | at or above the validated boundary |

### Endpoints

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/` | HTML form with labels, units and disclaimer |
| `POST` | `/predict` | HTML result by default; JSON with `?format=json` or `Accept: application/json` |
| `GET` | `/health` | `{status, model_loaded, threshold, database}` |

Form and JSON bodies are both accepted. The JSON contract is the same one the
HTML page is rendered from:

```bash
curl -s http://127.0.0.1:8000/predict?format=json \
  -H 'Content-Type: application/json' \
  -d '{
    "age": 61, "sex": 1, "cp": 3, "trestbps": 145, "chol": 250,
    "fbs": 0, "restecg": 1, "thalach": 160, "exang": 0,
    "oldpeak": 0.8, "slope": 2, "ca": 0, "thal": 7
  }' | python -m json.tool
```

```json
{
  "probability": 0.68,
  "percent": 68.0,
  "risk_level": "high",
  "threshold": 0.41,
  "positive": true,
  "factors": [
    {
      "feature": "cp",
      "label": "Chest pain type",
      "detail": "non-anginal pain",
      "contribution": -0.7284,
      "direction": "decreases"
    }
  ],
  "model": {
    "model_name": "LogisticRegression",
    "family": "logistic",
    "threshold": 0.41,
    "holdout_recall": 0.9314,
    "holdout_roc_auc": 0.9347,
    "trained_rows": 918
  },
  "disclaimer": "..."
}
```

Invalid input returns `422`; HTML requests get the form back with per-field
messages and their previous values, JSON requests get FastAPI's error list.
Malformed JSON returns `400`. A warm prediction (including SHAP) takes roughly
15-90 ms in-process, well inside the PRD's 500 ms target.

`app/predictor.py` aggregates one-hot columns (`cp_4`, `thal___missing__`,
`missingindicator_chol`) back to the 13 clinical features before showing them,
and `app/main.py` reads the decision threshold from metadata rather than
hard-coding 0.5. The app never refits anything at request time.

## Lessons learned

- **Imputation tuning was noise; missingness treatment was not.** Median, KNN
  and iterative imputation landed within 0.002 ROC-AUC, but adding missing
  indicators moved the score by about 0.015. On this dataset the fact that a
  value is absent carries more information than the guessed value.
- **Complexity did not pay.** Tuned Random Forest and XGBoost stayed inside one
  fold's standard deviation of logistic regression on pooled CV, then lost on
  both the holdout and leave-one-site-out. With 734 training rows and 13 coarse
  features, the simpler model was the right default.
- **Pooled CV flatters transfer.** The same model scored 0.935 on the random
  holdout and 0.866 when a whole hospital was held out, with 0.73-0.74 on the
  two smallest sites. Both numbers belong in the report; only the second one
  answers "what happens at a new hospital?".
- **The decision threshold is a product decision.** At 0.5 the model misses more
  diseased patients; at 0.41 it recovers recall for a small precision cost. The
  rule — highest precision subject to out-of-fold recall >= 0.90 — was fixed
  before looking, and the app reads the resulting value from metadata instead of
  hard-coding 0.5.
- **Small samples make close rankings meaningless.** The bootstrap interval for
  the winning ROC-AUC spans roughly 0.90-0.97. The project reports intervals and
  confusion counts rather than treating a 0.006 difference as a result.
- **Explainability is not causality.** SHAP says which inputs moved this
  model's output, not which measurements caused the disease. The result page
  says so explicitly.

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
  hospital. Phase 5 measured the gap: 0.935 on the holdout but 0.866 under
  leave-one-site-out, and 0.73-0.74 on the two smallest sites.
- **Threshold selection is optimistic too:** each model's threshold is chosen on
  the same out-of-fold scores used to report it. On the holdout the chosen
  threshold still improved recall (0.902 -> 0.931), but a single 184-row check
  is a weak guarantee.
- **The holdout is small:** 184 rows and 102 diseased patients. The bootstrap
  interval for ROC-AUC spans roughly 0.90-0.97, so differences of a few
  thousandths between models are not meaningful.
- **No clinical validation.** Results are indicative, not diagnostic.
- **The web app inherits every limitation above.** Its risk bands are the
  model's validated threshold split in half, so they carry the same uncertainty
  as the 184-row holdout. The disclaimer appears on every page for that reason.

## License

Released under the [MIT License](LICENSE). The UCI Heart Disease dataset keeps
its own terms; see the [dataset page](https://archive.ics.uci.edu/dataset/45/heart+disease).

