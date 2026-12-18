# Architecture and Project Design

This document explains how the student-performance project is organized, how
data moves through each phase, and why the training, evaluation, and deployment
design is structured the way it is.

## 1. Purpose and scope

The project predicts `G3` (final grade, 0-20) for a mathematics student from 30
features available before the final grade. It is a screening and early-warning
demonstration, not an automatic decision system.

In scope:

- Data preparation into 30 modeling features.
- Exploratory analysis of the mathematics dataset.
- Regression model comparison, tuning, evaluation, interpretation, and
  uncertainty calibration.
- A validated API and browser frontend for individual predictions.
- Tests and reports that document the results and limitations.

Out of scope:

- Causal inference about why a student received a grade.
- High-stakes automatic decisions such as admissions, discipline, or
  resource allocation.
- Real-time monitoring, authentication, or production-grade infrastructure.
- Models that use `G1` or `G2` unless a separate task and availability
  assumptions are defined.

## 2. Phase map

| Phase | Question answered | Primary artifacts |
|---|---|---|
| 2 | What are the 30 modeling features and the `G3` target? | `data/processed/*.csv` |
| 3 | What do the data look like, and what are the data-quality findings? | `notebooks/03-machine-learning.ipynb`, `reports/exploratoy-data-analaysis.md` |
| 4 | Which simple regression model works best on a held-out test set? | `models/best_model.joblib`, `models/metrics.json`, `models/model_comparison.csv`, `src/train_models.py` |
| 5 | How stable and interpretable is the selected model, and how uncertain are its predictions? | `models/phase5/*`, `src/phase5.py`, `notebooks/04-...ipynb`, `reports/phase5-model-evaluation-report.md` |
| 6 | How can the final model be used by an application? | `src/deploy_api.py`, `web/*`, `tests/test_api.py`, `reports/phase6-deployment-report.md` |

The phase numbering follows the project narrative. The repository contains the
processed phase 2 data and the phase 3-6 code/reports; the original phase 2
source notebook/script is not included in this snapshot.

## 3. System overview

```text
Raw UCI files
  data/raw/student-mat.csv
        |
        |  phase 2 feature engineering (source not in this snapshot)
        v
Processed tables
  data/processed/X_train.csv, X_test.csv, y_train.csv, y_test.csv
        |
        +---------------------------+
        |                           |
        v                           v
Phase 4: src/train_models.py    Phase 5: src/phase5.py
  compare 5 candidates              full-data 316/79 split (seed 2026)
  5-fold CV, seed 42                repeated CV, nested CV, Optuna, RFECV
  select/tune random forest         select/refit final random forest
        |                           |
        v                           v
models/best_model.joblib      models/phase5/final_model.joblib
models/metrics.json           models/phase5/phase5_metrics.json
models/model_comparison.csv   SHAP/PDP/subgroup/tuning artifacts
        |                           |
        +--------------+------------+
                       |
                       v
        Phase 6: FastAPI (src/deploy_api.py)
          - loads model and metrics at import
          - validates 30 raw features with Pydantic
          - predicts with the fitted pipeline
          - computes TreeExplainer SHAP and aggregates to original features
          - returns constant-width 80%/95% conformal intervals
                       |
                       v
        Browser frontend (web/index.html, styles.css, app.js)
          POST /api/predict, GET /api/model, GET /api/health
          render grade, intervals, top drivers, metadata, debugger
```

The API also serves the static frontend from `/` and `/static/*`. In the default
local deployment, the browser and API share an origin, so no CORS policy is
needed. CORS is available when the frontend is hosted separately.

## 4. Data layer

### 4.1 Raw and processed data

The raw directory contains the UCI Student Performance files, including:

- `data/raw/student-mat.csv` - mathematics track, used for modeling.
- `data/raw/student-por.csv` - Portuguese track, not used by the current model.
- `data/raw/student-merge.R` and `data/raw/student.txt` - supporting/raw files.

The processed directory contains the phase 2 modeling tables:

- `X_train.csv` - 316 rows by 30 features.
- `X_test.csv` - 79 rows by 30 features.
- `y_train.csv` - 316 target values.
- `y_test.csv` - 79 target values.

The processed tables are the direct input to `src/train_models.py` and
`src/phase5.py`. The phase 5 script concatenates the train and test tables to
recreate the full 395-row dataset, then creates a new 316/79 development/holdout
split with seed 2026.

The phase 2 source code is not included. If the processed tables need to be
regenerated, use the original phase 2 workflow and keep the same feature
definitions and target encoding. Do not change the feature set without updating
the API schema, frontend, tests, and reports.

### 4.2 Feature and target definitions

The modeling features are the 30 phase 2 columns:

- 13 numeric: `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`,
  `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`.
- 17 categorical: `school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`,
  `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`,
  `nursery`, `higher`, `internet`, `romantic`.

The target is `G3`, the final grade. `G1` and `G2` are not features. The
dataset has no missing values or duplicate rows in the modeling tables.

The full feature dictionary, ranges, and allowed categories are in
`docs/data-and-model.md`.

### 4.3 Split strategy

There are two distinct split strategies:

- **Phase 4:** an 80/20 random split with `random_state=42`, producing 316
  training rows and 79 test rows. The test set is held out until the final
  comparison and is used for the reported test metrics.
- **Phase 5:** the full 395 rows are split into 316 development and 79 holdout
  rows with `random_state=2026`. The holdout is not used for tuning, feature
  selection, or model selection. It is used once for final evaluation and to
  check conformal coverage.

The phase 4 and phase 5 splits are not the same partition, even though both
produce 316/79 rows. This is intentional: phase 5 creates a fresh evaluation
realization for its own protocol.

All preprocessing is fitted inside each model pipeline on training data only.
This prevents leakage from the holdout/test set into imputation, scaling, or
one-hot encodings.

## 5. Training and evaluation layers

### 5.1 Shared preprocessing

Both `src/train_models.py` and `src/phase5.py` build a scikit-learn
`ColumnTransformer`:

- Numeric features: median imputation, then standardization.
- Categorical features: most-frequent imputation, then one-hot encoding with
  `handle_unknown="ignore"`.

The preprocessor is the first step of a `Pipeline` followed by the estimator.
As a result, the saved model is self-contained: an API caller can pass raw
feature values and the pipeline performs imputation, scaling, and encoding.

The expanded feature space has 56 columns (13 numeric plus 43 one-hot
categorical columns). The final phase 5 model keeps all 30 original features
rather than a reduced subset. The RFECV experiment retained 50 of 56 expanded
columns but did not improve the final model's CV evidence, so the simpler
full-feature model was preferred.

### 5.2 Phase 4 training

`src/train_models.py`:

1. Loads the processed train/test tables.
2. Defines candidates: mean dummy, linear regression, Ridge, random forest, and
   histogram gradient boosting.
3. Uses 5-fold shuffled KFold cross-validation with `random_state=42` and RMSE
   as the tuning score.
4. Tunes Ridge alpha and the tree/HGB hyperparameters with grid search.
5. Fits the best model on the full training set and evaluates it once on the
   test set.
6. Writes comparison metrics, the fitted pipeline, feature importances, and test
   predictions.

The phase 4 selected model is a 500-tree random forest with unlimited depth,
`max_features=0.5`, and `min_samples_leaf=2`. Its test metrics were MAE 3.044,
RMSE 3.794, and R² 0.298. The phase 4 report documents the full comparison and
the caveat that tuning and evaluation share the training CV for the reported
CV scores.

### 5.3 Phase 5 evaluation and optimization

`src/phase5.py` implements a multi-layer evaluation protocol:

1. **Repeated CV:** 5-fold by 5 repeats (25 fits per model) on the 316 development
   rows for descriptive comparison of Voting, Stacking, Random Forest, Extra
   Trees, Histogram Gradient Boosting, and Ridge.
2. **Nested CV:** 5 outer folds with a 20-candidate random search inside each
   outer training fold for the four final candidates (Random Forest, Extra
   Trees, Histogram Gradient Boosting, Ridge). Nested CV is the selection
   evidence.
3. **Tuning:** 40 Optuna TPE trials per tree model (Random Forest, Extra Trees,
   Histogram Gradient Boosting) and a 20-candidate randomized search for Ridge.
   Random Forest tuning produced a best CV RMSE of 3.8857 (trial 28); its nested
   RMSE was 3.8916.
4. **Feature selection:** RFECV with `step=2` on the expanded space, followed by
   a 3-repeat CV check. RFECV retained 50 of 56 expanded columns; the 3-repeat
   CV result did not show a clear improvement over the full-feature model.
5. **Final selection and fit:** the lowest nested-RMSE candidate is selected,
   then refit on the 316 development rows. Random Forest won with nested RMSE
   3.8916.
6. **Holdout evaluation:** predictions on the 79 holdout rows produce MAE 3.1460,
   RMSE 4.0213, R² 0.2476, mean error -0.0230, 81.01% within 5 points, and
   97.47% within 10 points.
7. **Conformal intervals:** absolute residuals from out-of-fold development
   predictions are used with the finite-sample correction
   `k = ceil((n + 1) * level)`. The 80% threshold is 4.9133 and the 95%
   threshold is 8.3945. Holdout coverage was 79.75% and 97.47%, with average
   widths of 9.8265 and 16.7889 grade points.
8. **Interpretation:** global/local SHAP on the development/holdout data,
   partial dependence for `failures`, `absences`, `studytime`, and `goout`, and
   subgroup metrics for sex, guardian, age group, prior failures, high
   absences, and school support.
9. **Artifacts:** the final pipeline, metrics JSON, holdout predictions, SHAP
   tables/plots, PDP plot, subgroup table, tuning evidence, and selection tables
   are written to `models/phase5/`.

The phase 5 notebook is a review/verification artifact. It reloads the final
model, reconstructs the 316/79 split with seed 2026, and checks predictions and
recomputed metrics against the saved artifacts. `src/phase5.py` remains the
source of truth for the pipeline.

When `models/phase5/tuned_params.json` exists, `src/phase5.py` reuses cached
tuning/CV results. `--retune` discards that cache and reruns the expensive
Optuna/nested tuning. The script still recomputes the final model, holdout
metrics, conformal intervals, interpretation, and artifacts.

### 5.4 Why this design

- **No leakage:** preprocessing is inside each pipeline; the holdout is not used
  for tuning or selection; nested CV estimates the performance of the tuning
  procedure rather than a single fitted model.
- **Model selection discipline:** nested CV is used for the final candidate
  choice, while repeated CV provides a descriptive comparison. The single best
  Optuna trial is not treated as the final estimate.
- **Uncertainty:** conformal intervals use development out-of-fold residuals
  and are evaluated on the holdout. They are constant-width and can extend
  outside 0-20; they are not probability statements about an individual.
- **Interpretation:** SHAP explains the fitted model's behavior, and PDP shows
  average model responses. Both are association-based and can hide interactions.
- **Simplicity:** RFECV is treated as a diagnostic. The final model keeps all
  original features because the reduced subset did not improve the CV evidence
  and would add selection instability.

## 6. API layer

`src/deploy_api.py` is a FastAPI application that:

- Loads `models/phase5/final_model.joblib` and
  `models/phase5/phase5_metrics.json` at import time.
- Defines a Pydantic `StudentFeatures` schema with all 30 fields, types, and
  ranges.
- Converts the validated payload to a one-row DataFrame in the exact feature
  order expected by the pipeline.
- Calls the fitted pipeline to predict `G3`.
- Uses `shap.TreeExplainer` on the transformed input and
  `aggregate_shap` to map one-hot expanded columns back to the 30 original
  features. It returns the base value and the top five contributions by absolute
  magnitude.
- Returns constant-width intervals centered on the prediction using the
  phase 5 conformal thresholds.
- Serves the static frontend at `/` and `/static/*`.
- Configures CORS for localhost/development origins and an optional
  `CORS_ORIGINS` environment variable.

The API performs SHAP computation on every prediction. This adds latency and
CPU use. For high-throughput deployment, predictions could be cached or
explanations moved to a separate service.

The API is a demonstration service. It does not include authentication,
authorization, HTTPS, rate limiting, audit logging, request-size limits, or a
model registry. The model and metrics are loaded at process start; restart the
service after replacing them.

## 7. Frontend layer

The frontend is a static responsive app:

- `web/index.html` defines the grouped 30-field form, result panel, model-info
  panel, and request/response debugger.
- `web/styles.css` provides the visual design, dark mode, responsive layout,
  result scale, interval bar, driver bars, and error states.
- `web/app.js` collects form values, calls `/api/predict`, handles loading and
  errors, renders the grade and intervals, displays top SHAP drivers, loads
  `/api/model` metadata, and clears results on reset.

The frontend uses relative API paths, so it works when served by the same FastAPI
process. It has no build step or Node dependency. The API contract and the form
fields must stay in sync; changing either requires updating the other, the
tests, and the API documentation.

## 8. Testing and verification

`tests/test_api.py` uses FastAPI's `TestClient` and covers:

- health and model metadata;
- a valid prediction, interval containment, five drivers, model name, and
  disclaimer;
- deterministic repeated predictions;
- invalid category, missing field, and out-of-range integer requests (HTTP 422);
- frontend and static asset serving, including all 30 field names.

The suite expects `8 passed`. Additional manual checks included live requests,
`/docs`, `/openapi.json`, and headless Microsoft Edge/Playwright UI checks.
Playwright/Edge were verification tooling, not default project dependencies.

## 9. Deployment topology

Recommended local topology:

```text
Browser -> http://127.0.0.1:8000/ (FastAPI + static frontend)
         -> /api/predict (same process)
```

For a separately hosted frontend:

```text
Browser -> frontend origin (for example http://localhost:5173)
        -> API origin (http://127.0.0.1:8000), with CORS_ORIGINS configured
        or /api proxied by the frontend server
```

For production, use an ASGI server/process manager, TLS termination,
authentication/authorization, rate limiting, request-size limits, structured
logging, health checks, monitoring, and a model registry. Run multiple workers
only after accounting for per-worker model loading and SHAP CPU cost. Version
the model artifact and metrics together, and retrain/retire the model when the
cohort, feature distribution, or deployment population changes.

## 10. Extension points

- **New model:** add a candidate to `src/train_models.py` or
  `src/phase5.py`, tune/select under the existing protocol, update the metrics
  and reports, and verify the selected model's API metadata.
- **New features:** update the phase 2 processed tables, API schema, frontend
  form, tests, and documentation together. Keep the feature order consistent
  with the saved pipeline.
- **New endpoint:** add a Pydantic model and route in `src/deploy_api.py`, then
  add a `TestClient` test for success and validation failures.
- **Frontend changes:** edit `web/`, restart or refresh the static server, and
  re-run the API/static tests. A separate build step is not required.
- **Deployment hardening:** add authentication, TLS, rate limiting, logging,
  monitoring, and a model registry before exposing the service beyond a trusted
  network.