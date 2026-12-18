# Student Performance Analytics

An end-to-end project for predicting a student's final grade (`G3`, 0-20) from 30
student characteristics and study habits. The project covers exploratory analysis,
baseline model comparison, evaluation/interpretation/optimization, and a FastAPI
service with a browser frontend.

> **Screening aid only.** Predictions are model-based associations, not causal
> effects. They are not a substitute for professional judgment and should not be
> used for high-stakes decisions without human review.

## Project highlights

- **Data:** 395 UCI mathematics records, 33 raw columns, 30 modeling features
  (17 categorical, 13 numeric), target `G3`. Prior-period grades `G1` and `G2`
  are intentionally excluded.
- **Phase 4:** compares five regression candidates with 5-fold cross-validation
  and selects a tuned random forest.
- **Phase 5:** adds repeated/nested cross-validation, Optuna tuning, an RFECV
  diagnostic, SHAP explanation, partial dependence, subgroup checks, and
  conformal prediction intervals. The final model is a 300-tree random forest.
- **Phase 6:** serves the model through a validated FastAPI API and a responsive
  static frontend. The API returns a prediction, 80%/95% intervals, SHAP-based
  drivers, model metadata, and a disclaimer.
- **Tests:** 8 API/frontend tests cover health, metadata, valid and invalid
  predictions, determinism, and static assets.

## Quick start

These commands use Windows PowerShell. On macOS/Linux, activate the virtual
environment with `source .venv/bin/activate` and use `export` instead of
`$env:` for environment variables.

### 1. Create and activate an environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python` opens the Microsoft Store instead of running a Python
interpreter, use `py -3.12` or the full path to your Python installation for the
commands above.

The project was developed and verified with Python 3.12.10. Any Python 3.10+
environment should work, but the recorded results use the versions listed in
`requirements.txt` and the reports.

If PowerShell blocks the activation script, run this in the current session and
then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Start the API and frontend

From the repository root:

```powershell
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

Open:

- `http://127.0.0.1:8000/` for the predictor.
- `http://127.0.0.1:8000/docs` for FastAPI's interactive documentation.
- `http://127.0.0.1:8000/openapi.json` for the generated API schema.

The default server binds to localhost only. The frontend and API are served by
the same process, so no CORS configuration is needed for the default local
setup. For a separately hosted frontend, configure `CORS_ORIGINS`; see
`docs/api.md`.

You can also use the module entry point:

```powershell
python -m src.deploy_api
```

### 3. Run the tests

```powershell
python -m pytest -q
```

The default suite expects `8 passed`. A Starlette/httpx deprecation warning may
appear; it does not affect the test result.

### 4. Retrain or re-evaluate (optional)

```powershell
python -m src.train_models
python -m src.phase5
```

`src/train_models.py` rebuilds the phase 4 artifacts from `data/processed/`.
`src/phase5.py` rebuilds the phase 5 artifacts, including the final model and
metrics. Phase 5 reuses cached tuning/CV results when
`models/phase5/tuned_params.json` exists. Add `--retune` to discard that cache
and rerun Optuna/nested tuning:

```powershell
python -m src.phase5 --retune
```

Retraining overwrites model artifacts. Stop and restart the API after replacing
`models/phase5/final_model.joblib` or `models/phase5/phase5_metrics.json`, because
the API loads both at process start.

## What the project contains

| Phase | Goal | Main code | Main outputs |
|---|---|---|---|
| 2 | Prepare 30 features and the `G3` target | Processed datasets in `data/processed/` | `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` |
| 3 | Explore data quality and grade relationships | `notebooks/03-machine-learning.ipynb`, `reports/exploratoy-data-analaysis.md` | EDA notes and exploratory findings |
| 4 | Compare and tune regression models | `src/train_models.py`, `notebooks/03-machine-learning.ipynb` | `models/best_model.joblib`, comparison/metrics/importance/prediction CSVs |
| 5 | Evaluate, interpret, optimize, and calibrate the final model | `src/phase5.py`, `notebooks/04-phase5-evaluation-interpretation-optimization.ipynb` | `models/phase5/final_model.joblib`, metrics, SHAP/PDP/subgroup artifacts |
| 6 | Deploy the model behind an API and frontend | `src/deploy_api.py`, `web/` | Running service, `/api/*`, static UI, `reports/phase6-deployment-report.md` |

The phase 2 source code is not part of this repository snapshot; the processed
datasets are included. The current training scripts read those processed CSV
files directly.

## Repository layout

```text
.
├─ data/
│  ├─ raw/                 # original UCI files, including student-mat.csv
│  └─ processed/           # phase 2 modeling tables used by the code
├─ models/
│  ├─ best_model.joblib    # phase 4 fitted pipeline
│  ├─ metrics.json         # phase 4 metrics and feature importance summary
│  ├─ model_comparison.csv # phase 4 candidate comparison
│  ├─ feature_importance.csv
│  ├─ model_feature_importance.csv
│  ├─ test_predictions.csv
│  └─ phase5/              # final model, metrics, SHAP/PDP/subgroup/tuning artifacts
├─ notebooks/
│  ├─ 03-machine-learning.ipynb
│  └─ 04-phase5-evaluation-interpretation-optimization.ipynb
├─ reports/
│  ├─ exploratoy-data-analaysis.md
│  ├─ machine-learning-report.md
│  ├─ phase5-model-evaluation-report.md
│  └─ phase6-deployment-report.md
├─ src/
│  ├─ __init__.py
│  ├─ train_models.py      # phase 4 pipeline
│  ├─ phase5.py            # phase 5 pipeline
│  └─ deploy_api.py        # FastAPI app
├─ tests/
│  └─ test_api.py
├─ web/
│  ├─ index.html
│  ├─ styles.css
│  └─ app.js
├─ docs/
│  ├─ architecture.md
│  ├─ data-and-model.md
│  ├─ api.md
│  └─ development.md
├─ requirements.txt
└─ README.md
```

The notebooks are review/verification artifacts. `src/train_models.py` and
`src/phase5.py` are the single source of truth for the corresponding pipelines.

## Model snapshot

| Stage | Split | Selected model | Key result |
|---|---|---|---|
| Phase 4 | 316 train / 79 test, seed 42 | Random Forest, 500 trees, unlimited depth, `max_features=0.5`, `min_samples_leaf=2` | Test MAE 3.044, RMSE 3.794, R² 0.298 |
| Phase 5 | 316 development / 79 holdout, seed 2026 | Random Forest, 300 trees, depth 16, `min_samples_leaf=2`, `min_samples_split=10`, `max_features=1.0` | Holdout MAE 3.1460, RMSE 4.0213, R² 0.2476 |

The two stages use different splits and evaluation protocols, so their numbers
are not directly comparable. Phase 5 includes more robust selection evidence
(nested CV) and uncertainty calibration; its holdout was not used for tuning or
selection.

Phase 5 uncertainty intervals are constant-width conformal intervals centered on
the prediction:

- 80% interval: threshold `4.9133`; holdout coverage `79.75%`.
- 95% interval: threshold `8.3945`; holdout coverage `97.47%`.

Intervals can extend outside the 0-20 grade scale. The strongest SHAP signals
are `absences`, `failures`, `Medu`, `goout`, and `Mjob`; these are model-based
associations, not causal effects.

## API quick start

Health check:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/health
```

Model metadata:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/model | ConvertTo-Json -Depth 5
```

Predictions require all 30 fields. A complete request/response example is in
`docs/api.md`; the browser form is the easiest way to generate a valid payload.

## Frontend

The frontend is a static responsive app in `web/`:

- `index.html` - grouped form, result panel, model-information panel, and
  request/response debugger.
- `styles.css` - layout, cards, result scale, intervals, driver bars, responsive
  breakpoints, and dark-mode support.
- `app.js` - form collection, API calls, loading/error handling, result rendering,
  example/reset behavior, and model-info loading.

“Try example” fills a realistic student record and immediately predicts. “Reset”
clears the previous result. The model-information panel is loaded from
`/api/model`; the debugger shows the exact JSON request and response.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) - phases, data flow, components,
  training/evaluation design, API/frontend architecture, and deployment notes.
- [`docs/data-and-model.md`](docs/data-and-model.md) - dataset, feature dictionary,
  preprocessing, model comparisons, final metrics, SHAP/PDP/subgroup results,
  conformal intervals, limitations, and a model-card summary.
- [`docs/api.md`](docs/api.md) - endpoint reference, request/response schemas,
  validation behavior, SHAP/interval details, CORS, examples, and production
  checklist.
- [`docs/development.md`](docs/development.md) - setup, commands for each phase,
  notebooks, tests, artifacts, reproducibility, troubleshooting, and extension
  guidance.

## Testing and verification

The default test command is:

```powershell
python -m pytest -q
```

Coverage includes `/api/health`, `/api/model`, a valid prediction, repeated
deterministic predictions, invalid categories, missing fields, out-of-range
integers, and frontend/static asset serving.

Additional verification performed during development included live requests to
`http://127.0.0.1:8000`, checks of `/docs` and `/openapi.json`, and headless
browser checks in Microsoft Edge/Playwright. Playwright and the Edge binary were
local verification tooling and are not part of the default project test suite or
`requirements.txt`.

## Limitations and responsible use

- The dataset contains only 395 mathematics records from one subject/cohort.
  Metrics are volatile and should not be generalized automatically to other
  schools, subjects, or years.
- `G1` and `G2` are excluded. A model using prior grades would answer a different
  question and assumes those grades are available at prediction time.
- The data are observational. SHAP and partial dependence describe associations
  for the fitted model, not causal effects.
- Random-forest predictions shrink toward the mean and perform poorly at grade
  extremes. Several holdout errors involve actual grades of 0.
- Subgroup estimates are unstable; some groups have fewer than 30 students, and
  negative R² can result from one influential row. The subgroup results are
  screening flags, not fairness conclusions.
- Conformal intervals assume exchangeability between development residuals and
  incoming observations. Distribution shift or extreme outcomes can invalidate
  nominal coverage.
- The deployment is a demonstration: it has no authentication, authorization,
  HTTPS, rate limiting, audit logging, request-size limits, or production model
  registry. Add these before exposing it beyond a trusted network.
- The API computes SHAP on every prediction, which adds latency and CPU use.
  For high-throughput use, cache explanations, return predictions only, or move
  explanation generation to a separate service.

## Reproducibility

- Split seeds: phase 4 uses `42`; phase 5 uses `2026`.
- Model/CV random state: `42`.
- Final phase 5 model: Random Forest with 300 trees, `max_depth=16`,
  `min_samples_leaf=2`, `min_samples_split=10`, and `max_features=1.0`.
- Environment used: Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scikit-learn
  1.10.0, matplotlib 3.11.2, joblib 1.6.0, shap 0.54.1, optuna 5.1.0, FastAPI
  0.168.3, Uvicorn 0.58.0, pytest 9.2.0, and httpx 0.29.0.
- The full phase 5 pipeline is run with `python -m src.phase5`; `--retune` reruns
  the expensive tuning/nested-CV steps. The phase 5 notebook reloads and verifies
  the saved artifacts; the phase 4 notebook runs the training/comparison logic.

## Troubleshooting

- **API fails to start with a model/metrics error:** run
  `python -m src.phase5` so `models/phase5/final_model.joblib` and
  `models/phase5/phase5_metrics.json` exist, then restart the API.
- **`ModuleNotFoundError` for `src`:** run commands from the repository root.
- **Port already in use:** choose another port, for example `--port 8001`, and
  update the browser URL.
- **Frontend looks stale:** hard-refresh the browser; the API serves the current
  files from `web/`.
- **Prediction request returns 422:** check for missing fields, invalid category
  values, and numeric values outside the documented ranges. The response includes
  field-level details.
- **Intervals look very wide:** that is expected. The 95% interval is about 16.8
  grade points wide on average in the holdout evaluation.

## Data and attribution

The modeling data are the UCI Student Performance dataset, mathematics track
(`data/raw/student-mat.csv`). The repository also includes the Portuguese-track
file and related raw support files; the model uses the mathematics data only.
Processed phase 2 tables are in `data/processed/`. No license file is included in
the repository; check the dataset and code sources for the applicable terms
before redistribution.