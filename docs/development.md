# Development Guide

This guide covers setup, running each phase, notebooks, tests, artifacts,
reproducibility, troubleshooting, and extending the project. It assumes Windows
PowerShell, but the commands translate to other shells with small changes
(`python -m venv .venv`, `source .venv/bin/activate`, and `export` instead of
`$env:`).

## 1. Prerequisites

- Python 3.12.10 is the recorded development environment. Python 3.10+ should
  work, but use the versions in `requirements.txt` for reproducible results.
- pip.
- PowerShell for the examples below.
- Optional: Node.js is not required; the frontend is static.
- Optional: Microsoft Edge and Playwright for manual browser checks. These are
  not part of the default test suite or `requirements.txt`.

Verify Python:

```powershell
python --version
```

If `python` points to an unexpected interpreter, use the full path or activate
the correct virtual environment before running the project.

## 2. Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Check the environment:

```powershell
python -c "import sys, numpy, pandas, sklearn, fastapi, uvicorn, shap, optuna; print(sys.version); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('fastapi', fastapi.__version__); print('uvicorn', uvicorn.__version__); print('shap', shap.__version__); print('optuna', optuna.__version__)"
```

The recorded environment includes Python 3.12.10, numpy 2.5.5, pandas 3.1.2,
scikit-learn 1.10.0, matplotlib 3.11.2, joblib 1.6.0, shap 0.54.1, optuna 5.1.0,
FastAPI 0.168.3, Uvicorn 0.58.0, pytest 9.2.0, and httpx 0.29.0.

## 3. Project layout

```text
.
├─ data/
│  ├─ raw/                 # original UCI files, including student-mat.csv
│  └─ processed/           # phase 2 modeling tables used by the code
├─ models/
│  ├─ best_model.joblib
│  ├─ metrics.json
│  ├─ model_comparison.csv
│  ├─ feature_importance.csv
│  ├─ model_feature_importance.csv
│  ├─ test_predictions.csv
│  └─ phase5/
│     ├─ final_model.joblib
│     ├─ phase5_metrics.json
│     ├─ holdout_predictions.csv
│     ├─ shap_global.csv
│     ├─ shap_local.csv
│     ├─ pdp.png
│     ├─ shap_bar.png
│     ├─ shap_beeswarm.png
│     ├─ shap_local_waterfall.png
│     ├─ subgroup_metrics.csv
│     ├─ model_comparison_nested_cv.csv
│     ├─ model_comparison_repeated_cv.csv
│     ├─ final_model_selection.csv
│     ├─ feature_selection_summary.csv
│     ├─ feature_selection_repeated_cv.csv
│     ├─ tuned_params.json
│     ├─ nested_cv_*.csv
│     ├─ optuna_trials_*.csv
│     └─ ...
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
│  ├─ train_models.py
│  ├─ phase5.py
│  └─ deploy_api.py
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

`src/__init__.py` makes `src` importable as a package. Run commands from the
repository root so imports such as `from src.deploy_api import app` resolve.

## 4. Running phase 4

`src/train_models.py` reads `data/processed/X_train.csv`, `X_test.csv`,
`y_train.csv`, and `y_test.csv`, compares five candidates with 5-fold CV, tunes
the selected candidates, fits the best model, and writes phase 4 artifacts.

```powershell
python -m src.train_models
```

Outputs in `models/`:

- `best_model.joblib` - fitted preprocessing + estimator pipeline.
- `metrics.json` - selected metrics, baseline comparison, and importance summary.
- `model_comparison.csv` - candidate metrics.
- `feature_importance.csv` - permutation importance for original features.
- `model_feature_importance.csv` - native importance for expanded features.
- `test_predictions.csv` - test actuals, predictions, residuals, and errors.

The run prints the comparison table, best model/parameters, test metrics, and the
artifact directory. It overwrites the phase 4 artifacts. The phase 4 selected
model is a 500-tree random forest with unlimited depth, `max_features=0.5`, and
`min_samples_leaf=2`.

## 5. Running phase 5

`src/phase5.py` loads the full processed data, creates a 316/79 development/
holdout split with seed 2026, runs repeated CV, nested CV, Optuna tuning, RFECV,
final selection, holdout evaluation, conformal calibration, SHAP/PDP analysis,
subgroups, and writes the final model/metrics.

```powershell
python -m src.phase5
```

Caching behavior:

- If `models/phase5/tuned_params.json` exists and you do not pass `--retune`, the
  script reuses cached Optuna/Ridge parameters and cached repeated/nested CV
  CSVs.
- It still runs the RFECV diagnostic, final selection, holdout evaluation,
  conformal calibration, interpretation, subgroups, and artifact writes.
- `--retune` discards the tuning cache and reruns Optuna/nested tuning. This is
  the slow path.

```powershell
python -m src.phase5 --retune
```

Outputs in `models/phase5/` include:

- `final_model.joblib` - final fitted pipeline.
- `phase5_metrics.json` - protocol, tuning, CV tables, selection, holdout
  metrics, conformal results, and SHAP summary.
- `holdout_predictions.csv` - holdout actuals, predictions, residuals, intervals.
- `shap_global.csv`, `shap_local.csv`, and PNG plots.
- `pdp.png`.
- `subgroup_metrics.csv`.
- `model_comparison_nested_cv.csv`, `model_comparison_repeated_cv.csv`,
  `final_model_selection.csv`, `feature_selection_summary.csv`,
  `feature_selection_repeated_cv.csv`, `tuned_params.json`, nested-CV fold CSVs,
  and Optuna trial CSVs.

The full pipeline can take a while, especially with `--retune`, because it fits
many models and computes SHAP/PDP. It may write tuning/CV CSVs during the run
and the final model/metrics after completion; stopping early can leave partial
artifacts.

## 6. Notebooks

### Phase 4 notebook

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/03-machine-learning.ipynb
```

The notebook loads the processed data, runs the training/comparison logic, and
displays results and artifacts. `src/train_models.py` is the source of truth; the
notebook is a review/verification artifact.

### Phase 5 notebook

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/04-phase5-evaluation-interpretation-optimization.ipynb
```

The notebook reloads the final model, reconstructs the 316/79 split with seed
2026, and verifies that predictions and recomputed metrics match the saved
artifacts. It is a review/verification artifact; `src/phase5.py` remains the
source of truth for the full pipeline.

Executing notebooks can be slow and may require the `student-ml` kernel or the
default Python kernel. If kernel selection is needed, choose the environment
that has the project dependencies installed.

## 7. API and frontend

Start the API and static frontend:

```powershell
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

Or:

```powershell
python -m src.deploy_api
```

Open `http://127.0.0.1:8000/` and `http://127.0.0.1:8000/docs`.

The frontend is served by the same FastAPI process. It calls `/api/predict` and
`/api/model` relative to its origin, so the default local setup needs no CORS
configuration. For a separately hosted frontend, set `CORS_ORIGINS` and proxy or
allow the frontend origin; see `docs/api.md`.

The API loads the model and metrics at import time. After replacing the model or
metrics, restart the API. For a single-process deployment, one worker is
sufficient; multiple workers each load the model and perform per-request SHAP.

## 8. Tests

```powershell
python -m pytest -q
```

Expected result: `8 passed`.

Coverage includes health, model metadata, valid/deterministic predictions,
invalid category/missing field/out-of-range requests (422), and frontend/static
asset serving. The tests import `src.deploy_api`, so the phase 5 model and metrics
artifacts must exist.

A Starlette/httpx deprecation warning may appear. It is not a test failure.

Optional manual browser checks were performed with Microsoft Edge and Playwright:
load the frontend, wait for model metadata, click “Try example”, verify the
prediction/intervals/drivers/model info, check for page/console errors, and test
reset, mobile width, and dark mode. Playwright and the Edge binary were local
verification tooling, not default project dependencies or `requirements.txt`
entries.

## 9. Artifacts and reports

Key reports:

- `reports/exploratoy-data-analaysis.md` - exploratory notes; some sections are
  placeholders.
- `reports/machine-learning-report.md` - phase 4 methodology, results, importance,
  error analysis, limitations, and reproducibility.
- `reports/phase5-model-evaluation-report.md` - phase 5 protocol, tuning, nested
  CV, final holdout, conformal intervals, SHAP/PDP/subgroups, limitations, and
  reproducibility.
- `reports/phase6-deployment-report.md` - phase 6 architecture, API contract,
  frontend, run instructions, verification, limitations, and files.

Key artifact groups:

- Phase 4: `models/best_model.joblib`, `metrics.json`, `model_comparison.csv`,
  `feature_importance.csv`, `model_feature_importance.csv`,
  `test_predictions.csv`.
- Phase 5: `models/phase5/final_model.joblib`, `phase5_metrics.json`,
  `holdout_predictions.csv`, SHAP/PDP/subgroup/tuning/selection files.
- API/frontend: `src/deploy_api.py`, `web/index.html`, `web/styles.css`,
  `web/app.js`, `tests/test_api.py`.

Do not edit serialized artifacts by hand. Regenerate them with the appropriate
script so the model, metrics, predictions, and interpretation stay consistent.

## 10. Reproducibility

- Phase 4 split: 80/20 random, `random_state=42`; 316 train / 79 test.
- Phase 5 split: 316 development / 79 holdout, `random_state=2026`, from the
  full 395 rows.
- Model/CV random state: `42`.
- Phase 5 tuning: 40 Optuna TPE trials per tree model; 20 candidates for Ridge;
  nested CV uses a 20-candidate inner random search.
- Final model: Random Forest, 300 trees, `max_depth=16`,
  `min_samples_leaf=2`, `min_samples_split=10`, `max_features=1.0`.
- Environment: Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0,
  matplotlib 3.11.2, joblib 1.6.0, shap 0.54.1, optuna 5.1.0, FastAPI 0.168.3,
  Uvicorn 0.58.0, pytest 9.2.0, httpx 0.29.0.
- Version the model artifact and `phase5_metrics.json` together. The API reads
  both at startup.

The notebooks and scripts use fixed seeds where applicable. External package
updates can still change exact metrics; the recorded results use the environment
above.

## 11. Troubleshooting

- **API fails to start with a model/metrics error:** run `python -m src.phase5`
  to generate `models/phase5/final_model.joblib` and
  `models/phase5/phase5_metrics.json`, then restart the API.
- **`ModuleNotFoundError` for `src`:** run from the repository root. Ensure
  `src/__init__.py` exists and the virtual environment is activated.
- **Port already in use:** stop the old process or choose another port, for
  example `--port 8001`, and update the browser URL.
- **`python` opens the Microsoft Store:** use `py -3.12` or the full path to your
  Python installation for the setup and test commands.
- **Venv activation is blocked:** run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current
  session, then activate again.
- **Frontend looks stale:** hard-refresh the browser. The API serves the current
  files from `web/`; if you changed `web/`, confirm the server is running from
  the repository root.
- **422 validation error:** check for missing fields, invalid category values,
  and numeric values outside the documented ranges. The response includes
  field-level details.
- **Prediction intervals are very wide:** expected. The 95% interval is about
  16.8 grade points wide on average in the holdout evaluation.
- **Phase 5 seems slow:** it is doing repeated/nested CV, tuning, and SHAP/PDP.
  Use the cached path (without `--retune`) when the tuning artifacts are current.
- **Git warns about LF/CRLF:** this is a line-ending normalization warning and
  is usually cosmetic. Ensure the files are edited consistently and do not
  accidentally strip important line endings.

## 12. Extending the project

- **New features:** update the phase 2 processed tables, the API
  `StudentFeatures` schema, the frontend form, tests, and all documentation.
  Keep the feature order consistent with the saved pipeline. If the model is
  retrained, regenerate `phase5_metrics.json` and restart the API.
- **New model:** add a candidate to `src/train_models.py` or `src/phase5.py`,
  tune/select under the existing protocol, update the reports/metrics, and
  verify the API metadata. The API currently displays the phase 5 Random Forest;
  a different final model would require updating `MODEL_DISPLAY_NAME` and any
  model-specific assumptions.
- **New endpoint:** add a Pydantic model and route in `src/deploy_api.py`, then
  add `TestClient` tests for success and validation failures. Update
  `/docs` expectations and `docs/api.md`.
- **Frontend changes:** edit `web/`, restart or refresh the static server, and
  re-run the API/static tests. No build step is required.
- **Deployment hardening:** add authentication, TLS, rate limiting, logging,
  monitoring, request-size limits, and a model registry before public exposure.
- **Data updates:** replace the processed tables, rerun phase 4/5 as appropriate,
  update reports/metrics, and verify that the API schema still matches the new
  feature set. Document any change in prediction-time availability, especially
  for `G1`/`G2`.

## 13. Suggested change checklist

1. Run `python -m pytest -q`; expect `8 passed`.
2. If model/metrics changed, restart the API and re-run a live `/api/predict`.
3. If data/features changed, update phase 2 outputs, API schema, frontend, tests,
   and docs together.
4. If a model/protocol changed, regenerate artifacts and update the relevant
   report and `docs/data-and-model.md`.
5. Check that model artifact and metrics versions match and that the frontend
   model-information panel loads.
6. Commit only intended files; keep serialized artifacts and code changes
   consistent.