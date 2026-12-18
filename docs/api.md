# API Reference

The FastAPI service exposes the phase 5 Random Forest model through JSON
endpoints and serves the browser frontend. The default local URL is
`http://127.0.0.1:8000`.

## 1. Running the API

From the repository root:

```powershell
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

Or use the module entry point:

```powershell
python -m src.deploy_api
```

Open:

- `http://127.0.0.1:8000/` - frontend.
- `http://127.0.0.1:8000/docs` - interactive Swagger UI.
- `http://127.0.0.1:8000/openapi.json` - generated OpenAPI schema.

The default server binds to localhost only. To expose it on a local network,
bind to `0.0.0.0` only behind an appropriate firewall and reverse proxy. For a
separately hosted frontend, set `CORS_ORIGINS` to a comma-separated list of
allowed origins.

The API loads `models/phase5/final_model.joblib` and
`models/phase5/phase5_metrics.json` at process start. If either file is missing
or invalid, the app will fail to import/start. Run `python -m src.phase5` to
regenerate the artifacts, then restart the API.

## 2. Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Service and model-load status |
| `/api/model` | GET | Model metadata, hyperparameters, feature lists, holdout metrics, conformal thresholds, disclaimer |
| `/api/predict` | POST | Validate one student record, predict `G3`, compute intervals, and return top SHAP drivers |
| `/docs` | GET | FastAPI interactive documentation |
| `/openapi.json` | GET | Generated OpenAPI schema |
| `/` | GET | Frontend application |
| `/static/*` | GET | Frontend CSS and JavaScript |

### `GET /api/health`

Returns service status, whether the model is loaded, the model display name, and
the relative model artifact path.

Example:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model": "Random Forest",
  "model_path": "models/phase5/final_model.joblib"
}
```

### `GET /api/model`

Returns model metadata. Representative fields:

- `model`: `"Random Forest"`.
- `params`: the random-forest hyperparameters `n_estimators`, `max_depth`,
  `min_samples_leaf`, `min_samples_split`, and `max_features`.
- `feature_count`: `30`.
- `numeric_features` / `categorical_features`: the 13/17 feature lists.
- `training_rows`: `316`.
- `holdout_rows`: `79`.
- `holdout_metrics`: MAE, RMSE, R², mean error, within-5 percentage, and
  within-10 percentage from `models/phase5/phase5_metrics.json`.
- `conformal_intervals`: the 0.8 and 0.95 threshold, coverage, and average width
  values.
- `disclaimer`: the screening-aid text.

Example (values rounded for readability):

```json
{
  "model": "Random Forest",
  "params": {
    "n_estimators": 300,
    "max_depth": 16,
    "min_samples_leaf": 2,
    "min_samples_split": 10,
    "max_features": 1.0
  },
  "feature_count": 30,
  "numeric_features": ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"],
  "categorical_features": ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"],
  "training_rows": 316,
  "holdout_rows": 79,
  "holdout_metrics": {
    "mae": 3.1459636239,
    "rmse": 4.021295993226277,
    "r2": 0.2476248583,
    "mean_error": -0.0230039578,
    "within_5_pct": 81.012658,
    "within_10_pct": 97.468354
  },
  "conformal_intervals": {
    "0.8": {"coverage": 0.7974683544, "average_width": 9.8265057636, "threshold": 4.913252881807454},
    "0.95": {"coverage": 0.9746835443, "average_width": 16.7889274542, "threshold": 8.394463727105991}
  },
  "disclaimer": "Screening aid only. Predictions are model-based associations, not causal effects, and are not a substitute for professional judgment."
}
```

The exact JSON uses the values stored in `phase5_metrics.json`; the numbers above
are rounded for readability.

### `POST /api/predict`

Accepts one student record as a JSON object with all 30 fields. It returns a
predicted `G3` score, constant-width 80%/95% conformal intervals, the SHAP base
value, the top five feature contributions, model name, conformal thresholds, and
the disclaimer.

#### Request schema

All fields are required. Numeric fields must be integers within the documented
ranges; categorical fields must be one of the allowed strings. Missing fields,
invalid categories, and out-of-range integers return HTTP 422 with a field-level
`detail` array.

| Field | Type | Required | Allowed values / range |
|---|---|---:|---|
| `school` | string | yes | `GP`, `MS` |
| `sex` | string | yes | `F`, `M` |
| `age` | integer | yes | 15-22 |
| `address` | string | yes | `R`, `U` |
| `famsize` | string | yes | `GT3`, `LE3` |
| `Pstatus` | string | yes | `A`, `T` |
| `Medu` | integer | yes | 0-4 |
| `Fedu` | integer | yes | 0-4 |
| `Mjob` | string | yes | `at_home`, `health`, `other`, `services`, `teacher` |
| `Fjob` | string | yes | `at_home`, `health`, `other`, `services`, `teacher` |
| `reason` | string | yes | `course`, `home`, `other`, `reputation` |
| `guardian` | string | yes | `father`, `mother`, `other` |
| `traveltime` | integer | yes | 1-4 |
| `studytime` | integer | yes | 1-4 |
| `failures` | integer | yes | 0-3 |
| `schoolsup` | string | yes | `no`, `yes` |
| `famsup` | string | yes | `no`, `yes` |
| `paid` | string | yes | `no`, `yes` |
| `activities` | string | yes | `no`, `yes` |
| `nursery` | string | yes | `no`, `yes` |
| `higher` | string | yes | `no`, `yes` |
| `internet` | string | yes | `no`, `yes` |
| `romantic` | string | yes | `no`, `yes` |
| `famrel` | integer | yes | 1-5 |
| `freetime` | integer | yes | 1-5 |
| `goout` | integer | yes | 1-5 |
| `Dalc` | integer | yes | 1-5 |
| `Walc` | integer | yes | 1-5 |
| `health` | integer | yes | 1-5 |
| `absences` | integer | yes | 0-75 |

#### Example request

```json
{
  "school": "GP",
  "sex": "M",
  "age": 16,
  "address": "U",
  "famsize": "GT3",
  "Pstatus": "T",
  "Medu": 3,
  "Fedu": 3,
  "Mjob": "services",
  "Fjob": "other",
  "reason": "home",
  "guardian": "mother",
  "traveltime": 1,
  "studytime": 2,
  "failures": 0,
  "schoolsup": "no",
  "famsup": "no",
  "paid": "yes",
  "activities": "yes",
  "nursery": "yes",
  "higher": "yes",
  "internet": "yes",
  "romantic": "yes",
  "famrel": 4,
  "freetime": 2,
  "goout": 3,
  "Dalc": 1,
  "Walc": 2,
  "health": 3,
  "absences": 2
}
```

PowerShell example:

```powershell
$body = @'
{
  "school": "GP",
  "sex": "M",
  "age": 16,
  "address": "U",
  "famsize": "GT3",
  "Pstatus": "T",
  "Medu": 3,
  "Fedu": 3,
  "Mjob": "services",
  "Fjob": "other",
  "reason": "home",
  "guardian": "mother",
  "traveltime": 1,
  "studytime": 2,
  "failures": 0,
  "schoolsup": "no",
  "famsup": "no",
  "paid": "yes",
  "activities": "yes",
  "nursery": "yes",
  "higher": "yes",
  "internet": "yes",
  "romantic": "yes",
  "famrel": 4,
  "freetime": 2,
  "goout": 3,
  "Dalc": 1,
  "Walc": 2,
  "health": 3,
  "absences": 2
}
'@

Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType "application/json" -Body $body
```

#### Response schema

| Field | Type | Meaning |
|---|---|---|
| `prediction` | float | Predicted `G3` score |
| `interval_80` | `[float, float]` | 80% constant-width conformal interval |
| `interval_95` | `[float, float]` | 95% constant-width conformal interval |
| `base_value` | float | SHAP base value for the explanation |
| `top_features` | array of `{feature, contribution}` | Top five drivers by absolute contribution |
| `model` | string | Model display name, `"Random Forest"` |
| `conformal_threshold_80` | float | 80% residual threshold |
| `conformal_threshold_95` | float | 95% residual threshold |
| `disclaimer` | string | Screening-aid / non-causal disclaimer |

Example response (values rounded for readability; the API returns full precision):

```json
{
  "prediction": 12.6066,
  "interval_80": [7.6933, 17.5199],
  "interval_95": [4.2121, 21.0011],
  "base_value": 10.5248,
  "top_features": [
    {"feature": "absences", "contribution": 0.8086},
    {"feature": "failures", "contribution": 0.5233},
    {"feature": "Mjob", "contribution": 0.4929},
    {"feature": "sex", "contribution": 0.2412},
    {"feature": "age", "contribution": 0.1648}
  ],
  "model": "Random Forest",
  "conformal_threshold_80": 4.9133,
  "conformal_threshold_95": 8.3945,
  "disclaimer": "Screening aid only. Predictions are model-based associations, not causal effects, and are not a substitute for professional judgment."
}
```

The API does not clip predictions or intervals to the 0-20 grade scale. Intervals
can therefore include values outside that range.

### Prediction behavior

1. Pydantic validates the JSON payload and field ranges.
2. The validated values are converted to a one-row DataFrame in the exact 30-column
   order expected by the pipeline.
3. The fitted preprocessing pipeline transforms the raw values (median/most-frequent
   imputation, standardization for numeric features, one-hot encoding for
   categorical features).
4. The random forest predicts `G3`.
5. `shap.TreeExplainer` explains the transformed input. `aggregate_shap` maps
   one-hot expanded columns back to the 30 original features and returns the base
   value plus contributions.
6. The top five contributions are selected by absolute magnitude.
7. The 80% and 95% intervals are centered on the prediction using the phase 5
   conformal thresholds.

The full set of SHAP contributions sums with the base value to the model
prediction. The API returns only the top five, so those five values alone will
not sum to the prediction. SHAP values describe the fitted model's behavior, not
causal effects.

## 3. Validation and errors

- Missing fields: HTTP 422; the response identifies the missing field.
- Invalid category: HTTP 422; the response identifies the invalid field.
- Out-of-range integer: HTTP 422; the response identifies the invalid field.
- Malformed JSON: FastAPI/Pydantic returns an HTTP 422 error.
- Non-integer numeric values where an integer is required: HTTP 422.
- The API intentionally rejects values outside the training ranges instead of
  silently extrapolating.

Example validation failure shape (abridged):

```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": ["body", "school"],
      "msg": "Input should be 'GP' or 'MS'",
      "input": "INVALID"
    }
  ]
}
```

Exact error messages depend on the Pydantic/FastAPI version. The frontend
formats array details as `path: message` lines and displays them in the error
card.

## 4. CORS and clients

The default CORS allowlist is:

```text
http://localhost:5173
http://127.0.0.1:5173
http://localhost:8000
http://127.0.0.1:8000
```

Set `CORS_ORIGINS` to a comma-separated list to override it:

```powershell
$env:CORS_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

The default local deployment serves the frontend and API from the same origin, so
CORS is not required. If the frontend is hosted on another origin, either add it
to `CORS_ORIGINS` or proxy `/api` through the frontend server.

CORS is browser access control, not authentication. Direct API clients can call
the endpoints without a browser origin, and there is currently no
authentication/authorization. Do not expose the service publicly without adding
those controls.

## 5. Static and documentation routes

- `/` returns `web/index.html`.
- `/static/styles.css` and `/static/app.js` are served from the `web` directory.
- `/docs` serves FastAPI's Swagger UI.
- `/openapi.json` serves the generated schema.

The frontend calls `/api/predict` and `/api/model` relative to its origin. The
request/response debugger in the UI shows the exact JSON sent and received.

## 6. Tests

`tests/test_api.py` covers:

- `/api/health` status, model-loaded flag, and model name.
- `/api/model` metadata, 30 features, 316/79 row counts, holdout RMSE, and
  conformal thresholds.
- Valid prediction: HTTP 200, prediction within 0-20, interval containment, five
  top features, model name, and disclaimer.
- Deterministic repeated predictions.
- Invalid category, missing field, and out-of-range integer requests: HTTP 422.
- Frontend and static assets: `/`, all 30 field names, `/static/styles.css`, and
  `/static/app.js`.

Run:

```powershell
python -m pytest -q
```

The expected result is `8 passed`. A Starlette/httpx deprecation warning may
appear; it does not affect the result.

## 7. Production and operational notes

This is a demonstration deployment. Before exposing it beyond a trusted network,
add:

- Authentication and authorization.
- TLS/HTTPS and a reverse proxy.
- Rate limiting, request-size limits, and timeouts.
- Structured logging, audit trails, health checks, and monitoring.
- A model registry and versioning for the model artifact and metrics together.
- Multiple workers or a horizontally scaled service if throughput requires it;
  each worker loads its own model and performs SHAP per request.
- Drift/calibration monitoring and a retraining/retirement process.

Operational notes:

- The API performs SHAP computation on every prediction. This adds latency and
  CPU use. For high-throughput use, cache explanations, return predictions only,
  or move explanation generation to a separate service.
- The model and metrics are loaded at process start. Replace
  `final_model.joblib` and `phase5_metrics.json` together, then restart the
  service.
- The input domain is limited to the phase 2 training ranges. Out-of-range
  values are rejected rather than extrapolated.
- Conformal intervals assume exchangeability between development residuals and
  the incoming population. Distribution shift or extreme outcomes can invalidate
  nominal coverage.
- The model is a screening aid, not a high-stakes decision-maker. Use human
  review and professional judgment.
- No license, authentication, or production deployment configuration is
  included in this repository.