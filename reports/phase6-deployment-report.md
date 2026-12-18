# Student Performance Analytics

## Phase 6 Model Deployment Report

Phase 6 | December 18, 2026

### 1. Objective

Deploy the phase 5 Random Forest model behind a FastAPI service and expose predictions through a browser frontend. The deployment must accept the 30 phase 2 features, validate them, return a grade prediction with uncertainty intervals and model drivers, and provide a usable interface for screening and demonstration.

The API serves the frontend at `/` and JSON endpoints under `/api`. FastAPI's interactive API docs are available at `/docs`.

### 2. Architecture

```text
Browser frontend (web/index.html + styles.css + app.js)
        |
        | POST /api/predict (JSON)
        v
FastAPI service (src/deploy_api.py)
        |
        | loads once at startup
        v
models/phase5/final_model.joblib
  preprocessing pipeline + Random Forest
        |
        | optional TreeExplainer for per-request SHAP drivers
        v
JSON response: prediction, 80%/95% intervals, base value, top 5 drivers
```

The frontend is served by the same FastAPI process, so no CORS setup is required for the default local deployment. CORS is still configured for a separately hosted frontend.

### 3. Model and Input Contract

The deployed artifact is `models/phase5/final_model.joblib`, a scikit-learn pipeline containing:

- numeric median imputation and standardization for 13 numeric features;
- most-frequent imputation and one-hot encoding for 17 categorical features;
- a Random Forest with 300 trees, `max_depth=16`, `min_samples_leaf=2`, `min_samples_split=10`, and `max_features=1.0`.

The model was trained on the 316 development rows from the phase 5 split. The 79-row holdout was not used for fitting. Preprocessing is fitted inside the pipeline, so the API receives raw feature values and does not perform manual scaling or encoding.

The 30-feature schema is:

| Type | Features and allowed values/ranges |
|---|---|
| Numeric (13) | `age` 15–22; `Medu`, `Fedu` 0–4; `traveltime`, `studytime` 1–4; `failures` 0–3; `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` 1–5; `absences` 0–75 |
| Categorical (17) | `school` GP/MS; `sex` F/M; `address` R/U; `famsize` GT3/LE3; `Pstatus` A/T; `Mjob`, `Fjob` at_home/health/other/services/teacher; `reason` course/home/other/reputation; `guardian` father/mother/other; `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` no/yes |

Pydantic enforces the schema and ranges. Missing fields, invalid categories, and out-of-range integers return HTTP 422 with a field-level error. The input domain is intentionally limited to the phase 2 training ranges; values outside those ranges are rejected rather than silently extrapolated.

### 4. API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Service and model-load status |
| `/api/model` | GET | Model metadata, hyperparameters, feature lists, holdout metrics, and conformal thresholds |
| `/api/predict` | POST | Validate one student record, predict G3, compute intervals, and return top SHAP drivers |
| `/docs` | GET | FastAPI interactive documentation |
| `/openapi.json` | GET | Generated OpenAPI schema |
| `/` | GET | Frontend application |
| `/static/*` | GET | Frontend CSS and JavaScript |

Prediction request example (all 30 fields are required):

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

Response example (values rounded for readability; the API returns full precision):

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

The 80% and 95% intervals are constant-width conformal intervals derived from phase 5 development out-of-fold residuals: thresholds 4.9133 and 8.3945. They are centered on the point prediction, can extend outside the 0–20 grade scale, and are not probability statements about an individual student. The phase 5 holdout observed 79.7% coverage for the nominal 80% interval and 97.5% for the nominal 95% interval.

The top drivers are computed with `shap.TreeExplainer` on the transformed input and aggregated from one-hot expanded columns back to the 30 original features. They sum with the base value to the model prediction. They describe this fitted model's behavior, not causal effects.

### 5. Frontend

The frontend is a responsive static application in `web/`:

- `index.html` — the form, result panel, model-information panel, and request/response debugger.
- `styles.css` — layout, cards, form grid, result scale, interval and driver visuals, error state, responsive breakpoints, and dark-mode support.
- `app.js` — form collection, API call, loading/error handling, result rendering, interval bar, top-driver bars, model-info rendering, and reset behavior.

The form groups all 30 fields into school/demographics, parents/reason, study/attendance, support/resources, and relationships/daily life. It includes numeric constraints, select options matching the API schema, a neutral default state, a “Try example” action that fills a realistic record and immediately predicts, and a reset action that clears the previous result.

After a prediction, the result panel shows:

- the estimated G3 on a 0–20 scale;
- the exact 80% and 95% interval bounds;
- a 95% interval bar clipped to the visible grade scale;
- the top five SHAP drivers with positive/negative colors and relative bar widths;
- a reminder that contributions are associations, not causal effects.

The “Model information and limitations” panel is populated from `/api/model` and includes hyperparameters, training/holdout row counts, holdout MAE/RMSE/R²/mean error/within-5-and-10 rates, conformal coverage and widths, and the disclaimer. The “Request and response” panel shows the JSON payload and response for transparency. The interface uses labels, fieldsets/legends, `aria-live` regions, focus states, and responsive layouts down to mobile widths.

### 6. Run Instructions

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

Or use the module entry point:

```powershell
python -m src.deploy_api
```

Open `http://127.0.0.1:8000/` for the frontend and `http://127.0.0.1:8000/docs` for the API docs. The default server binds to localhost only. To expose it on a local network, bind to `0.0.0.0` only behind an appropriate firewall and reverse proxy.

For a separately hosted frontend, set `CORS_ORIGINS` to a comma-separated list of allowed origins, for example:

```powershell
$env:CORS_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
python -m uvicorn src.deploy_api:app --host 127.0.0.1 --port 8000
```

The frontend calls `/api/predict` relative to its origin. If the frontend is served from another origin, either use the configured CORS allowlist or proxy `/api` through the frontend's server.

The model artifact and `phase5_metrics.json` must be present at the paths used by `src/deploy_api.py`. The service reads them at import time. Multiple worker processes each load the model; for a single-process deployment, one worker is sufficient. For production, use an ASGI server/process manager, HTTPS, authentication, rate limiting, request size limits, health checks, and monitoring.

### 7. Verification

The default test suite passes:

```text
8 passed
```

Coverage includes health, model metadata, a valid prediction, deterministic repeated predictions, invalid categories, missing fields, out-of-range integers, and frontend/static asset serving.

Additional live checks against `http://127.0.0.1:8000` returned:

- `/api/health` 200 with model loaded and a relative artifact path;
- `/api/model` 200 with Random Forest, 30 features, 316 training rows, and 79 holdout rows;
- `/` 200 with the form and all 30 field names;
- `/api/predict` 200 with prediction 12.6066 for the checked input and five SHAP drivers;
- invalid category POST 422 with a field-level error.

A headless Microsoft Edge/Playwright check loaded the frontend, waited for model metadata, clicked “Try example”, and confirmed:

- predicted grade 10.9;
- 80% interval 6.0–15.8 and 95% interval 2.5–19.3;
- five driver rows;
- model information including holdout MAE;
- no page errors or console errors;
- reset clears the result panel.

A second headless check at 390×844 with dark color scheme also predicted 10.9 with five drivers and no page or console errors. `/docs` returned 200 with the Swagger UI, and `/openapi.json` returned 200 with `/api/predict` in the paths.

Playwright and the Edge binary were local verification tooling; they are not part of the default project test suite or `requirements.txt`.

### 8. Limitations and Operational Notes

- The model is the phase 5 Random Forest trained on 316 development rows. Its holdout performance is MAE 3.1460, RMSE 4.0213, R² 0.2476, with 81.0% of predictions within 5 grade points and 97.5% within 10.
- The input domain is limited to the training ranges. The API intentionally rejects out-of-range values rather than extrapolating.
- Conformal intervals assume exchangeability between development residuals and the incoming population. They can be miscalibrated under distribution shift or extreme outcomes; the phase 5 holdout had two 95% misses, both actual-0 cases.
- SHAP drivers are model-based associations for the fitted Random Forest. They are not causal effects and should not be used to justify individual decisions.
- The API performs SHAP computation on every prediction. This adds latency and CPU use; for high-throughput use, cache explanations, return predictions only, or move explanation generation to a separate service.
- This is a demonstration deployment. It does not include authentication, authorization, rate limiting, HTTPS, audit logging, request-size limits, or a production model registry. Add these before exposing the service beyond a trusted network.
- The model artifact and metrics are loaded at process start. Redeploy or restart after replacing the artifact; version the artifact and metrics together.
- Monitor input distributions, prediction drift, interval coverage, and error rates. Retrain or retire the model when the cohort, features, or deployment population changes.
- The model is a screening aid, not a high-stakes decision-maker. Use human review and professional judgment.

### 9. Files

- `src/deploy_api.py` — FastAPI app, Pydantic schema, model/metadata loading, prediction, intervals, and SHAP explanations.
- `web/index.html` — frontend structure and all 30 form fields.
- `web/styles.css` — responsive visual design, dark mode, result/interval/driver styling.
- `web/app.js` — frontend API calls, rendering, validation-adjacent error handling, example/reset behavior.
- `tests/test_api.py` — API, schema-validation, metadata, and static-asset tests.
- `requirements.txt` — adds FastAPI, Uvicorn, Pydantic, pytest, and httpx.
- `reports/phase6-deployment-report.md` — this report.

The phase 5 artifacts remain the model and evaluation source of truth: `models/phase5/final_model.joblib`, `models/phase5/phase5_metrics.json`, and the associated metrics/plots.

### 10. Conclusion

The phase 5 model is now exposed through a validated FastAPI service and a responsive frontend. The API returns a grade prediction, constant-width 80%/95% conformal intervals, per-request SHAP drivers, model metadata, and health information; the frontend presents the results in a clear screening-aid interface. The implementation is covered by 8 passing API/frontend tests and additional live and headless-browser checks. Before operational use, add production security, monitoring, drift detection, and a clear human-review workflow.