import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.deploy_api import app

ROOT = Path(__file__).resolve().parents[1]
FEATURE_NAMES = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]


def sample_payload() -> dict:
    X = pd.read_csv(ROOT / "data" / "processed" / "X_train.csv")
    return json.loads(X.head(1).to_json(orient="records"))[0]


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model"] == "Random Forest"


def test_model_info() -> None:
    with TestClient(app) as client:
        response = client.get("/api/model")
        assert response.status_code == 200
        body = response.json()
        assert body["model"] == "Random Forest"
        assert body["feature_count"] == 30
        assert body["training_rows"] == 316
        assert body["holdout_rows"] == 79
        assert body["holdout_metrics"]["rmse"] == pytest.approx(4.021295993226277)
        assert body["conformal_intervals"]["0.8"]["threshold"] == pytest.approx(
            4.913252881807454
        )
        assert body["conformal_intervals"]["0.95"]["threshold"] == pytest.approx(
            8.394463727105991
        )


def test_predict_valid_payload() -> None:
    payload = sample_payload()
    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["prediction"] <= 20
        assert body["interval_80"][0] <= body["prediction"] <= body["interval_80"][1]
        assert body["interval_95"][0] <= body["prediction"] <= body["interval_95"][1]
        assert len(body["top_features"]) == 5
        assert all(set(feature) == {"feature", "contribution"} for feature in body["top_features"])
        assert body["model"] == "Random Forest"
        assert body["disclaimer"]


def test_predict_deterministic() -> None:
    payload = sample_payload()
    with TestClient(app) as client:
        first = client.post("/api/predict", json=payload).json()
        second = client.post("/api/predict", json=payload).json()
        assert first["prediction"] == pytest.approx(second["prediction"])
        assert first["top_features"] == second["top_features"]


def test_predict_invalid_category() -> None:
    payload = sample_payload()
    payload["school"] = "INVALID"
    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422
        assert "school" in str(response.json())


def test_predict_missing_field() -> None:
    payload = sample_payload()
    payload.pop("absences")
    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422
        assert "absences" in str(response.json())


def test_predict_out_of_range() -> None:
    payload = sample_payload()
    payload["absences"] = 76
    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422
        assert "absences" in str(response.json())


def test_frontend_and_static_assets() -> None:
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Student Performance Predictor" in response.text
        for name in FEATURE_NAMES:
            assert f'name="{name}"' in response.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200