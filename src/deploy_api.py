import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .phase5 import aggregate_shap

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "phase5" / "final_model.joblib"
METRICS_PATH = ROOT / "models" / "phase5" / "phase5_metrics.json"
WEB_DIR = ROOT / "web"

MODEL = joblib.load(MODEL_PATH)
PREPROCESSOR = MODEL.named_steps["preprocessor"]
MODEL_ESTIMATOR = MODEL.named_steps["model"]
EXPLAINER = shap.TreeExplainer(MODEL_ESTIMATOR)
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

MODEL_DISPLAY_NAME = "Random Forest"
MODEL_CLASS = type(MODEL_ESTIMATOR).__name__
DISCLAIMER = (
    "Screening aid only. Predictions are model-based associations, not causal "
    "effects, and are not a substitute for professional judgment."
)

NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

FEATURE_COLUMNS = [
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

CONFORMAL_80 = float(METRICS["conformal_intervals"]["0.8"]["threshold"])
CONFORMAL_95 = float(METRICS["conformal_intervals"]["0.95"]["threshold"])

JobType = Literal["GP", "MS"]
SexType = Literal["F", "M"]
AddressType = Literal["R", "U"]
FamsizeType = Literal["GT3", "LE3"]
PstatusType = Literal["A", "T"]
ParentJobType = Literal["at_home", "health", "other", "services", "teacher"]
ReasonType = Literal["course", "home", "other", "reputation"]
GuardianType = Literal["father", "mother", "other"]
YesNoType = Literal["no", "yes"]


class StudentFeatures(BaseModel):
    school: JobType
    sex: SexType
    age: Annotated[int, Field(ge=15, le=22)]
    address: AddressType
    famsize: FamsizeType
    Pstatus: PstatusType
    Medu: Annotated[int, Field(ge=0, le=4)]
    Fedu: Annotated[int, Field(ge=0, le=4)]
    Mjob: ParentJobType
    Fjob: ParentJobType
    reason: ReasonType
    guardian: GuardianType
    traveltime: Annotated[int, Field(ge=1, le=4)]
    studytime: Annotated[int, Field(ge=1, le=4)]
    failures: Annotated[int, Field(ge=0, le=3)]
    schoolsup: YesNoType
    famsup: YesNoType
    paid: YesNoType
    activities: YesNoType
    nursery: YesNoType
    higher: YesNoType
    internet: YesNoType
    romantic: YesNoType
    famrel: Annotated[int, Field(ge=1, le=5)]
    freetime: Annotated[int, Field(ge=1, le=5)]
    goout: Annotated[int, Field(ge=1, le=5)]
    Dalc: Annotated[int, Field(ge=1, le=5)]
    Walc: Annotated[int, Field(ge=1, le=5)]
    health: Annotated[int, Field(ge=1, le=5)]
    absences: Annotated[int, Field(ge=0, le=75)]


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionResponse(BaseModel):
    prediction: float
    interval_80: tuple[float, float]
    interval_95: tuple[float, float]
    base_value: float
    top_features: list[FeatureContribution]
    model: str
    conformal_threshold_80: float
    conformal_threshold_95: float
    disclaimer: str


class ModelInfo(BaseModel):
    model: str
    params: dict[str, Any]
    feature_count: int
    numeric_features: list[str]
    categorical_features: list[str]
    training_rows: int
    holdout_rows: int
    holdout_metrics: dict[str, float]
    conformal_intervals: dict[str, dict[str, float]]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str
    model_path: str


app = FastAPI(
    title="Student Performance Prediction API",
    version="1.0.0",
    description=(
        "FastAPI service for the phase 5 Random Forest model that predicts "
        "final grade G3 from 30 student features."
    ),
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _features_to_frame(features: StudentFeatures) -> pd.DataFrame:
    return pd.DataFrame([features.model_dump()], columns=FEATURE_COLUMNS)


def _explain(frame: pd.DataFrame) -> tuple[float, list[FeatureContribution]]:
    transformed = PREPROCESSOR.transform(frame)
    shap_values = EXPLAINER.shap_values(transformed)
    aggregated = aggregate_shap(
        np.atleast_2d(shap_values),
        PREPROCESSOR.get_feature_names_out(),
        frame.index,
        CATEGORICAL_FEATURES,
    )
    base_value = float(np.ravel(EXPLAINER.expected_value)[0])
    ranked = sorted(
        aggregated.iloc[0].items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:5]
    contributions = [
        FeatureContribution(feature=name, contribution=float(value))
        for name, value in ranked
    ]
    return base_value, contributions


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model=MODEL_DISPLAY_NAME,
        model_path=MODEL_PATH.relative_to(ROOT).as_posix(),
    )


@app.get("/api/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    return ModelInfo(
        model=MODEL_DISPLAY_NAME,
        params={
            key: value
            for key, value in MODEL_ESTIMATOR.get_params().items()
            if key
            in {
                "n_estimators",
                "max_depth",
                "min_samples_leaf",
                "min_samples_split",
                "max_features",
            }
        },
        feature_count=len(FEATURE_COLUMNS),
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        training_rows=int(METRICS["protocol"]["dev_rows"]),
        holdout_rows=int(METRICS["protocol"]["holdout_rows"]),
        holdout_metrics=METRICS["final_holdout_metrics"],
        conformal_intervals=METRICS["conformal_intervals"],
        disclaimer=DISCLAIMER,
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict(features: StudentFeatures) -> PredictionResponse:
    frame = _features_to_frame(features)
    prediction = float(MODEL.predict(frame)[0])
    base_value, top_features = _explain(frame)
    return PredictionResponse(
        prediction=prediction,
        interval_80=(
            prediction - CONFORMAL_80,
            prediction + CONFORMAL_80,
        ),
        interval_95=(
            prediction - CONFORMAL_95,
            prediction + CONFORMAL_95,
        ),
        base_value=base_value,
        top_features=top_features,
        model=MODEL_DISPLAY_NAME,
        conformal_threshold_80=CONFORMAL_80,
        conformal_threshold_95=CONFORMAL_95,
        disclaimer=DISCLAIMER,
    )


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.deploy_api:app", host="127.0.0.1", port=8000)