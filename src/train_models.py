import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_PATH = MODEL_DIR / "metrics.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
NATIVE_IMPORTANCE_PATH = MODEL_DIR / "model_feature_importance.csv"
PREDICTIONS_PATH = MODEL_DIR / "test_predictions.csv"


def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]
    return X_train, X_test, y_train, y_test


def make_preprocessor(X):
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def build_pipeline(estimator, X):
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(X)),
            ("model", estimator),
        ]
    )


def candidate_models(X):
    return {
        "Dummy (mean)": (DummyRegressor(strategy="mean"), {}),
        "Linear Regression": (LinearRegression(), {}),
        "Ridge": (
            Ridge(),
            {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=500,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [1.0, 0.5],
            },
        ),
        "Histogram Gradient Boosting": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__learning_rate": [0.05, 0.1],
                "model__max_iter": [200, 400],
                "model__max_leaf_nodes": [15, 31],
                "model__l2_regularization": [0.0, 1.0],
            },
        ),
    }


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_error": float(np.mean(error)),
        "within_5_pct": float(np.mean(np.abs(error) <= 5) * 100),
        "within_10_pct": float(np.mean(np.abs(error) <= 10) * 100),
    }


def run_experiment(X_train, X_test, y_train, y_test):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted_models = {}
    best_params = {}

    for name, (estimator, params) in candidate_models(X_train).items():
        pipeline = build_pipeline(estimator, X_train)
        if params:
            search = GridSearchCV(
                pipeline,
                params,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params[name] = {
                key: (value.item() if hasattr(value, "item") else value)
                for key, value in search.best_params_.items()
            }
        else:
            model = pipeline.fit(X_train, y_train)
            best_params[name] = {}

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            n_jobs=-1,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )
        test_metrics = compute_metrics(y_test, model.predict(X_test))

        rows.append(
            {
                "model": name,
                "tuned": bool(params),
                "cv_mae_mean": float(-scores["test_mae"].mean()),
                "cv_mae_std": float(scores["test_mae"].std()),
                "cv_rmse_mean": float(-scores["test_rmse"].mean()),
                "cv_rmse_std": float(scores["test_rmse"].std()),
                "cv_r2_mean": float(scores["test_r2"].mean()),
                "cv_r2_std": float(scores["test_r2"].std()),
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        fitted_models[name] = model

    results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best_name = results.loc[0, "model"]
    return results, fitted_models[best_name], best_params, best_name


def feature_importance_table(best_model, X_test, y_test):
    preprocessor = best_model.named_steps["preprocessor"]
    model = best_model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    permutation = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=-1,
    )
    permutation_table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "permutation_importance_mean": permutation.importances_mean,
            "permutation_importance_std": permutation.importances_std,
        }
    ).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)

    if hasattr(model, "feature_importances_"):
        native = model.feature_importances_
        native_method = "impurity-based feature importance (training data)"
    elif hasattr(model, "coef_"):
        native = np.abs(np.ravel(model.coef_))
        native_method = "absolute model coefficients"
    else:
        native = None
        native_method = "unavailable"

    if native is not None and len(native) == len(feature_names):
        native_table = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": native,
                "method": native_method,
            }
        ).sort_values("importance", ascending=False).reset_index(drop=True)
    else:
        native_table = pd.DataFrame(
            columns=["feature", "importance", "method"]
        )

    return permutation_table, native_table, native_method


def save_predictions(best_model, X_test, y_test, path):
    y_true = np.asarray(y_test, dtype=float)
    y_pred = np.asarray(best_model.predict(X_test), dtype=float)
    predictions = pd.DataFrame(
        {
            "actual": y_true,
            "predicted": y_pred,
            "residual": y_pred - y_true,
            "abs_error": np.abs(y_pred - y_true),
        }
    )
    predictions["within_5"] = predictions["abs_error"] <= 5
    predictions.index.name = "row"
    predictions.to_csv(path)
    return predictions


def build_metrics(
    results,
    best_name,
    best_params,
    permutation_table,
    native_table,
    native_method,
    X_train,
    y_train,
    y_test,
    predictions,
):
    best_row = results.loc[results["model"] == best_name].iloc[0]
    baseline_row = results.loc[results["model"] == "Dummy (mean)"].iloc[0]

    def native_records(frame):
        return json.loads(frame.to_json(orient="records"))

    mae_reduction = (
        (baseline_row["test_mae"] - best_row["test_mae"]) / baseline_row["test_mae"] * 100
    )
    rmse_reduction = (
        (baseline_row["test_rmse"] - best_row["test_rmse"]) / baseline_row["test_rmse"] * 100
    )
    r2_gain = best_row["test_r2"] - baseline_row["test_r2"]

    payload = {
        "random_state": RANDOM_STATE,
        "data": {
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "feature_count": int(X_train.shape[1]),
            "target": "G3",
            "task": "regression",
        },
        "best_model": best_name,
        "best_params": best_params.get(best_name, {}),
        "cross_validation": {
            "folds": 5,
            "shuffle": True,
            "tuning_scoring": "neg_root_mean_squared_error",
            "reported_scoring": ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
        },
        "best_model_cv": {
            "mae_mean": float(best_row["cv_mae_mean"]),
            "mae_std": float(best_row["cv_mae_std"]),
            "rmse_mean": float(best_row["cv_rmse_mean"]),
            "rmse_std": float(best_row["cv_rmse_std"]),
            "r2_mean": float(best_row["cv_r2_mean"]),
            "r2_std": float(best_row["cv_r2_std"]),
        },
        "best_model_test": {
            "mae": float(best_row["test_mae"]),
            "rmse": float(best_row["test_rmse"]),
            "r2": float(best_row["test_r2"]),
            "mean_error": float(best_row["test_mean_error"]),
            "within_5_pct": float(best_row["test_within_5_pct"]),
            "within_10_pct": float(best_row["test_within_10_pct"]),
        },
        "dummy_baseline_test": {
            "mae": float(baseline_row["test_mae"]),
            "rmse": float(baseline_row["test_rmse"]),
            "r2": float(baseline_row["test_r2"]),
        },
        "improvement_over_baseline": {
            "mae_reduction_pct": float(mae_reduction),
            "rmse_reduction_pct": float(rmse_reduction),
            "r2_gain": float(r2_gain),
        },
        "feature_importance": {
            "method": "permutation importance on held-out test set (R2 decrease)",
            "top_features": json.loads(
                permutation_table.head(15).to_json(orient="records")
            ),
            "native_method": native_method,
            "native_top_features": json.loads(
                native_table.head(15).to_json(orient="records")
            ),
        },
        "test_predictions": {
            "rows": int(len(predictions)),
            "mae": float(predictions["abs_error"].mean()),
            "rmse": float(np.sqrt(np.mean(predictions["residual"] ** 2))),
            "within_5_pct": float(predictions["within_5"].mean() * 100),
        },
        "model_comparison": native_records(results),
    }
    return payload


def save_artifacts(
    X_train,
    X_test,
    y_train,
    y_test,
    results,
    best_model,
    best_params,
    best_name,
):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(COMPARISON_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    importance_table, native_table, native_method = feature_importance_table(
        best_model, X_test, y_test
    )
    importance_table.to_csv(IMPORTANCE_PATH, index=False)
    if not native_table.empty:
        native_table.to_csv(NATIVE_IMPORTANCE_PATH, index=False)

    predictions = save_predictions(best_model, X_test, y_test, PREDICTIONS_PATH)

    metrics = build_metrics(
        results,
        best_name,
        best_params,
        importance_table,
        native_table,
        native_method,
        X_train,
        y_train,
        y_test,
        predictions,
    )
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics, importance_table, native_table, native_method, predictions


def main():
    X_train, X_test, y_train, y_test = load_data()
    results, best_model, best_params, best_name = run_experiment(
        X_train, X_test, y_train, y_test
    )
    metrics, importance_table, native_table, native_method, predictions = save_artifacts(
        X_train,
        X_test,
        y_train,
        y_test,
        results,
        best_model,
        best_params,
        best_name,
    )

    display_columns = [
        "model",
        "cv_rmse_mean",
        "cv_r2_mean",
        "test_mae",
        "test_rmse",
        "test_r2",
    ]
    print(results[display_columns].round(4).to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Best parameters: {best_params.get(best_name, {})}")
    print(f"Test metrics: {metrics['best_model_test']}")
    print(f"Artifacts written to {MODEL_DIR}")


if __name__ == "__main__":
    raise SystemExit(main())
