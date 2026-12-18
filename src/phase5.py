import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    RepeatedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
SPLIT_SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
PHASE5_DIR = ROOT / "models" / "phase5"


def load_full_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]
    X = pd.concat([X_train, X_test], ignore_index=True)
    y = pd.concat([y_train, y_test], ignore_index=True)
    return X, y


def make_dev_holdout(X, y):
    X_dev, X_hold, y_dev, y_hold = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SPLIT_SEED,
    )
    return (
        X_dev.reset_index(drop=True),
        X_hold.reset_index(drop=True),
        y_dev.reset_index(drop=True),
        y_hold.reset_index(drop=True),
    )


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


def estimator_for(name, params):
    if name == "Random Forest":
        return RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            **params,
        )
    if name == "Extra Trees":
        return ExtraTreesRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            **params,
        )
    if name == "Histogram Gradient Boosting":
        return HistGradientBoostingRegressor(
            random_state=RANDOM_STATE,
            **params,
        )
    raise ValueError(f"Unknown model: {name}")


def optuna_objective(name, X, y, cv):
    def objective(trial):
        if name in {"Random Forest", "Extra Trees"}:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 300, 800, step=100),
                "max_depth": trial.suggest_categorical(
                    "max_depth", [None, 5, 8, 12, 16, 20]
                ),
                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 1, 8
                ),
                "min_samples_split": trial.suggest_int(
                    "min_samples_split", 2, 20
                ),
                "max_features": trial.suggest_categorical(
                    "max_features", [1.0, 0.7, 0.5, 0.3, "sqrt"]
                ),
            }
        else:
            params = {
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "max_iter": trial.suggest_int(
                    "max_iter", 100, 600, step=100
                ),
                "max_leaf_nodes": trial.suggest_int(
                    "max_leaf_nodes", 7, 63, step=8
                ),
                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 5, 30
                ),
                "l2_regularization": trial.suggest_float(
                    "l2_regularization", 1e-8, 10.0, log=True
                ),
            }

        pipeline = build_pipeline(estimator_for(name, params), X)
        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        return -float(np.mean(scores))

    return objective


def tune_model(name, X, y, n_trials=40):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(
        optuna_objective(name, X, y, cv),
        n_trials=n_trials,
    )
    trials = study.trials_dataframe()
    return study, trials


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


def repeated_cv_evaluation(models, X, y, n_repeats=5):
    cv = RepeatedKFold(
        n_splits=5,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    rows = []
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            n_jobs=1,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )
        rows.append(
            {
                "model": name,
                "cv_mae_mean": float(-scores["test_mae"].mean()),
                "cv_mae_std": float(scores["test_mae"].std()),
                "cv_rmse_mean": float(-scores["test_rmse"].mean()),
                "cv_rmse_std": float(scores["test_rmse"].std()),
                "cv_r2_mean": float(scores["test_r2"].mean()),
                "cv_r2_std": float(scores["test_r2"].std()),
                "folds": int(len(scores["test_rmse"])),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)


def oof_predictions(pipeline, X, y):
    predictions = np.full(len(y), np.nan, dtype=float)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, hold_idx in cv.split(X):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions[hold_idx] = model.predict(X.iloc[hold_idx])
    return predictions


def nested_cv_evaluation(name, pipeline_factory, distributions, X, y, n_iter=20):
    rows = []
    outer = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for fold, (train_idx, hold_idx) in enumerate(outer.split(X)):
        search = RandomizedSearchCV(
            pipeline_factory(),
            distributions,
            n_iter=n_iter,
            cv=5,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = search.best_estimator_.predict(X.iloc[hold_idx])
        rows.append(
            {
                "model": name,
                "fold": fold,
                "inner_cv_rmse": float(-search.best_score_),
                **compute_metrics(y.iloc[hold_idx], predictions),
            }
        )
    return pd.DataFrame(rows)


def random_forest_distributions():
    return {
        "model__n_estimators": [300, 500, 700],
        "model__max_depth": [None, 5, 8, 12, 16, 20],
        "model__min_samples_leaf": [1, 2, 4, 6, 8],
        "model__min_samples_split": [2, 4, 8, 12, 20],
        "model__max_features": [1.0, 0.7, 0.5, 0.3, "sqrt"],
    }


def extra_trees_distributions():
    return {
        "model__n_estimators": [300, 500, 700],
        "model__max_depth": [None, 5, 8, 12, 16, 20],
        "model__min_samples_leaf": [1, 2, 4, 6, 8],
        "model__min_samples_split": [2, 4, 8, 12, 20],
        "model__max_features": [1.0, 0.7, 0.5, 0.3, "sqrt"],
    }


def hgb_distributions():
    return {
        "model__learning_rate": [0.02, 0.05, 0.1, 0.15],
        "model__max_iter": [200, 300, 400, 600],
        "model__max_leaf_nodes": [7, 15, 31, 63],
        "model__min_samples_leaf": [5, 10, 20, 30],
        "model__l2_regularization": [0.0, 0.01, 0.1, 1.0],
    }


def ridge_distributions():
    return {"model__alpha": list(np.logspace(-3, 3, 25))}


def build_ridge(X, alpha=1.0):
    return build_pipeline(Ridge(alpha=alpha), X)


def build_stacking(tuned, X):
    return StackingRegressor(
        estimators=[
            ("rf", tuned["Random Forest"]),
            ("hgb", tuned["Histogram Gradient Boosting"]),
            ("ridge", tuned["Ridge"]),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=1,
    )


def build_voting(tuned, X):
    return VotingRegressor(
        estimators=[
            ("rf", tuned["Random Forest"]),
            ("hgb", tuned["Histogram Gradient Boosting"]),
            ("ridge", tuned["Ridge"]),
        ],
        weights=[1, 1, 1],
    )


def feature_selection_pipeline(X, tuned_rf_params):
    selection_estimator = RandomForestRegressor(
        n_estimators=150,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    selector = RFECV(
        estimator=selection_estimator,
        step=2,
        cv=5,
        min_features_to_select=10,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(X)),
            ("selector", selector),
            (
                "model",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    **tuned_rf_params,
                ),
            ),
        ]
    )


def original_feature_name(transformed_name, categorical_columns):
    if transformed_name.startswith("numeric__"):
        return transformed_name.split("__", 1)[1]
    if transformed_name.startswith("categorical__"):
        remainder = transformed_name.split("__", 1)[1]
        for column in categorical_columns:
            if remainder == column or remainder.startswith(column + "_"):
                return column
    return transformed_name


def aggregate_shap(shap_matrix, feature_names, X_index, categorical_columns):
    frame = pd.DataFrame(shap_matrix, columns=feature_names, index=X_index)
    original_names = [
        original_feature_name(name, categorical_columns)
        for name in feature_names
    ]
    aggregated = pd.DataFrame(index=X_index)
    for column in dict.fromkeys(original_names):
        mask = np.array(original_names) == column
        aggregated[column] = shap_matrix[:, mask].sum(axis=1)
    return aggregated


def shap_analysis(final_model, X_dev, X_hold, y_hold):
    preprocessor = final_model.named_steps["preprocessor"]
    model = final_model.named_steps["model"]
    categorical_columns = X_dev.select_dtypes(exclude=np.number).columns.tolist()

    X_dev_trans = preprocessor.transform(X_dev)
    X_hold_trans = preprocessor.transform(X_hold)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_dev = explainer.shap_values(X_dev_trans)
    shap_hold = explainer.shap_values(X_hold_trans)

    aggregated_dev = aggregate_shap(
        shap_dev,
        feature_names,
        X_dev.index,
        categorical_columns,
    )
    global_importance = (
        aggregated_dev.abs().mean().sort_values(ascending=False)
    )
    global_frame = global_importance.rename_axis("feature").reset_index(
        name="mean_abs_shap"
    )
    global_frame.to_csv(PHASE5_DIR / "shap_global.csv", index=False)

    base_value = float(np.ravel(explainer.expected_value)[0])
    explanation = shap.Explanation(
        values=aggregated_dev.to_numpy(),
        base_values=np.full(len(aggregated_dev), base_value),
        data=X_dev[aggregated_dev.columns].to_numpy(),
        feature_names=list(aggregated_dev.columns),
    )
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.gcf().savefig(PHASE5_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.gcf().savefig(
        PHASE5_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight"
    )
    plt.close()

    hold_predictions = final_model.predict(X_hold)
    errors = np.abs(y_hold.to_numpy() - hold_predictions)
    worst_index = int(np.argmax(errors))
    aggregated_hold = aggregate_shap(
        shap_hold,
        feature_names,
        X_hold.index,
        categorical_columns,
    )
    local_values = aggregated_hold.iloc[worst_index]
    local_explanation = shap.Explanation(
        values=local_values.to_numpy(),
        base_values=base_value,
        data=X_hold.iloc[worst_index][local_values.index].to_numpy(),
        feature_names=list(local_values.index),
    )
    shap.plots.waterfall(
        local_explanation,
        max_display=15,
        show=False,
    )
    plt.gcf().savefig(
        PHASE5_DIR / "shap_local_waterfall.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    local_frame = aggregated_hold.copy()
    local_frame["actual"] = y_hold.to_numpy()
    local_frame["predicted"] = hold_predictions
    local_frame["absolute_error"] = errors
    local_frame.to_csv(PHASE5_DIR / "shap_local.csv")

    return {
        "global_top_10": global_frame.head(10).to_dict(orient="records"),
        "worst_holdout_row": int(worst_index),
        "worst_actual": float(y_hold.iloc[worst_index]),
        "worst_predicted": float(hold_predictions[worst_index]),
    }


def pdp_analysis(final_model, X_dev):
    X_pdp = X_dev.copy()
    for column in X_pdp.select_dtypes(include=np.number).columns:
        X_pdp[column] = X_pdp[column].astype(float)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    features = ["failures", "absences", "studytime", "goout"]
    for ax, feature in zip(axes.ravel(), features):
        PartialDependenceDisplay.from_estimator(
            final_model,
            X_pdp,
            features=[feature],
            kind="average",
            ax=ax,
        )
    figure.tight_layout()
    figure.savefig(PHASE5_DIR / "pdp.png", dpi=150, bbox_inches="tight")
    plt.close()


def subgroup_metrics(y_true, y_pred, X_df, split_name):
    rows = []

    def add(group_column, labels):
        frame = pd.DataFrame(
            {
                "group": labels,
                "actual": np.asarray(y_true, dtype=float),
                "predicted": np.asarray(y_pred, dtype=float),
            }
        )
        for group, group_frame in frame.groupby("group"):
            metrics = compute_metrics(
                group_frame["actual"], group_frame["predicted"]
            )
            rows.append(
                {
                    "split": split_name,
                    "subgroup": group_column,
                    "group": str(group),
                    "n": int(len(group_frame)),
                    **metrics,
                }
            )

    add("sex", X_df["sex"])
    add("guardian", X_df["guardian"])
    add(
        "age_group",
        np.where(X_df["age"] < 18, "under_18", "18_plus"),
    )
    add(
        "failures_zero",
        np.where(X_df["failures"] == 0, "zero_failures", "had_failures"),
    )
    add(
        "absences_high",
        np.where(
            X_df["absences"] >= 10,
            "absences_ge_10",
            "absences_lt_10",
        ),
    )
    add("schoolsup", X_df["schoolsup"])
    return pd.DataFrame(rows)


def conformal_intervals(final_model, X_dev, y_dev, X_hold, y_hold):
    oof = oof_predictions(final_model, X_dev, y_dev)
    residuals = np.abs(np.asarray(y_dev, dtype=float) - oof)
    final_model = clone(final_model).fit(X_dev, y_dev)
    predictions = final_model.predict(X_hold)
    actual = np.asarray(y_hold, dtype=float)
    n = len(residuals)

    results = {}
    for coverage in (0.80, 0.95):
        level = coverage
        k = int(np.ceil((n + 1) * level))
        if k > n:
            threshold = float(np.max(residuals))
        else:
            threshold = float(np.sort(residuals)[k - 1])
        lower = predictions - threshold
        upper = predictions + threshold
        covered = (actual >= lower) & (actual <= upper)
        results[str(level)] = {
            "coverage": float(np.mean(covered)),
            "average_width": float(np.mean(upper - lower)),
            "threshold": threshold,
        }

    frame = pd.DataFrame(
        {
            "actual": actual,
            "predicted": predictions,
            "residual": predictions - actual,
            "abs_error": np.abs(predictions - actual),
            "lower_80": predictions - results["0.8"]["threshold"],
            "upper_80": predictions + results["0.8"]["threshold"],
            "lower_95": predictions - results["0.95"]["threshold"],
            "upper_95": predictions + results["0.95"]["threshold"],
        }
    )
    frame.to_csv(PHASE5_DIR / "holdout_predictions.csv", index=False)
    return results, final_model, frame


def build_tuned_dictionary(tuned_params, ridge_pipeline, X):
    tuned = {
        "Random Forest": build_pipeline(
            estimator_for("Random Forest", tuned_params["Random Forest"]),
            X,
        ),
        "Extra Trees": build_pipeline(
            estimator_for("Extra Trees", tuned_params["Extra Trees"]),
            X,
        ),
        "Histogram Gradient Boosting": build_pipeline(
            estimator_for(
                "Histogram Gradient Boosting",
                tuned_params["Histogram Gradient Boosting"],
            ),
            X,
        ),
        "Ridge": ridge_pipeline,
    }
    tuned["Stacking"] = build_stacking(tuned, X)
    tuned["Voting"] = build_voting(tuned, X)
    return tuned


def run_nested_cv(tuned, tuned_params, X, y):
    frames = []
    for name in [
        "Random Forest",
        "Extra Trees",
        "Histogram Gradient Boosting",
        "Ridge",
    ]:
        print(f"Nested cross-validation for {name}...")
        if name in {"Random Forest", "Extra Trees"}:
            distributions = (
                random_forest_distributions()
                if name == "Random Forest"
                else extra_trees_distributions()
            )
            factory = lambda: build_pipeline(
                estimator_for(name, tuned_params[name]), X
            )
        elif name == "Histogram Gradient Boosting":
            distributions = hgb_distributions()
            factory = lambda: build_pipeline(
                estimator_for(name, tuned_params[name]), X
            )
        elif name == "Ridge":
            distributions = ridge_distributions()
            factory = lambda: build_pipeline(Ridge(), X)
        else:
            distributions = {}
            factory = lambda: clone(tuned[name])

        if distributions:
            frame = nested_cv_evaluation(
                name, factory, distributions, X, y, n_iter=20
            )
        else:
            rows = []
            outer = KFold(
                n_splits=5, shuffle=True, random_state=RANDOM_STATE
            )
            for fold, (train_idx, hold_idx) in enumerate(outer.split(X)):
                model = clone(tuned[name]).fit(
                    X.iloc[train_idx], y.iloc[train_idx]
                )
                predictions = model.predict(X.iloc[hold_idx])
                rows.append(
                    {
                        "model": name,
                        "fold": fold,
                        **compute_metrics(
                            y.iloc[hold_idx], predictions
                        ),
                    }
                )
            frame = pd.DataFrame(rows)
        frame.to_csv(
            PHASE5_DIR / f"nested_cv_{name.lower().replace(' ', '_')}.csv",
            index=False,
        )
        frames.append(frame)

    nested = pd.concat(frames, ignore_index=True)
    summary = (
        nested.groupby("model", as_index=False)
        .agg(
            nested_mae_mean=("mae", "mean"),
            nested_rmse_mean=("rmse", "mean"),
            nested_r2_mean=("r2", "mean"),
            folds=("fold", "count"),
        )
        .sort_values("nested_rmse_mean")
    )
    return summary, frames


def main():
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)

    X_full, y_full = load_full_data()
    X_dev, X_hold, y_dev, y_hold = make_dev_holdout(X_full, y_full)
    print(
        f"Full data: {X_full.shape}; "
        f"dev: {X_dev.shape}; holdout: {X_hold.shape}"
    )

    params_path = PHASE5_DIR / "tuned_params.json"
    retune = "--retune" in sys.argv
    reuse = (not retune) and params_path.exists()

    if reuse:
        tuned_params = json.loads(params_path.read_text(encoding="utf-8"))
        ridge_params = tuned_params.pop("Ridge")
        ridge_pipeline = build_pipeline(
            Ridge(alpha=ridge_params["model__alpha"]),
            X_dev,
        )
        repeated = pd.read_csv(
            PHASE5_DIR / "model_comparison_repeated_cv.csv"
        )
        nested_summary = pd.read_csv(
            PHASE5_DIR / "model_comparison_nested_cv.csv"
        )
        print("Loaded cached tuning and cross-validation results.")
    else:
        tuned_params = {}
        for name in [
            "Random Forest",
            "Extra Trees",
            "Histogram Gradient Boosting",
        ]:
            print(f"Tuning {name} with Optuna...")
            study, trials = tune_model(name, X_dev, y_dev, n_trials=40)
            tuned_params[name] = study.best_params
            trials.to_csv(
                PHASE5_DIR
                / f"optuna_trials_{name.lower().replace(' ', '_')}.csv"
            )
            print(
                f"  best CV RMSE: {study.best_value:.4f} "
                f"params: {study.best_params}"
            )

        ridge_search = RandomizedSearchCV(
            build_pipeline(Ridge(), X_dev),
            ridge_distributions(),
            n_iter=20,
            cv=5,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        ridge_search.fit(X_dev, y_dev)
        ridge_params = ridge_search.best_params_
        ridge_pipeline = ridge_search.best_estimator_
        tuned_params["Ridge"] = ridge_params
        params_path.write_text(
            json.dumps(tuned_params, indent=2, default=float) + "\n",
            encoding="utf-8",
        )

    tuned = build_tuned_dictionary(tuned_params, ridge_pipeline, X_dev)

    if not reuse:
        print("Repeated cross-validation comparison...")
        repeated = repeated_cv_evaluation(tuned, X_dev, y_dev, n_repeats=5)
        repeated.to_csv(
            PHASE5_DIR / "model_comparison_repeated_cv.csv", index=False
        )
        print(repeated.round(4).to_string(index=False))

        nested_summary, _ = run_nested_cv(tuned, tuned_params, X_dev, y_dev)
        nested_summary.to_csv(
            PHASE5_DIR / "model_comparison_nested_cv.csv", index=False
        )
        print("\nNested CV summary:")
        print(nested_summary.round(4).to_string(index=False))
    else:
        print("Using cached repeated/nested CV results.")

    print("Feature-selection experiment...")
    rfecv_pipeline = feature_selection_pipeline(
        X_dev, tuned_params["Random Forest"]
    )
    rfecv_repeated = repeated_cv_evaluation(
        {"Random Forest + RFECV": rfecv_pipeline},
        X_dev,
        y_dev,
        n_repeats=3,
    )
    rfecv_repeated.to_csv(
        PHASE5_DIR / "feature_selection_repeated_cv.csv", index=False
    )
    rfecv_fitted = clone(rfecv_pipeline).fit(X_dev, y_dev)
    selector = rfecv_fitted.named_steps["selector"]
    feature_selection_summary = pd.DataFrame(
        {
            "model": ["Random Forest + RFECV"],
            "selected_expanded_features": [int(selector.n_features_)],
            "cv_rmse_mean": rfecv_repeated.loc[0, "cv_rmse_mean"],
            "cv_rmse_std": rfecv_repeated.loc[0, "cv_rmse_std"],
        }
    )
    feature_selection_summary.to_csv(
        PHASE5_DIR / "feature_selection_summary.csv", index=False
    )

    print("Final model selection...")
    final_candidates = [
        "Random Forest",
        "Extra Trees",
        "Histogram Gradient Boosting",
        "Ridge",
    ]
    nested_lookup = (
        nested_summary.set_index("model")["nested_rmse_mean"].to_dict()
    )
    repeated_lookup = repeated.set_index("model")["cv_rmse_mean"].to_dict()
    selection_rows = []
    for name in final_candidates:
        score = float(nested_lookup.get(name, np.inf))
        source = "nested_cv" if name in nested_lookup else "repeated_cv"
        if name not in nested_lookup:
            score = float(repeated_lookup.get(name, np.inf))
            source = "repeated_cv"
        selection_rows.append(
            {"model": name, "selection_rmse": score, "source": source}
        )
    selection = pd.DataFrame(selection_rows).sort_values(
        "selection_rmse"
    )
    selection.to_csv(PHASE5_DIR / "final_model_selection.csv", index=False)
    final_name = selection.loc[0, "model"]
    print(selection.round(4).to_string(index=False))
    print(f"Selected: {final_name}")

    if final_name == "Random Forest + RFECV":
        final_model = rfecv_pipeline
    else:
        final_model = clone(tuned[final_name]).fit(X_dev, y_dev)

    print("Holdout evaluation and conformal intervals...")
    holdout_metrics = compute_metrics(y_hold, final_model.predict(X_hold))
    conformal, final_model, holdout_frame = conformal_intervals(
        final_model, X_dev, y_dev, X_hold, y_hold
    )
    print("Holdout:", holdout_metrics)
    print("Conformal:", conformal)

    if final_name in {
        "Random Forest",
        "Extra Trees",
        "Histogram Gradient Boosting",
    }:
        interpretation = shap_analysis(final_model, X_dev, X_hold, y_hold)
        pdp_analysis(final_model, X_dev)
    else:
        interpretation = {
            "note": "Final model is not a tree ensemble; SHAP skipped."
        }

    dev_oof = oof_predictions(final_model, X_dev, y_dev)
    holdout_pred = final_model.predict(X_hold)
    subgroups = pd.concat(
        [
            subgroup_metrics(y_dev, dev_oof, X_dev, "dev_oof"),
            subgroup_metrics(y_hold, holdout_pred, X_hold, "holdout"),
        ],
        ignore_index=True,
    )
    subgroups.to_csv(PHASE5_DIR / "subgroup_metrics.csv", index=False)

    best_params = {
        "Random Forest": tuned_params["Random Forest"],
        "Extra Trees": tuned_params["Extra Trees"],
        "Histogram Gradient Boosting": tuned_params[
            "Histogram Gradient Boosting"
        ],
        "Ridge": ridge_params,
    }
    metrics_payload = {
        "protocol": {
            "full_data_rows": int(len(X_full)),
            "dev_rows": int(len(X_dev)),
            "holdout_rows": int(len(X_hold)),
            "dev_holdout_split_seed": SPLIT_SEED,
            "repeated_cv": "5-fold x 5 repeats",
            "nested_cv": "5-fold outer, inner 20-candidate random search",
            "optuna_trials_per_tree_model": 40,
            "ridge_random_search_candidates": 20,
            "random_state": RANDOM_STATE,
        },
        "optuna_best_params": best_params,
        "repeated_cv": repeated.to_dict(orient="records"),
        "nested_cv_summary": nested_summary.to_dict(orient="records"),
        "feature_selection": feature_selection_summary.to_dict(
            orient="records"
        ),
        "final_model": final_name,
        "final_selection": selection.to_dict(orient="records"),
        "final_holdout_metrics": holdout_metrics,
        "conformal_intervals": conformal,
        "interpretation": interpretation,
        "subgroup_metrics_file": "subgroup_metrics.csv",
    }
    (PHASE5_DIR / "phase5_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, default=float) + "\n",
        encoding="utf-8",
    )

    joblib.dump(final_model, PHASE5_DIR / "final_model.joblib")
    print(f"Artifacts written to {PHASE5_DIR}")


if __name__ == "__main__":
    main()
