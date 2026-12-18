# Student Performance Analytics

## Machine Learning Report — Predicting Final Grade (G3)

Phase 4 | December 18, 2026

### 1. Objective

Build and evaluate a regression model that predicts a student's final grade (`G3`, 0–20) from the 30 processed features prepared in phase 2. The model is intended as a screening and early-warning aid, not as an automatic decision-maker.

### 2. Data and Feature Set

- Source: UCI Student Performance dataset, mathematics track (`data/raw/student-mat.csv`).
- Records: 395 students; 33 raw columns.
- Modeling features: 30 (17 categorical, 13 numeric).
- Target: `G3`.
- Missing values: 0 in the training and test features.
- Split: 80/20 random split with `random_state=42`, producing 316 training rows and 79 test rows.

The phase 2 feature set excludes the prior-period grades `G1` and `G2`. This makes the task harder but defines a realistic scenario in which only student characteristics and study habits are available before the final grade. A separate model that includes `G1`/`G2` should be treated as a different prediction task with its own availability assumptions.

### 3. Method

All preprocessing is fitted inside the model pipeline using training data only:

- Numeric features: median imputation, then standardization.
- Categorical features: most-frequent imputation, then one-hot encoding with unknown categories ignored.

The expanded feature space has 56 columns. Five candidates were compared:

1. Dummy regression using the training mean (baseline).
2. Linear regression.
3. Ridge regression (alpha tuned over 0.01–100).
4. Random forest (500 trees; max depth, minimum samples per leaf, and max features tuned).
5. Histogram gradient boosting (learning rate, iterations, leaf count, and L2 regularization tuned).

Model selection used 5-fold shuffled cross-validation on the training set (`random_state=42`) with RMSE as the tuning score. The test set was held out until the final evaluation. Reported metrics are MAE, RMSE, R², mean error (predicted minus actual), and the percentage of predictions within 5 or 10 grade points.

### 4. Results

Models are ordered by cross-validated RMSE.

| Model | Tuned | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Within 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | yes | 2.980 | 3.915 | 0.224 | 3.044 | 3.794 | 0.298 | 79.7% |
| Histogram Gradient Boosting | yes | 3.099 | 3.994 | 0.194 | 3.161 | 3.883 | 0.265 | 79.7% |
| Ridge | yes | 3.270 | 4.278 | 0.079 | 3.361 | 4.158 | 0.157 | 78.5% |
| Dummy (mean) | no | 3.403 | 4.563 | -0.035 | 3.646 | 4.550 | -0.010 | 75.9% |
| Linear Regression | no | 3.523 | 4.607 | -0.092 | 3.395 | 4.196 | 0.141 | 83.5% |

**Selected model:** Random Forest with 500 trees, unlimited depth, `max_features=0.5`, and `min_samples_leaf=2`.

**Cross-validated performance (mean ± std across 5 folds):**

- MAE: 2.980 ± 0.350
- RMSE: 3.915 ± 0.369
- R²: 0.224 ± 0.102

**Held-out test performance:**

- MAE: 3.044
- RMSE: 3.794
- R²: 0.298
- Mean error: +0.147 (very slight overprediction)
- Within 5 grade points: 79.7% (63 of 79)
- Within 10 grade points: 98.7% (78 of 79)

**Against the mean baseline:**

- MAE reduction: 16.5%
- RMSE reduction: 16.6%
- R² gain: +0.308

The random forest is the best model by cross-validated RMSE and has the best test R². Linear regression is a useful nuance: it has the highest within-5 rate (83.5%) but worse RMSE and R², and its cross-validated R² is negative. The tree ensembles therefore trade a few near-misses for better overall error and variance explanation.

The model explains about 30% of the test-set variance in `G3`. Roughly 70% remains unexplained by these 30 features, which is expected when prior grades are excluded and the data are observational and small.

### 5. Feature Importance

Permutation importance on the test set measures the decrease in R² when each original feature is shuffled. Native random-forest impurity importance is shown as a secondary view.

**Top permutation features (original feature space):**

| Feature | Mean R² decrease | Std |
|---|---:|---:|
| failures | 0.210 | 0.061 |
| absences | 0.153 | 0.060 |
| sex | 0.048 | 0.018 |
| goout | 0.043 | 0.018 |
| Medu | 0.033 | 0.012 |
| schoolsup | 0.029 | 0.015 |
| guardian | 0.023 | 0.011 |
| age | 0.022 | 0.014 |
| reason | 0.012 | 0.008 |
| studytime | 0.008 | 0.009 |

**Top native random-forest features (expanded space):**

| Feature | Importance |
|---|---:|
| numeric__absences | 0.171 |
| numeric__failures | 0.137 |
| numeric__health | 0.044 |
| numeric__goout | 0.042 |
| numeric__age | 0.037 |
| numeric__Medu | 0.033 |
| numeric__studytime | 0.031 |
| numeric__Fedu | 0.028 |
| numeric__Walc | 0.027 |
| numeric__freetime | 0.027 |

`failures` (previous class failures) and `absences` are the dominant signals in both views. `sex`, `goout`, `Medu`, `schoolsup`, `guardian`, and `age` add smaller but consistent signal. `studytime` has a modest native importance but a small permutation effect, suggesting its signal overlaps with other features or is nonlinear in a way that shuffling on 79 test rows does not isolate well. These are associations, not causal effects.

### 6. Error Analysis

The test predictions have a mean of 10.92 versus an actual mean of 10.77. Predictions range from 3.725 to 14.416, while actual grades range from 0 to 19. The model therefore compresses the extremes: it rarely predicts very low or very high grades.

- All five test students with an actual grade of 0 were predicted between 3.725 and 11.036. Four of the five had absolute errors above 5; one (predicted 3.725) was within 5.
- The largest errors are concentrated at the extremes: actual 0 predicted 7.1–11.0, and actual 17/19 predicted 9.6/12.2.
- The single test row outside the 10-point threshold has an absolute error of 11.036 (actual 0, predicted 11.036).
- The residual mean is +0.147, so the model is almost unbiased on average, but the residuals are large at the tails (residual std 3.815).

The test predictions file contains no student identifiers; row numbers are positions in the test split, not IDs.

### 7. Limitations

- The dataset contains only 395 mathematics records, and the test set has 79 rows. Metrics are volatile and a different split could change the ranking or the R² substantially.
- `G1` and `G2` are excluded. If they are available at prediction time, a separate model using them would likely be much stronger; if they are not, excluding them is the correct design.
- The data are observational and come from one subject/cohort. Associations are not causal effects, and results should not be generalized automatically to other schools, subjects, or years.
- Several features are self-reported or parent-reported and may contain measurement error.
- Hyperparameter tuning and model selection used the same training cross-validation that produced the reported CV scores; a nested cross-validation would give a more conservative performance estimate.
- Random-forest predictions shrink toward the mean and perform poorly at the extremes. The model is not suitable for high-stakes decisions without human review and uncertainty estimates.
- Subgroup performance (for example by sex, guardian, or age) was not audited here; fairness and bias checks are needed before any operational use.

### 8. Next Steps

1. Train a separate model with `G1`/`G2` included, clearly documenting when those grades would be available.
2. Use repeated cross-validation and nested tuning for a more stable performance estimate.
3. Add interval or quantile predictions so users can see uncertainty, especially near the extremes.
4. Evaluate classification tasks (pass/fail or grade bands) with appropriate metrics and calibration if decisions are categorical.
5. Audit subgroup performance and collect more data from other subjects, schools, and years.
6. Use the model as a screening aid with human oversight, and monitor drift in production.

### 9. Reproducibility

Run the training pipeline from the repository root:

```powershell
python -m src.train_models
```

Run and execute the narrative notebook:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/03-machine-learning.ipynb
```

Artifacts written to `models/`:

- `best_model.joblib` — fitted preprocessing and random-forest pipeline.
- `model_comparison.csv` — all candidate models and metrics.
- `metrics.json` — selected metrics, baseline comparison, and feature importance.
- `feature_importance.csv` — permutation importance for original features.
- `model_feature_importance.csv` — native importance for expanded features.
- `test_predictions.csv` — test-set actual, predicted, residual, and absolute error.

Environment used: Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2. Random seed: 42. See `requirements.txt`.

### 10. Conclusion

The tuned random forest is the best of the tested models: test MAE 3.04, RMSE 3.79, R² 0.298, with 79.7% of predictions within 5 grade points and 98.7% within 10. It improves on the mean baseline by about 16.5% in MAE and 16.6% in RMSE. Prior failures and absences are the strongest non-grade signals. The model is a useful screening aid for identifying students who may need support, but its modest explanatory power, small sample, and weak performance at grade extremes mean it should not be used as a standalone decision-maker.
