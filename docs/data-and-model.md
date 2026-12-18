# Data, Features, and Models

This document describes the dataset, the 30-feature contract, preprocessing,
model comparisons, the final phase 5 model, interpretation results, uncertainty
calibration, and limitations. It is a reference; the detailed phase reports are
the authoritative narrative for each stage.

## 1. Dataset overview

- **Source:** UCI Student Performance dataset, mathematics track
  (`data/raw/student-mat.csv`).
- **Records:** 395 students.
- **Raw columns:** 33.
- **Missing values:** 0 in the modeling features.
- **Duplicate rows:** 0.
- **Target:** `G3`, final grade, 0-20.
- **Prior grades:** `G1` and `G2` exist in the raw data but are excluded from
  the modeling features. This is a deliberate design choice: the model uses only
  information available before the final grade.
- **Scope:** one subject/cohort (mathematics). Results are not automatically
  generalizable to other subjects, schools, or years.

The raw Portuguese-track file and related support files are present in
`data/raw/`, but the current model uses the mathematics data only.

Processed phase 2 tables:

| File | Shape / contents |
|---|---|
| `data/processed/X_train.csv` | 316 rows by 30 features |
| `data/processed/X_test.csv` | 79 rows by 30 features |
| `data/processed/y_train.csv` | 316 target values |
| `data/processed/y_test.csv` | 79 target values |

The processed tables are the input to both training scripts. The phase 5 script
concatenates them into the full 395-row dataset and creates a new 316/79
development/holdout split with seed 2026.

Observed grade summary from the data:

- `G1` mean: 10.91
- `G2` mean: 10.71
- `G3` mean: 10.42
- `G3` median: 11
- `G3` standard deviation: approximately 4.58
- `G3` range: 0-19 in the evaluation data; the dataset includes zero-valued
  grades.

The exploratory report contains some placeholders that were not completed. The
phase 4 and phase 5 reports contain the actual modeling results. Treat the EDA
document as historical notes, not as the final analysis.

## 2. Feature dictionary

The 30 modeling features are 13 numeric and 17 categorical.

### Numeric features

| Feature | Meaning | Range / notes |
|---|---|---|
| `age` | Student age | 15-22 |
| `Medu` | Mother's education | 0-4 |
| `Fedu` | Father's education | 0-4 |
| `traveltime` | Home-to-school travel time | 1-4 |
| `studytime` | Weekly study time | 1-4 |
| `failures` | Past class failures | 0-3 |
| `famrel` | Family relationships quality | 1-5 |
| `freetime` | Free time after school | 1-5 |
| `goout` | Going out with friends | 1-5 |
| `Dalc` | Daily alcohol consumption | 1-5 |
| `Walc` | Weekend alcohol consumption | 1-5 |
| `health` | Health status | 1-5 |
| `absences` | School absences | 0-75 |

### Categorical features

| Feature | Meaning | Allowed values |
|---|---|---|
| `school` | School location | `GP`, `MS` |
| `sex` | Student sex | `F`, `M` |
| `address` | Student address type | `R`, `U` |
| `famsize` | Family size | `GT3`, `LE3` |
| `Pstatus` | Parent living status | `A`, `T` |
| `Mjob` | Mother's job | `at_home`, `health`, `other`, `services`, `teacher` |
| `Fjob` | Father's job | `at_home`, `health`, `other`, `services`, `teacher` |
| `reason` | Enrollment reason | `course`, `home`, `other`, `reputation` |
| `guardian` | Guardian | `father`, `mother`, `other` |
| `schoolsup` | School support | `no`, `yes` |
| `famsup` | Family support | `no`, `yes` |
| `paid` | Paid classes | `no`, `yes` |
| `activities` | Extra-activities participation | `no`, `yes` |
| `nursery` | Nursery attendance | `no`, `yes` |
| `higher` | Wants to take higher education | `no`, `yes` |
| `internet` | Internet access at home | `no`, `yes` |
| `romantic` | Romantic relationship | `no`, `yes` |

The API enforces these ranges and categories. Values outside the training domain
are rejected with HTTP 422 rather than silently extrapolated. The frontend uses
the same allowed values through select controls and numeric constraints.

## 3. Preprocessing

Both training scripts use the same preprocessing design inside a scikit-learn
`Pipeline`:

1. **Numeric features:** median imputation, then standardization.
2. **Categorical features:** most-frequent imputation, then one-hot encoding
   with `handle_unknown="ignore"`.

There are no missing values in the current modeling tables, but the imputers
make the pipeline robust to missing inputs at inference time. The preprocessor
is fitted on training data only inside each cross-validation fold or on the
development set before the final fit. The saved pipeline includes the
preprocessor and estimator, so the API can receive raw feature values.

The expanded feature space has 56 columns: 13 numeric plus 43 one-hot
categorical columns. The final model keeps all 30 original features. The RFECV
diagnostic retained 50 of 56 expanded columns, but the reduced subset did not
show a clear CV improvement and was not used for the final model.

## 4. Phase 4 models and results

Phase 4 uses an 80/20 random split with `random_state=42`: 316 training rows
and 79 test rows. It compares five candidates with 5-fold shuffled KFold
cross-validation (`random_state=42`) and RMSE as the tuning score. Ridge alpha
and tree/boosting hyperparameters are tuned with grid search. The test set is
held out until the final evaluation.

| Model | Tuned | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Within 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | yes | 2.980 | 3.915 | 0.224 | 3.044 | 3.794 | 0.298 | 79.7% |
| Histogram Gradient Boosting | yes | 3.099 | 3.994 | 0.194 | 3.161 | 3.883 | 0.265 | 79.7% |
| Ridge | yes | 3.270 | 4.278 | 0.079 | 3.361 | 4.158 | 0.157 | 78.5% |
| Dummy (mean) | no | 3.403 | 4.563 | -0.035 | 3.646 | 4.550 | -0.010 | 75.9% |
| Linear Regression | no | 3.523 | 4.607 | -0.092 | 3.395 | 4.196 | 0.141 | 83.5% |

Selected phase 4 model: **Random Forest**, 500 trees, unlimited depth,
`max_features=0.5`, `min_samples_leaf=2`.

Phase 4 selected-model CV summary:

- MAE: 2.980 ± 0.350
- RMSE: 3.915 ± 0.369
- R²: 0.224 ± 0.102

Phase 4 held-out test results:

- MAE: 3.044
- RMSE: 3.794
- R²: 0.298
- Mean error: +0.147
- Within 5 grade points: 79.7% (63 of 79)
- Within 10 grade points: 98.7% (78 of 79)

Against the mean baseline, phase 4 reduced MAE by about 16.5% and RMSE by about
16.6%. The model explains about 30% of test-set variance; roughly 70% remains
unexplained. Linear regression had the highest within-5 rate (83.5%) but worse
RMSE/R² and a negative CV R². The full phase 4 report includes permutation
importance, native importance, error analysis, and limitations.

## 5. Phase 5 protocol and optimization

Phase 5 concatenates the processed train/test tables into 395 rows, splits them
into 316 development and 79 holdout rows with `random_state=2026`, and uses the
holdout only once for final evaluation. The protocol has five layers:

1. **Repeated CV:** 5-fold by 5 repeats (25 fits per model) on development data
   for Voting, Stacking, Random Forest, Extra Trees, Histogram Gradient
   Boosting, and Ridge.
2. **Nested CV:** 5 outer folds with a 20-candidate random search inside each
   outer training fold for the four final candidates. Nested CV is the selection
   evidence.
3. **Tuning:** 40 Optuna TPE trials per tree model and a 20-candidate randomized
   search for Ridge. Model fitting and CV use `random_state=42`.
4. **Feature selection:** RFECV with `step=2` on the expanded space, followed by
   a 3-repeat CV check.
5. **Conformal intervals:** absolute residuals from out-of-fold development
   predictions, with finite-sample correction `k = ceil((n + 1) * level)`.

### Optuna and tuning results

| Model | Tuned configuration | Best tuning CV RMSE |
|---|---|---:|
| Random Forest | 300 trees, depth 16, min leaf 2, min split 10, `max_features=1.0` | 3.8857 (trial 28) |
| Histogram Gradient Boosting | learning rate 0.01865, 500 iterations, 39 leaves, min leaf 8, L2 0.000204 | 3.9012 (trial 15) |
| Extra Trees | 600 trees, no depth limit, min leaf 1, min split 20, `max_features=0.7` | 4.0643 (trial 29) |
| Ridge | `alpha=100` from a 20-candidate randomized search | Not an Optuna trial; nested CV 4.1738 |

The Random Forest's nested-CV RMSE was 3.8916, only 0.006 above its best Optuna
trial. That difference is well within CV variability, so the nested estimate is
used for selection and reporting rather than the single best trial.

### Repeated CV and nested CV

Repeated CV (25 fits per model):

| Model | CV MAE | CV RMSE | CV R² | Fits |
|---|---:|---:|---:|---:|
| Voting | 3.0035 | 3.9334 | 0.2203 | 25 |
| Random Forest | 2.9897 | 3.9387 | 0.2151 | 25 |
| Stacking | 2.9998 | 3.9495 | 0.2122 | 25 |
| Histogram Gradient Boosting | 3.1249 | 4.0894 | 0.1449 | 25 |
| Extra Trees | 3.1652 | 4.1700 | 0.1299 | 25 |
| Ridge | 3.1884 | 4.1920 | 0.1215 | 25 |

Nested CV (5 outer folds):

| Model | Nested MAE | Nested RMSE | Nested R² | Outer folds |
|---|---:|---:|---:|---:|
| Random Forest | 2.9264 | 3.8916 | 0.2405 | 5 |
| Histogram Gradient Boosting | 3.0193 | 4.0336 | 0.1883 | 5 |
| Ridge | 3.1695 | 4.1738 | 0.1358 | 5 |
| Extra Trees | 3.1410 | 4.2049 | 0.1220 | 5 |

Random Forest wins the nested comparison. Voting and Stacking are close in
repeated CV but were not carried into the nested selection; they are descriptive
robustness checks. The gaps to the next candidates are modest relative to fold
variability, so the result should be read as "best of these candidates under
this protocol," not proof of universal superiority.

### RFECV / feature selection

RFECV retained 50 of 56 expanded features. Its 3-repeat CV result was:

- MAE: 2.9909 ± 0.2882
- RMSE: 3.9336 ± 0.3744
- R²: 0.2051 ± 0.1835

The final Random Forest's 25-fit repeated CV was RMSE 3.9387 ± 0.3593 and R²
0.2151 ± 0.1473. RFECV gave no clear CV improvement and added selection
instability, so the final model keeps all 30 original features (56 expanded
columns). The RFECV result is a diagnostic, not a head-to-head replacement for
the nested RF result.

## 6. Final model and holdout metrics

Final model: **Random Forest**, 300 trees, `max_depth=16`,
`min_samples_leaf=2`, `min_samples_split=10`, `max_features=1.0`.

Final holdout results on 79 rows:

| Metric | Value |
|---|---:|
| MAE | 3.1460 |
| RMSE | 4.0213 |
| R² | 0.2476 |
| Mean error (predicted - actual) | -0.0230 |
| Within 5 grade points | 81.01% (64 of 79) |
| Within 10 grade points | 97.47% (77 of 79) |

The mean error is essentially zero on average, but errors are large at the tails.
The holdout R² of 0.248 means the 30 features explain about a quarter of grade
variance; roughly three-quarters remains unexplained. The model shrinks toward
the mean and performs poorly at extremes: the two 95% interval misses are both
actual-0 students predicted at 12.671 and 12.249.

### Conformal uncertainty

Intervals use development out-of-fold absolute residuals and are evaluated on
the holdout:

| Nominal level | Empirical coverage | Average width | Threshold |
|---|---:|---:|---:|
| 80% | 79.75% (63 of 79) | 9.8265 | 4.9133 |
| 95% | 97.47% (77 of 79) | 16.7889 | 8.3945 |

The intervals are constant-width, centered on the point prediction, and can
extend outside 0-20. They are not probability statements about an individual
student. The 95% interval is the more defensible uncertainty statement, but its
two misses show that nominal coverage is not guaranteed under distribution shift
or extreme outcomes. Conformal coverage assumes exchangeability between
development residuals and incoming observations.

## 7. Interpretation

### SHAP global (development data)

Top features by mean absolute SHAP value:

| Feature | Mean absolute SHAP |
|---|---:|
| `absences` | 1.071 |
| `failures` | 0.870 |
| `Medu` | 0.427 |
| `goout` | 0.427 |
| `Mjob` | 0.260 |
| `age` | 0.189 |
| `sex` | 0.188 |
| `Fjob` | 0.149 |
| `studytime` | 0.145 |
| `Walc` | 0.134 |

Attendance and previous failures dominate, followed by parental education, social
engagement, parental job, age, sex, and study time. These are model-based
associations, not causal effects. Full results are in
`models/phase5/shap_global.csv`; per-holdout values are in `shap_local.csv`.

### SHAP local (worst holdout row)

The worst holdout row is index 45: actual 0, predicted 12.671, absolute error
12.671. Its largest positive contributions are `failures` (+1.044), `goout`
(+0.835), `Medu` (+0.620), `studytime` (+0.288), `sex` (+0.279), `Walc`
(+0.275), `age` (+0.188), and `guardian` (+0.184). Its largest negative
contributions are `absences` (-1.014), `schoolsup` (-0.410), `famrel` (-0.348),
`reason` (-0.189), `traveltime` (-0.130), and `health` (-0.097), with smaller
negative contributions from `famsup` (-0.070) and `famsize` (-0.030). The model
leaned on a high-failure/high-goout/high-Medu profile to predict a high grade
while the actual outcome was 0. This is a local, observational explanation; it
does not establish why the student earned 0.

### Partial dependence

PDP plots are in `models/phase5/pdp.png` for `failures`, `absences`,
`studytime`, and `goout`. Representative average predictions:

| Feature | Grid values | Average predictions |
|---|---|---|
| `failures` | 0, 1, 2, 3 | 10.95, 8.43, 7.86, 7.71 |
| `absences` | 0, 2.14, 4.28, 6.42, 8.56, 10.69, 12.83, 14.97, 17.11, 19.25 | 8.62, 11.49, 11.38, 11.44, 11.21, 11.10, 10.86, 10.72, 10.66, 10.68 |
| `studytime` | 1, 2, 3, 4 | 10.47, 10.43, 10.78, 10.94 |
| `goout` | 1, 2, 3, 4, 5 | 10.88, 11.00, 10.62, 9.91, 9.66 |

`failures` falls sharply from 10.95 at zero failures to about 7.7-7.9 at 2-3.
`goout` declines modestly from 10.88 at 1 to 9.66 at 5. `studytime` rises only
slightly, from 10.47 at 1 to 10.94 at 4. The `absences` PDP is non-monotonic: it
is lowest at zero absences (8.62), rises to about 11.4-11.5 for 2-6 absences,
then slowly declines to about 10.7 by 19. That low-end dip is a model/interaction
artifact rather than a clean causal dose-response; do not interpret it as "zero
absences is worse than some absences."

### Subgroups

The holdout subgroup table has 13 rows across sex, guardian, age group, prior
failures, high absences, and school support. Selected results:

| Subgroup | Group | n | MAE | RMSE | R² | Mean error | Within 5 | Within 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sex | F | 44 | 2.900 | 3.604 | 0.205 | 0.034 | 79.55% | 100.00% |
| sex | M | 35 | 3.456 | 4.491 | 0.279 | -0.094 | 82.86% | 94.29% |
| guardian | father | 15 | 3.193 | 4.384 | 0.428 | 0.690 | 93.33% | 93.33% |
| guardian | mother | 56 | 3.337 | 4.129 | 0.092 | -0.340 | 75.00% | 98.21% |
| guardian | other | 8 | 1.720 | 2.077 | 0.674 | 0.861 | 100.00% | 100.00% |
| age_group | 18_plus | 26 | 2.924 | 3.575 | 0.445 | -0.522 | 80.77% | 100.00% |
| age_group | under_18 | 53 | 3.255 | 4.223 | 0.132 | 0.222 | 81.13% | 96.23% |
| failures_zero | had_failures | 23 | 2.683 | 3.122 | 0.505 | 0.945 | 95.65% | 100.00% |
| failures_zero | zero_failures | 56 | 3.336 | 4.337 | -0.130 | -0.421 | 75.00% | 96.43% |
| absences_high | absences_ge_10 | 15 | 2.259 | 2.926 | 0.081 | -0.212 | 93.33% | 100.00% |
| absences_high | absences_lt_10 | 64 | 3.354 | 4.237 | 0.256 | 0.021 | 78.13% | 96.88% |
| schoolsup | no | 67 | 2.988 | 3.756 | 0.368 | -0.528 | 85.07% | 98.51% |
| schoolsup | yes | 12 | 4.027 | 5.262 | -1.275 | 2.798 | 58.33% | 91.67% |

The strongest holdout R² values are for students with prior failures (n=23,
R² 0.505), fathers as guardian (n=15, R² 0.428), and ages 18+ (n=26, R² 0.445),
but these groups are small. The weakest results are `schoolsup=yes` (n=12, MAE
4.027, R² -1.275, mean error +2.798), `zero_failures` (n=56, R² -0.130), and
`guardian=mother` (n=56, R² 0.092). Negative R² means the model is worse than
predicting that subgroup's mean; with 12-56 students, this can reflect a few
influential rows rather than a stable subgroup effect. Treat these results as
screening flags, not fairness conclusions. Full tables are in
`models/phase5/subgroup_metrics.csv`.

## 8. Model-card summary

- **Intended use:** screening and early-warning support for students who may
  benefit from additional attention, with human review.
- **Out-of-scope use:** high-stakes automatic decisions, causal claims, and
  generalization to other populations or subjects.
- **Input:** 30 raw features (13 numeric, 17 categorical) with the ranges and
  categories in the feature dictionary.
- **Output:** a predicted `G3` score, constant-width 80%/95% conformal intervals,
  the SHAP base value, top-five model drivers, model metadata, and a disclaimer.
- **Training data:** 316 development rows from the UCI mathematics dataset;
  `G1`/`G2` excluded.
- **Evaluation:** one 79-row holdout, repeated/nested CV on development data,
  conformal calibration on development out-of-fold residuals, and subgroup
  checks.
- **Performance:** holdout MAE 3.1460, RMSE 4.0213, R² 0.2476, 81.01% within 5
  points, 97.47% within 10; 95% interval coverage 97.47% with average width
  16.7889.
- **Limitations:** small sample, observational data, one subject/cohort, excluded
  prior grades, mean shrinkage and weak tail performance, unstable subgroup
  estimates, conformal exchangeability assumption, SHAP/PDP associations rather
  than causal effects, and a demonstration deployment without production
  security/monitoring.
- **Ethical considerations:** do not use the model to make automatic decisions
  about students. Audit subgroups with larger, pre-defined samples and
  uncertainty intervals before any operational or fairness claim. Collect
  additional legitimate data and monitor drift/calibration.

## 9. Artifacts and reproduction

Key phase 4 artifacts:

- `models/best_model.joblib` - fitted preprocessing + random-forest pipeline.
- `models/metrics.json` - selected metrics, baseline comparison, importance
  summary.
- `models/model_comparison.csv` - candidate comparison.
- `models/feature_importance.csv` - permutation importance for original features.
- `models/model_feature_importance.csv` - native importance for expanded features.
- `models/test_predictions.csv` - test actuals, predictions, residuals, errors.

Key phase 5 artifacts:

- `models/phase5/final_model.joblib` - final fitted pipeline.
- `models/phase5/phase5_metrics.json` - protocol, tuning, CV tables, selection,
  holdout metrics, conformal results, and SHAP summary.
- `models/phase5/holdout_predictions.csv` - holdout actuals, predictions,
  residuals, and intervals.
- `models/phase5/shap_global.csv`, `shap_local.csv`, and PNG plots.
- `models/phase5/pdp.png`.
- `models/phase5/subgroup_metrics.csv`.
- `models/phase5/model_comparison_nested_cv.csv`,
  `model_comparison_repeated_cv.csv`, `final_model_selection.csv`,
  `feature_selection_summary.csv`, `feature_selection_repeated_cv.csv`,
  `tuned_params.json`, and Optuna trial CSVs.
- `models/phase5/nested_cv_*.csv` - nested-CV fold-level results.

Reproduce with:

```powershell
python -m src.train_models
python -m src.phase5
```

Use `python -m src.phase5 --retune` to discard cached tuning and rerun the
expensive Optuna/nested steps. The scripts read `data/processed/` and write the
artifacts listed above. The notebooks reload and verify the saved artifacts;
the scripts are the source of truth.