# Student Performance Analytics

## Phase 5 Model Evaluation, Interpretation, and Optimization Report

Phase 5 | December 18, 2026

### 1. Objective

Evaluate the final regression model on a held-out cohort, quantify predictive uncertainty with conformal intervals, explain predictions with SHAP and partial dependence, check subgroup behavior, and document the optimization and feature-selection evidence. The intended use is screening and early-warning support, not an automatic high-stakes decision.

The final model is a Random Forest trained on the 316 development rows and evaluated once on the 79 holdout rows. The target is `G3` (0–20). The feature set is the phase 2 set of 30 features; `G1` and `G2` remain excluded.

### 2. Data and Evaluation Protocol

- **Source:** UCI Student Performance dataset, mathematics track (`data/raw/student-mat.csv`).
- **Records:** 395 students; 33 raw columns.
- **Modeling features:** 30 (17 categorical, 13 numeric), prepared in phase 2.
- **Target:** `G3`.
- **Missing values:** 0 in the modeling features.
- **Dev/holdout split:** 316 development rows and 79 holdout rows, `random_state=2026`. The holdout was not used for tuning, feature selection, or model selection; it was used once for the final evaluation and interval calibration check.

The evaluation protocol has five layers:

1. **Repeated CV:** 5-fold × 5 repeats (25 fits per model) on the development set for a stable descriptive comparison of six candidates, including Voting and Stacking ensembles.
2. **Nested CV:** 5 outer folds, with a 20-candidate random search inside each outer training fold for the four final candidates (Random Forest, Extra Trees, Histogram Gradient Boosting, Ridge). The nested estimate is the selection evidence.
3. **Tuning:** 40 Optuna TPE trials per tree model on the development set. Ridge uses a 20-candidate randomized search. `random_state=42` for model fitting and CV.
4. **Feature selection:** RFECV is a diagnostic on the development set (5-fold RFECV with `step=2`), followed by a 3-repeat CV check.
5. **Conformal intervals:** absolute residuals from out-of-fold predictions on the development set, with the finite-sample correction `k = ceil((n + 1) * level)`. The final model is refit on the development set before holdout intervals are produced.

Reported metrics are MAE, RMSE, R², mean error (predicted − actual), and the percentage of predictions within 5 or 10 grade points. All preprocessing is fitted inside each model pipeline on training data only, so the dev/holdout split and the nested CV do not leak target information.

### 3. Optimization and Feature Selection

Optuna found a strong Random Forest configuration (best trial CV RMSE **3.8857**, trial 28), followed by Histogram Gradient Boosting (**3.9012**, trial 15) and Extra Trees (**4.0643**, trial 29). The selected Random Forest uses 300 trees, `max_depth=16`, `min_samples_leaf=2`, `min_samples_split=10`, and `max_features=1.0`. Its nested-CV estimate is **3.8916**, only 0.006 above the best Optuna trial; that difference is well within CV variability. The nested estimate, not the single best trial, is used for selection and reporting.

| Model | Tuned configuration | Best tuning CV RMSE |
|---|---|---:|
| Random Forest | 300 trees, depth 16, min leaf 2, min split 10, `max_features=1.0` | 3.8857 (trial 28) |
| Histogram Gradient Boosting | learning rate 0.01865, 500 iterations, 39 leaves, min leaf 8, L2 0.000204 | 3.9012 (trial 15) |
| Extra Trees | 600 trees, no depth limit, min leaf 1, min split 20, `max_features=0.7` | 4.0643 (trial 29) |
| Ridge | `alpha=100` from a 20-candidate randomized search | Not an Optuna trial; nested CV 4.1738 |

RFECV is a diagnostic, not the final selector. On the expanded feature space it retained **50 of 56** columns. Its 3-repeat CV result was MAE **2.9909 ± 0.2882**, RMSE **3.9336 ± 0.3744**, and R² **0.2051 ± 0.1835** across 15 fits. The final Random Forest’s 25-fit repeated CV was RMSE **3.9387 ± 0.3593** and R² **0.2151 ± 0.1473**, so RFECV gave no clear CV improvement and added selection instability. The final model therefore keeps all 30 original features (56 expanded columns) rather than the 50-column subset. The RFECV estimate is also from a different repeat count and protocol than the nested estimate, so it should be read as a diagnostic rather than a head-to-head replacement for the nested RF result.

### 4. Model Comparison and Final Selection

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

Final selection (lowest nested RMSE):

| Model | Selection RMSE | Source |
|---|---:|---|
| Random Forest | 3.8916 | nested_cv |
| Histogram Gradient Boosting | 4.0336 | nested_cv |
| Ridge | 4.1738 | nested_cv |
| Extra Trees | 4.2049 | nested_cv |

Random Forest wins the nested comparison. Voting and Stacking are close in repeated CV but were not carried into the nested selection; their inclusion is a descriptive robustness check. The nested gaps between Random Forest and Histogram Gradient Boosting (0.142 RMSE) and between Random Forest and Ridge (0.282) are modest relative to fold variability, so the result is best read as “the best of these candidates under this protocol,” not as proof of universal superiority.

### 5. Final Holdout Evaluation and Conformal Uncertainty

The final Random Forest, trained on the 316 development rows, achieves:

| Metric | Value |
|---|---:|
| MAE | 3.1460 |
| RMSE | 4.0213 |
| R² | 0.2476 |
| Mean error (predicted − actual) | −0.0230 |
| Within 5 grade points | 81.01% (64 of 79) |
| Within 10 grade points | 97.47% (77 of 79) |

The mean error is essentially zero on average, but the errors are large at the tails. The holdout R² of 0.248 means the 30 features explain about a quarter of grade variance; roughly three-quarters remains unexplained.

Conformal intervals use development out-of-fold residuals and are evaluated on the holdout:

| Nominal level | Empirical coverage | Average width | Threshold |
|---|---:|---:|---:|
| 80% | 79.75% (63 of 79) | 9.8265 | 4.9133 |
| 95% | 97.47% (77 of 79) | 16.7889 | 8.3945 |

The 80% interval misses 16 holdout rows; the 95% interval misses 2, both students with an actual grade of 0, predicted at 12.671 and 12.249. The intervals are wide because grade prediction from these 30 features remains noisy. The 80% average width of 9.83 grade points and the 95% width of 16.79 are useful reminders that a point estimate alone is not enough for individual decisions. The 95% interval is the more defensible uncertainty statement, but its two misses show that conformal coverage is not guaranteed under distribution shift or extreme outcomes.

### 6. Interpretation

**SHAP global (development data).** The top features by mean absolute SHAP value are:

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

Attendance and previous failures dominate, followed by parental education, social engagement, parental job, age, sex, and study time. These are association-based contributions from a fitted tree ensemble, not causal effects. The full ordering and all 30 original features are in `models/phase5/shap_global.csv`; per-holdout SHAP values are in `shap_local.csv`.

**SHAP local (worst holdout row).** The worst holdout row is index 45: actual 0, predicted 12.671, absolute error 12.671. Its largest positive contributions are `failures` (+1.044), `goout` (+0.835), `Medu` (+0.620), `studytime` (+0.288), `sex` (+0.279), `Walc` (+0.275), `age` (+0.188), and `guardian` (+0.184). Its largest negative contributions are `absences` (−1.014), `schoolsup` (−0.410), `famrel` (−0.348), `reason` (−0.189), `traveltime` (−0.130), and `health` (−0.097), with smaller negative contributions from `famsup` (−0.070) and `famsize` (−0.030). The model leaned on a high-failure/high-goout/high-Medu profile to predict a high grade, while the actual outcome was 0. This is a local, observational explanation; it does not establish why the student earned 0.

**Partial dependence (development data).** The PDP plots are in `models/phase5/pdp.png` for `failures`, `absences`, `studytime`, and `goout`. Representative average predictions are:

| Feature | Grid values | Average predictions |
|---|---|---|
| `failures` | 0, 1, 2, 3 | 10.95, 8.43, 7.86, 7.71 |
| `absences` | 0, 2.14, 4.28, 6.42, 8.56, 10.69, 12.83, 14.97, 17.11, 19.25 | 8.62, 11.49, 11.38, 11.44, 11.21, 11.10, 10.86, 10.72, 10.66, 10.68 |
| `studytime` | 1, 2, 3, 4 | 10.47, 10.43, 10.78, 10.94 |
| `goout` | 1, 2, 3, 4, 5 | 10.88, 11.00, 10.62, 9.91, 9.66 |

`failures` falls sharply from 10.95 at zero failures to about 7.7–7.9 at 2–3. `goout` declines modestly from 10.88 at 1 to 9.66 at 5. `studytime` rises only slightly, from 10.47 at 1 to 10.94 at 4. The `absences` PDP is non-monotonic: it is lowest at zero absences (8.62), rises to about 11.4–11.5 for 2–6 absences, then slowly declines to about 10.7 by 19. That low-end dip is a model/interaction artifact rather than a clean causal dose-response; it should not be interpreted as “zero absences is worse than some absences.”

**Subgroups.** The holdout subgroup table has 13 rows across sex, guardian, age group, prior failures, high absences, and school support. Selected results:

| Subgroup | Group | n | MAE | RMSE | R² | Mean error | Within 5 | Within 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sex | F | 44 | 2.900 | 3.604 | 0.205 | 0.034 | 79.55% | 100.00% |
| sex | M | 35 | 3.456 | 4.491 | 0.279 | −0.094 | 82.86% | 94.29% |
| guardian | father | 15 | 3.193 | 4.384 | 0.428 | 0.690 | 93.33% | 93.33% |
| guardian | mother | 56 | 3.337 | 4.129 | 0.092 | −0.340 | 75.00% | 98.21% |
| guardian | other | 8 | 1.720 | 2.077 | 0.674 | 0.861 | 100.00% | 100.00% |
| age_group | 18_plus | 26 | 2.924 | 3.575 | 0.445 | −0.522 | 80.77% | 100.00% |
| age_group | under_18 | 53 | 3.255 | 4.223 | 0.132 | 0.222 | 81.13% | 96.23% |
| failures_zero | had_failures | 23 | 2.683 | 3.122 | 0.505 | 0.945 | 95.65% | 100.00% |
| failures_zero | zero_failures | 56 | 3.336 | 4.337 | −0.130 | −0.421 | 75.00% | 96.43% |
| absences_high | absences_ge_10 | 15 | 2.259 | 2.926 | 0.081 | −0.212 | 93.33% | 100.00% |
| absences_high | absences_lt_10 | 64 | 3.354 | 4.237 | 0.256 | 0.021 | 78.13% | 96.88% |
| schoolsup | no | 67 | 2.988 | 3.756 | 0.368 | −0.528 | 85.07% | 98.51% |
| schoolsup | yes | 12 | 4.027 | 5.262 | −1.275 | 2.798 | 58.33% | 91.67% |

The strongest holdout R² values are for students with prior failures (n=23, R² 0.505), fathers as guardian (n=15, R² 0.428), and ages 18+ (n=26, R² 0.445), but these groups are small. The weakest results are `schoolsup=yes` (n=12, MAE 4.027, R² −1.275, mean error +2.798), `zero_failures` (n=56, R² −0.130), and `guardian=mother` (n=56, R² 0.092). Negative R² means the model is worse than predicting that subgroup’s mean; with 12–56 students, this can reflect a few influential rows rather than a stable subgroup effect. The `schoolsup=yes` and `zero_failures` results should trigger review, not a conclusion of fairness or unfairness. The full dev OOF and holdout tables are in `models/phase5/subgroup_metrics.csv`.

### 7. Limitations

- The dataset contains only 395 mathematics records, and the holdout has 79 rows. Metrics are volatile, and a different split or a different sample could change the ranking or R² substantially.
- `G1` and `G2` are excluded. If they are available at prediction time, a separate model using them would likely be much stronger; if they are not, excluding them is the correct design.
- The data are observational and come from one subject/cohort. Associations are not causal effects, and results should not be generalized automatically to other schools, subjects, or years.
- Several features are self-reported or parent-reported and may contain measurement error.
- The final holdout was used once, but the tuning, feature selection, and model selection used the development set. Nested CV reduces selection optimism, yet a single 316/79 split remains one realization.
- SHAP and PDP describe associations for this fitted model on this data. PDP values are average over the development sample and can hide interactions; the non-monotonic `absences` curve is an example. SHAP values are model-based explanations, not causal effects.
- Conformal intervals assume exchangeability between development residuals and holdout observations. Extreme outcomes, distribution shift, or a different cohort can invalidate the nominal coverage. The two 95% misses are both actual-0 cases.
- Random-forest predictions shrink toward the mean and perform poorly at the extremes. The model is not suitable for high-stakes individual decisions without human review, uncertainty estimates, and monitoring.
- Subgroup estimates are unstable. Several groups have fewer than 30 students, and negative R² can arise from a single influential row. A fairness or equity claim would need larger, pre-specified subgroups and uncertainty intervals.
- The phase 5 artifacts include `shap` and `optuna`; `requirements.txt` now lists both. The environment used is Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2, shap 0.54.1, optuna 5.1.0, and joblib 1.6.0.

### 8. Next Steps

1. Collect more data or additional legitimate features, especially prior grades when their availability at prediction time is documented, and re-run the full protocol on a fresh holdout.
2. Test monotone constraints or a constrained model for attendance and prior failures if the operational question is directional.
3. Replace the point estimate with a calibrated probabilistic or quantile forecast, and evaluate interval coverage under distribution shift.
4. Audit subgroups with larger samples, pre-specified definitions, and confidence intervals; treat the current subgroup results as screening flags, not conclusions.
5. Review the two actual-0 holdout cases and other large-error records as domain outliers; consider a tail-aware model or a human-review workflow for very low predicted grades.
6. Use the model as a screening aid with human oversight, monitor drift and calibration, and re-fit or retire the model when the cohort or feature distribution changes.

### 9. Reproducibility

Run the full pipeline from the repository root:

```powershell
python -m src.phase5
```

Use `--retune` to discard the cached Optuna/Ridge parameters and rerun tuning. The script reuses cached repeated-CV, nested-CV, and tuning results when present, which keeps iteration fast while preserving the same artifacts.

Run and execute the narrative notebook:

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/04-phase5-evaluation-interpretation-optimization.ipynb
```

Key artifacts in `models/phase5/`:

- `phase5_metrics.json` — protocol, tuned parameters, CV tables, final selection, holdout metrics, conformal results, and SHAP summary.
- `final_model.joblib` — the fitted development Random Forest pipeline.
- `holdout_predictions.csv` — holdout actuals, predictions, residuals, and 80%/95% intervals.
- `shap_global.csv`, `shap_local.csv`, `shap_bar.png`, `shap_beeswarm.png`, `shap_local_waterfall.png` — interpretation outputs.
- `pdp.png` — partial-dependence plots for `failures`, `absences`, `studytime`, and `goout`.
- `subgroup_metrics.csv` — dev OOF and holdout subgroup metrics.
- `model_comparison_repeated_cv.csv`, `model_comparison_nested_cv.csv`, `final_model_selection.csv`, `feature_selection_summary.csv`, `feature_selection_repeated_cv.csv`, `tuned_params.json`, and the Optuna trial CSVs — optimization and selection evidence.

The notebook is a review/verification artifact; `src/phase5.py` remains the single source of truth for the full pipeline. The notebook re-loads the final model, reconstructs the 316/79 split with seed 2026, and verifies that predictions and recomputed metrics match the saved artifacts.

### 10. Conclusion

The tuned Random Forest is the best of the evaluated candidates under the nested protocol, with a nested RMSE of 3.8916 and holdout RMSE 4.0213, MAE 3.1460, R² 0.2476, 81.0% of predictions within 5 grade points, and 97.5% within 10. Attendance and prior failures are the strongest associations, followed by parental education, social engagement, and parental job. The local worst row and the two actual-0 holdout misses show that the model’s upper tail is too optimistic for some extreme outcomes, and the conformal intervals are wide enough to matter for individual decisions. RFECV did not improve the final model, so the simpler full-feature Random Forest is preferred. The model is a useful screening aid, but its modest explanatory power, small sample, weak tail performance, and subgroup instability mean it should not be used as a standalone decision-maker.