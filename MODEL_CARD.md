# Model card: Section 1 multi-output baseline models

## Purpose

I built these models for a university project on explaining multi-output models. They are not for clinical use.

## Data

- eICU Collaborative Research Database demo v2.0.1, prepared as `data/cohort.csv`.
- 1,403 ICU stays from 1,242 patients: first ICU stay of a hospital admission, at least 24 hours long, known hospital outcome.
- 273 stays belong to patients with more than one stay in the cohort.

## Inputs

33 features, listed in `FEATURE_COLUMNS` in `src/preprocessing.py`: age, BMI, surgery, admission group, vital sign summaries (heart rate, respiratory rate, SpO2, systolic blood pressure, temperature), GCS, creatinine, sodium, glucose, and flags for lactate measurement, mechanical ventilation, vasopressors and dialysis.

Dropped: `urine_output` and `temperature_trend` (as in the data analysis notebook), all ID columns and all outputs.

Preprocessing is fitted on the training folds only: median imputation with missing-value indicators and standardisation for numeric inputs, one-hot encoding for admission group.

## Outputs and models

| Output | Unit | Model |
|---|---|---|
| `y_hosp_mortality` | probability | logistic regression, L2, alpha 10 (C = 0.1) |
| `y_prolonged_icu_stay` | probability | logistic regression, L2, alpha 10 (C = 0.1) |
| `y_icu_los_days` | days | ridge, alpha 100, trained on log1p, converted back with expm1, clipped at 0 |

No class weighting and no hyperparameter tuning. Seed 42.

## Validation

5-fold cross-validation with the fixed folds in `data/folds.csv` (StratifiedGroupKFold on mortality, grouped by `uniquepid`, seed 42).

## Results (all out-of-fold predictions pooled)

| Output | Metric | Baseline | Model |
|---|---|---|---|
| Mortality | AUROC | 0.500 | 0.812 |
| Mortality | AUPRC | 0.087 | 0.307 |
| Mortality | Brier | 0.079 | 0.070 |
| Prolonged stay | AUROC | 0.500 | 0.667 |
| Prolonged stay | Brier | 0.222 | 0.207 |
| Prolonged stay | F1 at 0.5 | 0.498 | 0.399 |
| Prolonged stay | Balanced accuracy at 0.5 | 0.500 | 0.596 |
| LOS | MAE (days) | 1.886 | 1.844 |
| LOS | RMSE (days) | 4.018 | 3.884 |
| LOS | R2 | 0.000 | 0.065 |

The baseline is a constant learned from the other folds: event rate for probabilities, median for MAE, mean for RMSE and R2. The F1 baseline predicts every stay as prolonged. Per-fold values are in `data/baseline_results.csv`.

## Known limits

- Small data: 122 deaths, so fold-to-fold results are noisy.
- LOS is barely better than the median and is strongly underestimated for stays over 7 days.
- LOS and prolonged stay measure nearly the same thing.
- It has not been verified that the treatment flags, vitals, labs and GCS only use the first 24 hours. If they do not, the results are optimistic.
- Hospitals are shared across folds, so results do not describe new hospitals.
- Some missing-value indicators are identical, so explanations should group related inputs.
- The log1p target was chosen by comparing options on these same folds.
