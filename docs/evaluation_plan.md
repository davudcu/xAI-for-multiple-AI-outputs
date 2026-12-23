# Evaluation plan

Written before any project model results were available. `src/evaluate_oof.py` implements it. Changes made after seeing results should be listed at the end.

## Data

Each stay is scored once, by the model that did not see that patient. `data/oof_predictions.csv` has 1,403 rows and these columns:

`patientunitstayid, uniquepid, fold_id, y_hosp_mortality_true, y_hosp_mortality_pred_proba, y_prolonged_icu_stay_true, y_prolonged_icu_stay_pred_proba, y_icu_los_days_true, y_icu_los_days_pred`

LOS predictions must be in **days**. The script stops if stays, folds or true values do not match the repository.

## Metrics

| Output | Primary | Also reported |
|---|---|---|
| Hospital mortality (8.7% positive) | AUROC | AUPRC, Brier |
| Prolonged ICU stay (33.1% positive) | AUROC | F1, balanced accuracy, Brier |
| ICU LOS | MAE | RMSE, R² |

- Metrics are computed on all OOF predictions pooled, with the mean and SD across folds alongside.
- 95% intervals come from resampling **patients**, not stays. They do not include the variation from retraining models.
- F1 and balanced accuracy are reported at 0.5 and at a cross-fitted threshold (chosen on the other four folds to maximise balanced accuracy).
- AUPRC is read against 0.087, the mortality rate, and not against 0.5.

## LOS target: train on log1p, evaluate in days

Train on `log1p(LOS)`, convert back with `expm1`, and compute every metric in days. LOS is strongly skewed (skew 5.1 raw, 1.5 after log1p). `src/los_target_check.py` compares the two on the project folds:

| Model | Target | MAE | RMSE | R² | Mean error (days) |
|---|---|---|---|---|---|
| Training median | – | 1.886 | 4.217 | -0.102 | -1.28 |
| Ridge | raw | 2.076 | 3.839 | 0.087 | 0.01 |
| Ridge | log1p | **1.844** | 3.884 | 0.065 | -0.64 |
| Random forest | raw | 2.096 | 3.871 | 0.072 | 0.10 |
| Random forest | log1p | **1.842** | 3.890 | 0.063 | -0.63 |
| Gradient boosting | raw | 2.085 | 3.903 | 0.056 | 0.01 |
| Gradient boosting | log1p | **1.840** | 3.887 | 0.064 | -0.64 |

Raw-target models have a worse MAE than always predicting the median. The cost of log1p is underestimating the average stay by about 0.6 days, mostly on long stays, so error by LOS band is always reported. If the project later needs unbiased *average* LOS, such as for bed planning, this choice should be revisited.

## Baseline comparison

The baseline predicts a constant learned from the other folds: the event rate for the two probabilities, the median for LOS MAE, and the mean for RMSE and R².

Skill = 1 − (model loss / baseline loss), using Brier for the probabilities and MAE for LOS. Zero means no better than the baseline.

- **Mortality and prolonged stay** beat the baseline if the 95% interval of skill is above 0 *and* that of AUROC is above 0.5.
- **LOS** beats the baseline if the 95% interval of skill is above 0.

## Overall summary

Report the three skills side by side first. The single overall score is

`0.5 × mortality + 0.25 × prolonged stay + 0.25 × LOS`

Prolonged stay is simply LOS above 3 days, so equal weights would count length of stay twice. The model is called better than baseline overall only if **all three** outputs pass, so a strong output cannot hide a weak one.

## Conflict cases

### Definition

An input **helps** an output if predictions get worse when the model is refitted without it. For input *j*, output *k* and stay *i*:

`effect = (loss without j − loss with j) / mean baseline loss of k`

Positive means the input helps and negative means it hurts. Dividing by the baseline loss puts the outputs on one scale.

An input is a **conflict case** when all of these hold:

1. Its mean effects on mortality and on the stay family have opposite signs.
2. Both effects are at least 0.005, which is 0.5% of the baseline loss.
3. The conflict p-value is below 0.025 after Benjamini-Hochberg correction across inputs. This p-value is the larger of the two one-sided p-values, so both sides must be supported.
4. LOS and prolonged stay do not themselves significantly disagree.

In simulation (1,000 patients, input with no effect on stay), the 0.025 cutoff gave 2.2% false conflicts, against 8.3% at 0.10. It still found 91% of true effects of 0.015.

### Correlated outputs

- LOS and prolonged stay are the same quantity (Spearman 0.82), so they are averaged into one **stay family**. Helping one and hurting the other is reported as a model inconsistency, not a conflict.
- Mortality is only weakly related to stay (Spearman 0.13 to 0.14), so opposite effects there are meaningful.
- Whole patients are resampled with all outputs together, so shared errors carry into the test.

### What each file can show

| Evidence | Needs | Status of a finding |
|---|---|---|
| Input conflict (definition above) | `data/oof_ablation.csv` | Conflict case |
| Input range with skill on one family and negative skill on the other | `data/oof_predictions.csv` | Candidate only |
| Single stays: good on one family and poor on the other, or a prolonged-stay probability that contradicts predicted LOS | `data/oof_predictions.csv` | Example to read by hand |

**OOF predictions alone cannot show which input caused a conflict.** That needs `data/oof_ablation.csv`: the same columns plus `ablated_input`, with one full set of 1,403 predictions per removed input, using the same folds and settings. Remove related columns together (all `heart_rate_*`, and so on), which gives 17 input groups.

The single-stay lists use the top and bottom 10%, so they are never empty. About 28 stays would appear by chance if the errors were unrelated, so the count is not evidence of conflict.

## Error analysis

Calibration by decile, LOS error by band (1–2, 2–3, 3–7 and over 7 days), skill by input range, and the single-stay lists. Input ranges need at least 50 stays, 10 deaths and 10 prolonged stays.

## Changes after seeing results

- No rule, metric or threshold was changed.
- One exploratory check was added: whether prolonged stay is over-predicted more for high-risk patients who die (`src/followup_checks.py`). It is reported as exploratory in `docs/section1_results.md`.
- `src/followup_checks.py` also reproduces the simulation quoted above.
