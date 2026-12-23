# Section 1 results

**In short:** the models beat a simple baseline for mortality and prolonged stay, but not for length of stay (LOS). No input met our definition of a conflict case. Many effects are too uncertain to rule conflicts out.

Based on 1,403 out-of-fold predictions (122 deaths, 465 prolonged stays), scored with the rules in `docs/evaluation_plan.md`. Brackets show 95% intervals.

## How good are the predictions?

| Output | Metric | Baseline | Model |
|---|---|---|---|
| Mortality | **AUROC** | 0.500 | 0.812 (0.770 to 0.849) |
| | AUPRC | 0.087 | 0.307 (0.237 to 0.403) |
| | Brier | 0.079 | 0.070 (0.060 to 0.081) |
| Prolonged stay | **AUROC** | 0.500 | 0.667 (0.635 to 0.694) |
| | F1 at 0.5 | 0.498 | 0.399 (0.351 to 0.445) |
| | F1, cross-fitted threshold | 0.498 | 0.511 (0.474 to 0.546) |
| | Balanced accuracy at 0.5 | 0.500 | 0.596 (0.571 to 0.620) |
| | Balanced accuracy, cross-fitted threshold | 0.500 | 0.623 (0.596 to 0.649) |
| | Brier | 0.222 | 0.207 (0.196 to 0.218) |
| LOS | **MAE** (days) | 1.886 | 1.844 (1.674 to 2.034) |
| | RMSE (days) | 4.018 | 3.884 (3.220 to 4.573) |
| | R² | 0.000 | 0.065 (0.035 to 0.098) |

Skill is the share of baseline loss removed (0 = no better than the baseline):

| Output | Skill | Beats baseline? |
|---|---|---|
| Mortality | 0.114 (0.037 to 0.183) | Yes |
| Prolonged stay | 0.068 (0.027 to 0.107) | Yes |
| LOS | 0.022 (-0.007 to 0.049) | **No** |
| Overall | 0.079 (0.038 to 0.118) | **No**, because all three must pass |

## Where do the models go wrong?

- **Long stays are missed.** For the 116 stays over 7 days, LOS is underestimated by 9.8 days on average. These 8% of stays make up 44% of the total LOS error.
- **Short stays are overestimated**, by 1.0 day on average for stays of 1 to 2 days.
- **The highest risks are somewhat too high.** In the top tenth, predicted mortality is 42% and observed is 36%. For prolonged stay it is 71% against 61%.
- **Mortality ranking is useful but incomplete.** The 140 stays with the highest predicted risk contain 50 of the 122 deaths.
- **F1 for prolonged stay is weak at the 0.5 threshold**, lower than labelling every stay as prolonged. The threshold matters as much as the model here.

## Conflict cases

### Inputs: none confirmed

Each of the 17 input groups was removed and the models refitted. Positive means the input helps, negative means it hurts, as a share of baseline loss.

| Input | Effect on mortality | Effect on stay (LOS and prolonged stay) |
|---|---|---|
| heart_rate | +0.022 (-0.005 to +0.050) | +0.002 (-0.007 to +0.011) |
| systolic_bp | +0.013 (-0.001 to +0.028) | -0.000 (-0.005 to +0.004) |
| gcs | +0.012 (-0.018 to +0.040) | +0.009 (+0.000 to +0.018) |
| age | +0.010 (-0.023 to +0.040) | +0.006 (-0.002 to +0.014) |
| vasopressors | +0.010 (-0.011 to +0.030) | +0.004 (-0.002 to +0.010) |
| temperature | +0.005 (-0.011 to +0.023) | +0.001 (-0.005 to +0.008) |
| mechanical_ventilation | +0.001 (-0.010 to +0.012) | +0.006 (-0.001 to +0.014) |
| creatinine | -0.000 (-0.004 to +0.003) | -0.000 (-0.001 to +0.001) |
| dialysis | -0.001 (-0.004 to +0.002) | -0.001 (-0.002 to +0.000) |
| bmi | -0.001 (-0.008 to +0.005) | -0.002 (-0.004 to +0.001) |
| lactate_measured | -0.002 (-0.008 to +0.003) | -0.001 (-0.002 to +0.000) |
| glucose | -0.003 (-0.006 to +0.001) | -0.003 (-0.005 to -0.001) |
| surgery | -0.003 (-0.017 to +0.009) | -0.001 (-0.004 to +0.003) |
| sodium | -0.004 (-0.015 to +0.007) | -0.001 (-0.003 to +0.002) |
| admission_group | -0.005 (-0.011 to +0.002) | -0.002 (-0.006 to +0.001) |
| respiratory_rate | -0.010 (-0.030 to +0.010) | -0.009 (-0.021 to -0.000) |
| spo2 | -0.018 (-0.030 to -0.008) | -0.003 (-0.009 to +0.002) |

- Only **systolic blood pressure** has opposite signs, and its effect on stay is practically zero. It is not a conflict.
- Inputs mostly help both outputs or add noise to both. SpO2 made mortality predictions worse, but it did not help stay either. This was not a planned test, so treat it as a lead.
- **No evidence of conflict is not evidence of no conflict.** For heart rate, GCS and age, effects on mortality smaller than about 0.03 could easily be missed.
- None of the 94 input ranges screened was a conflict candidate.
- This only covers these linear models. Other model types could use the inputs differently.

### Single stays: examples of mismatch

These are the stays where predictions were among the best 10% for one output and the worst 10% for the other. The lists are never empty by design, so they illustrate the problem and do not prove a conflict. There are 72 such stays: 30 good on mortality but poor on stay, and 42 the other way round.

**Good on mortality, poor on stay.** The model correctly saw high risk, and the patient died in hospital, but the ICU stay was short.

| Stay | Died | Predicted risk | LOS (days) | Predicted LOS | Admission |
|---|---|---|---|---|---|
| 3233306 | Yes | 0.83 | 2.4 | 5.7 | respiratory |
| 3142795 | Yes | 0.60 | 1.6 | 6.4 | sepsis |
| 1587217 | Yes | 0.53 | 1.5 | 5.4 | neuro |
| 1073098 | Yes | 0.71 | 1.5 | 5.4 | sepsis |
| 1732397 | Yes | 0.37 | 1.2 | 6.1 | cardiac |

**Poor on mortality, good on stay.** The model expected a high risk of death, but the patient survived after a long stay.

| Stay | Died | Predicted risk | LOS (days) | Predicted LOS | Admission |
|---|---|---|---|---|---|
| 249328 | No | 0.75 | 14.0 | 6.3 | other |
| 2450383 | No | 0.69 | 7.8 | 6.2 | respiratory |
| 1546668 | No | 0.72 | 4.6 | 4.8 | sepsis |
| 788008 | No | 0.63 | 7.6 | 5.7 | respiratory |
| 1090039 | No | 0.69 | 20.9 | 4.3 | cardiac |

A further 6 stays have a predicted LOS above 3.5 days but a prolonged-stay probability below 0.4. That is a disagreement between two separately trained models, not a conflict.

### A possible explanation, not confirmed

The models treat "very sick" as both "likely to die" and "long stay": the predictions for mortality and LOS correlate at 0.70, while the true values correlate at only 0.13. But very sick patients may die early, which ends the stay. The data only records death in hospital, not when or where it happened, so this cannot be checked directly.

We checked this on all high-risk stays (predicted mortality of at least 0.2), after seeing the examples above. Prolonged stay was over-predicted more for deaths (66% predicted, 49% observed) than for survivors (58% and 55%), but the difference of 0.13 is uncertain (-0.05 to 0.31). It is worth testing in more data, and is not a finding yet.

## Reproducibility

Checked in a fresh clone on Windows with Python 3.14 and the pinned packages.

| Step | Result |
|---|---|
| Install, regenerate folds, run tests | Pass (32 tests) |
| `train.py` | Same predictions, to within 1e-11 |
| `evaluate_oof.py` | Same tables, to within 1e-12 |
| Creating `cohort.csv` from the notebook | **Fails**: it looks for the data in the wrong folder, and `matplotlib` and `seaborn` are not in `requirements.txt` |

Rerunning `train.py` makes Git show the data files as changed, although only the last decimals differ. Rounding when saving would fix that.

## Limits

- **It is still not confirmed that the inputs cover only the first 24 hours.** If treatment flags cover the whole stay, the results are too optimistic. This is the most important open question.
- Hospitals are shared across folds, so the results do not describe new hospitals.
- Intervals do not include the variation from retraining the models.
- log1p for LOS was chosen on these same folds, though the difference between options was much larger than the gain over the baseline.

## Reproduce

    python src/train.py
    python src/evaluate_oof.py --ablation data/oof_ablation.csv
    python src/followup_checks.py
