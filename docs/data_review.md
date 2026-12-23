# Review of preprocessing, folds and README (PR 1)

**Verdict:** the folds are correct and preprocessing does not leak across folds. Two things should be settled before modelling: how features are selected (finding 1) and when the treatment inputs were recorded (finding 2).

## What was checked

| Check | Result |
|---|---|
| `cohort.csv` rebuilt from `patient_profiles.csv` with the notebook's three filters | Same 1,403 stays, same values |
| `folds.csv` covers every cohort stay once, with matching `uniquepid` | Pass |
| No patient appears in more than one fold (1,242 patients, 112 with several stays) | Pass |
| `make_folds.py` regenerates the committed `folds.csv` | Same content |
| Imputer, scaler and encoder are fitted inside the pipeline | Pass, if the pipeline is fitted on training folds only |
| IDs and the three outputs are excluded from the features | Pass on `cohort.csv` as it is |
| Transformed feature count is the same in every fold | Pass (69) |

| Fold | Stays | Deaths | Prolonged stay | Mean LOS (days) | Median LOS (days) |
|---|---|---|---|---|---|
| 0 | 280 | 24 (8.6%) | 34.3% | 3.44 | 2.14 |
| 1 | 281 | 24 (8.5%) | 32.0% | 3.35 | 2.19 |
| 2 | 280 | 24 (8.6%) | 35.7% | 3.34 | 2.09 |
| 3 | 281 | 25 (8.9%) | 32.4% | 3.37 | 2.13 |
| 4 | 281 | 25 (8.9%) | 31.3% | 3.57 | 2.12 |

Stratifying on mortality alone was enough: the stay outputs are balanced too. Keep 5 folds. With 122 deaths, 10 folds would leave about 12 deaths in each.

## Fix or confirm before modelling

1. **New columns silently become features.** `get_feature_columns` keeps everything it is not told to drop. After merging `folds.csv` into the cohort, `fold_id` becomes a feature, and so does any prediction column. Use an explicit list of the 33 features, or at least add `fold_id` to `ID_COLUMNS` and reject unknown columns.
2. **The time window of the treatment inputs cannot be verified.** `mechanical_ventilation`, `vasopressors`, `dialysis` and `lactate_measured` are yes/no flags, and the extraction code is not in the repository. If they cover the whole stay and not just the first 24 hours, they leak the outcome. Whoever extracted the data needs to confirm the window for these flags, and for the vitals, labs and GCS.

## Smaller points

3. **Tests did not check the committed `folds.csv`.** They only checked freshly generated folds. `tests/test_evaluate_oof.py` now covers the committed file.
4. **"First ICU stay" means first per hospital admission, not per patient.** 273 stays belong to patients with more than one. Grouping by patient handles this, but the README should say so.
5. **Hospitals are shared across folds** (183 of 186 appear in several). Results describe new patients at these hospitals, not new hospitals.
6. **Duplicate missing-value indicators.** Of the 28 indicator columns only 16 are distinct, because the statistics of one vital sign go missing together. This does not hurt prediction, but it splits explanation credit between identical columns. Explain inputs by group, for example all heart-rate columns together.
7. **Two labels are swapped in the notebook** (cell 13). In the prolonged-stay bar chart, "yes" is drawn over the 938 stays that were not prolonged and "no" over the 465 that were.
8. **The notebook does not run from the README.** It reads `./patient_profiles.csv` although the file is in `data/`, and `matplotlib` and `seaborn` are missing from `requirements.txt`. As a result, the step that creates `cohort.csv` is not reproducible by following the README.
9. **Data licence.** The columns look like the eICU database. Confirm the files come from the open demo version, since the full version may not be posted publicly, and state the source in the README.

## Rules for the modelling step

- Fit the whole pipeline, including any log transform, on the training folds only.
- Tune, stop early, calibrate and pick thresholds inside the training folds, with inner folds also grouped by `uniquepid`.
- Do not use one output's true value as an input for another.
