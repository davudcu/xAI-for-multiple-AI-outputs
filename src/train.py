import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
    mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error,
)

from evaluate_oof import LOS, MORT, PRED, SCHEMA, STAY, baseline_predictions, validate_oof
from preprocessing import (
    FEATURE_COLUMNS, GROUP_COLUMN, build_pipeline, get_feature_columns, load_cohort,
)

ROOT = Path(__file__).resolve().parents[1]
ID = "patientunitstayid"
SEED = 42
# fixing hyperparameters before seeing any out-of-fold score:
MODEL_PARAMS = {
    MORT: {"alpha": 10.0, "max_iter": 5000, "random_state": SEED},
    STAY: {"alpha": 10.0, "max_iter": 5000, "random_state": SEED},
    LOS: {"alpha": 100.0},
}
SUMMARY_SUFFIXES = ("_p5", "_median", "_p95", "_iqr", "_trend")


def load_data(cohort_path, folds_path):
    # loading the cohort and matching fold ids by stay:
    cohort = load_cohort(cohort_path)
    folds = pd.read_csv(folds_path)
    if len(folds) != len(cohort) or set(folds[ID]) != set(cohort[ID]):
        raise ValueError("folds.csv does not cover the cohort stays exactly")
    folds_by_stay = folds.set_index(ID).loc[cohort[ID]]
    if not (folds_by_stay[GROUP_COLUMN].to_numpy() == cohort[GROUP_COLUMN].to_numpy()).all():
        raise ValueError("folds.csv patients do not match cohort.csv")
    if folds.groupby(GROUP_COLUMN)["fold_id"].nunique().max() > 1:
        raise ValueError("a patient appears in more than one fold")
    return cohort, folds_by_stay["fold_id"].to_numpy()


def make_models(data):
    # building one pipeline per output so each one fits its own preprocessing:
    models = {
        out: build_pipeline(data, LogisticRegression(**MODEL_PARAMS[out]))
        for out in (MORT, STAY)
    }
    # training length of stay on log1p and predicting in days:
    models[LOS] = TransformedTargetRegressor(
        build_pipeline(data, Ridge(**MODEL_PARAMS[LOS])), func=np.log1p, inverse_func=np.expm1
    )
    return models


def run_oof(cohort, fold, features, models_dir=None):
    X = cohort[features]
    oof = cohort[[ID, GROUP_COLUMN]].assign(fold_id=fold)
    for out in (MORT, STAY, LOS):
        oof[f"{out}_true"] = cohort[out]
        oof[PRED[out]] = np.nan
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        models = make_models(X)
        for out, model in models.items():
            model.fit(X[train], cohort.loc[train, out])
        for out in (MORT, STAY):
            oof.loc[test, PRED[out]] = models[out].predict_proba(X[test])[:, 1]
        # clipping because a length of stay cannot be negative:
        oof.loc[test, PRED[LOS]] = np.clip(models[LOS].predict(X[test]), 0, None)
        if models_dir is not None:
            joblib.dump(models, Path(models_dir) / f"fold_{k}.joblib")
    return oof[SCHEMA]


def input_groups(features):
    # grouping the summary statistics of each vital sign together:
    groups = {}
    for col in features:
        name = next((col[: -len(s)] for s in SUMMARY_SUFFIXES if col.endswith(s)), col)
        groups.setdefault(name, []).append(col)
    return groups


def run_ablation(cohort, fold, features):
    # refitting all folds once per removed input group:
    parts = []
    for name, cols in input_groups(features).items():
        kept = [c for c in features if c not in cols]
        parts.append(run_oof(cohort, fold, kept).assign(ablated_input=name))
    return pd.concat(parts, ignore_index=True)


def summarise_baseline(oof):
    # comparing model and baseline per fold and on all predictions pooled:
    base = baseline_predictions(oof)
    subsets = [("pooled", np.ones(len(oof), dtype=bool))]
    subsets += [(k, (oof["fold_id"] == k).to_numpy()) for k in sorted(oof["fold_id"].unique())]
    rows = []
    for label, m in subsets:
        def add(output, metric, baseline_value, model_value):
            rows.append({"output": output, "metric": metric, "fold_id": label,
                         "baseline_value": baseline_value, "model_value": model_value})

        for out, col in ((MORT, "mort"), (STAY, "stay")):
            y = oof.loc[m, f"{out}_true"].astype(int)
            p, b = oof.loc[m, PRED[out]], base.loc[m, col]
            # using chance level for ranking metrics of a constant predictor:
            add(out, "AUROC", 0.5, roc_auc_score(y, p))
            add(out, "Brier", brier_score_loss(y, b), brier_score_loss(y, p))
            if out == MORT:
                add(out, "AUPRC", y.mean(), average_precision_score(y, p))
            else:
                add(out, "F1 @ 0.5", f1_score(y, np.ones_like(y)), f1_score(y, p >= 0.5))
                add(out, "Balanced accuracy @ 0.5", 0.5, balanced_accuracy_score(y, p >= 0.5))
        y, p = oof.loc[m, f"{LOS}_true"], oof.loc[m, PRED[LOS]]
        median, mean = base.loc[m, "los_median"], base.loc[m, "los_mean"]
        add(LOS, "MAE", mean_absolute_error(y, median), mean_absolute_error(y, p))
        add(LOS, "RMSE", root_mean_squared_error(y, mean), root_mean_squared_error(y, p))
        add(LOS, "R2", r2_score(y, mean), r2_score(y, p))
    return pd.DataFrame(rows)


def model_config(features):
    return {
        "seed": SEED,
        "scikit_learn": sklearn.__version__,
        "cv": "5 folds from data/folds.csv, grouped by uniquepid",
        "features": features,
        "ablation_groups": input_groups(features),
        "models": {
            MORT: {"type": "LogisticRegression", "params": MODEL_PARAMS[MORT]},
            STAY: {"type": "LogisticRegression", "params": MODEL_PARAMS[STAY]},
            LOS: {"type": "Ridge", "params": MODEL_PARAMS[LOS], "target": "log1p"},
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=ROOT / "data" / "cohort.csv")
    ap.add_argument("--folds", default=ROOT / "data" / "folds.csv")
    ap.add_argument("--out-dir", default=ROOT / "data")
    ap.add_argument("--models-dir", default=ROOT / "models")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args(argv)
    out_dir, models_dir = Path(args.out_dir), Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cohort, fold = load_data(args.cohort, args.folds)
    features = get_feature_columns(cohort)
    if features != FEATURE_COLUMNS:
        raise ValueError("cohort.csv is missing model inputs")
    oof = run_oof(cohort, fold, features, models_dir)
    validate_oof(oof, pd.read_csv(args.folds), cohort)
    summary = summarise_baseline(oof)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    summary.to_csv(out_dir / "baseline_results.csv", index=False)
    (models_dir / "model_config.json").write_text(json.dumps(model_config(features), indent=2) + "\n")
    if not args.skip_ablation:
        run_ablation(cohort, fold, features).to_csv(out_dir / "oof_ablation.csv", index=False)
    print(summary[summary["fold_id"] == "pooled"].drop(columns="fold_id").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
