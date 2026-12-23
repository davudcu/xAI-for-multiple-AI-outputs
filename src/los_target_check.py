"""Compare raw and log1p training targets for ICU LOS on the committed folds.

Supports the LOS decision in docs/evaluation_plan.md. All scores are in days.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from preprocessing import build_pipeline, load_cohort, split_Xy

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "ridge": lambda: Ridge(alpha=100.0),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=2
    ),
    "hist_gb": lambda: HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=8, random_state=42
    ),
}


def main():
    cohort = load_cohort(ROOT / "data" / "cohort.csv")
    folds = pd.read_csv(ROOT / "data" / "folds.csv")
    fold = cohort["patientunitstayid"].map(
        folds.set_index("patientunitstayid")["fold_id"]
    ).to_numpy()
    X, outputs = split_Xy(cohort)
    y = outputs["y_icu_los_days"].to_numpy()

    preds = {("train_mean", "-"): np.zeros(len(y)), ("train_median", "-"): np.zeros(len(y))}
    preds |= {(m, t): np.zeros(len(y)) for m in MODELS for t in ("raw", "log1p")}
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        preds["train_mean", "-"][va] = y[tr].mean()
        preds["train_median", "-"][va] = np.median(y[tr])
        for name, make in MODELS.items():
            raw = build_pipeline(cohort, make())
            log = TransformedTargetRegressor(
                build_pipeline(cohort, make()), func=np.log1p, inverse_func=np.expm1
            )
            preds[name, "raw"][va] = raw.fit(X[tr], y[tr]).predict(X[va])
            preds[name, "log1p"][va] = log.fit(X[tr], y[tr]).predict(X[va])

    rows = [
        {
            "model": m, "target": t,
            "MAE": mean_absolute_error(y, p),
            "RMSE": root_mean_squared_error(y, p),
            "R2": r2_score(y, p),
            "mean_pred_minus_true": (p - y).mean(),
        }
        for (m, t), p in preds.items()
    ]
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
