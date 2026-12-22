import sys
from pathlib import Path
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import (
    DROP_COLUMNS,
    build_pipeline,
    load_cohort,
    split_Xy,
)
from make_folds import assign_folds, check_group_disjoint

COHORT_PATH = ROOT / "data" / "cohort.csv"


@pytest.fixture(scope="session")
def cohort():
    return load_cohort(COHORT_PATH)


def test_dropped_columns_not_in_features(cohort):
    X, _ = split_Xy(cohort)
    for col in DROP_COLUMNS:
        assert col not in X.columns


def test_folds_group_disjoint(cohort):
    folds = assign_folds(cohort, n_splits=5, seed=42)
    assert check_group_disjoint(folds)
    assert len(folds) == len(cohort)
    assert set(folds["patientunitstayid"]) == set(cohort["patientunitstayid"])


def test_no_nan_after_pipeline(cohort):
    X, y = split_Xy(cohort)
    pipe = build_pipeline(cohort, LogisticRegression(max_iter=1000))
    Xt = pipe.named_steps["pre"].fit_transform(X, y["y_hosp_mortality"])
    assert not pd.isna(Xt).any()


def test_pipeline_refits_per_fold(cohort):
    X, y = split_Xy(cohort)
    folds = assign_folds(cohort, n_splits=5, seed=42)
    scalers = []
    for fold_id in sorted(folds["fold_id"].unique()):
        train_ids = folds.loc[folds["fold_id"] != fold_id, "patientunitstayid"]
        mask = cohort["patientunitstayid"].isin(train_ids).to_numpy()
        pipe = build_pipeline(cohort, LogisticRegression(max_iter=1000))
        pipe.named_steps["pre"].fit(X[mask], y.loc[mask, "y_hosp_mortality"])
        scaler = (
            pipe.named_steps["pre"]
            .named_transformers_["num"]
            .named_steps["scale"]
        )
        scalers.append(scaler.mean_.copy())
    assert not all((scalers[0] == s).all() for s in scalers[1:])


def test_feature_names_readable(cohort):
    X, y = split_Xy(cohort)
    pipe = build_pipeline(cohort, LogisticRegression(max_iter=1000))
    pipe.named_steps["pre"].fit(X, y["y_hosp_mortality"])
    names = pipe.named_steps["pre"].get_feature_names_out()
    assert "num__age" in names
    assert any(n.startswith("cat__admission_group_") for n in names)
    assert any(n.startswith("num__missingindicator_") for n in names)
