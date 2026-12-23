import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_oof as ev
import train
from preprocessing import FEATURE_COLUMNS, ID_COLUMNS, OUTPUT_COLUMNS, get_feature_columns


@pytest.fixture(scope="module")
def data():
    return train.load_data(ROOT / "data" / "cohort.csv", ROOT / "data" / "folds.csv")


@pytest.fixture(scope="module")
def oof(data):
    cohort, fold = data
    return train.run_oof(cohort, fold, FEATURE_COLUMNS)


def test_features_exclude_targets_ids_and_new_columns(data):
    cohort, fold = data
    features = get_feature_columns(cohort.assign(fold_id=fold, some_prediction=0.5))
    assert features == FEATURE_COLUMNS
    assert not set(features) & set(ID_COLUMNS + OUTPUT_COLUMNS + ["fold_id"])


def test_oof_schema_and_rows(oof):
    assert list(oof.columns) == ev.SCHEMA
    assert len(oof) == 1403
    assert oof["patientunitstayid"].is_unique
    assert not oof.isna().any().any()


def test_oof_folds_match_folds_csv(oof):
    folds = pd.read_csv(ROOT / "data" / "folds.csv").set_index("patientunitstayid")
    expected = folds.loc[oof["patientunitstayid"], "fold_id"]
    assert (oof["fold_id"].to_numpy() == expected.to_numpy()).all()


def test_test_fold_targets_do_not_affect_its_predictions(data, oof):
    cohort, fold = data
    changed = cohort.copy()
    changed.loc[fold == 0, "y_icu_los_days"] = 100.0
    changed.loc[fold == 0, "y_hosp_mortality"] = 1 - changed.loc[fold == 0, "y_hosp_mortality"]
    again = train.run_oof(changed, fold, FEATURE_COLUMNS)
    for col in ev.PRED.values():
        assert np.allclose(again.loc[fold == 0, col], oof.loc[fold == 0, col])


def test_input_groups_cover_every_feature_once():
    groups = train.input_groups(FEATURE_COLUMNS)
    assert len(groups) == 17
    assert sorted(c for cols in groups.values() for c in cols) == sorted(FEATURE_COLUMNS)


def test_committed_files_match_current_code(oof):
    saved = pd.read_csv(ROOT / "data" / "oof_predictions.csv")
    for col in ev.PRED.values():
        assert np.allclose(saved[col], oof[col], atol=1e-4)
    ablation = pd.read_csv(ROOT / "data" / "oof_ablation.csv")
    assert len(ablation) == 17 * 1403
    assert not ablation.isna().any().any()
