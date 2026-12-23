import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_oof as ev
from make_folds import assign_folds
from preprocessing import load_cohort


@pytest.fixture(scope="module")
def data():
    cohort = load_cohort(ROOT / "data" / "cohort.csv")
    folds = pd.read_csv(ROOT / "data" / "folds.csv")
    return cohort, folds


def make_oof(cohort, folds, noise=(1.0, 1.0, 1.0), seed=0):
    """Synthetic predictions: truth blended with noise. Not real results."""
    rng = np.random.default_rng(seed)
    oof = cohort[[ev.ID, ev.PID]].merge(folds, on=[ev.ID, ev.PID], validate="1:1")
    for out, s in zip((ev.MORT, ev.STAY), noise):
        y = cohort[out].to_numpy()
        prev = y.mean()
        z = np.log(prev / (1 - prev)) + 1.5 * (y - prev) + s * rng.normal(size=len(y))
        oof[f"{out}_true"], oof[ev.PRED[out]] = y, 1 / (1 + np.exp(-z))
    y = cohort[ev.LOS].to_numpy()
    oof[f"{ev.LOS}_true"] = y
    oof[ev.PRED[ev.LOS]] = np.exp(0.5 * np.log(y) + 0.4 + 0.3 * noise[2] * rng.normal(size=len(y)))
    return oof


def test_committed_folds_match_cohort_and_regenerate(data):
    cohort, folds = data
    assert folds[ev.ID].is_unique
    assert folds.groupby(ev.PID)["fold_id"].nunique().max() == 1
    pd.testing.assert_frame_equal(assign_folds(cohort), folds)


def test_validate_restores_cohort_order(data):
    cohort, folds = data
    oof = make_oof(cohort, folds)
    out = ev.validate_oof(oof.sample(frac=1, random_state=1), folds, cohort)
    assert (out[ev.ID].to_numpy() == cohort[ev.ID].to_numpy()).all()


@pytest.mark.parametrize("damage, message", [
    (lambda d: d.drop(columns=ev.PRED[ev.LOS]), "missing columns"),
    (lambda d: d.iloc[1:], "do not match"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate"),
    (lambda d: d.assign(fold_id=(d["fold_id"] + 1) % 5), "fold_id"),
    (lambda d: d.assign(y_hosp_mortality_true=1 - d["y_hosp_mortality_true"]), "_true"),
    (lambda d: d.assign(y_hosp_mortality_pred_proba=1.5), "probability"),
    (lambda d: d.assign(y_icu_los_days_pred=-1.0), "non-negative"),
    (lambda d: d.assign(y_icu_los_days_pred=np.nan), "missing values"),
])
def test_validate_rejects_bad_files(data, damage, message):
    cohort, folds = data
    with pytest.raises(ValueError, match=message):
        ev.validate_oof(damage(make_oof(cohort, folds)), folds, cohort)


def test_log_scale_los_warns(data):
    cohort, folds = data
    oof = make_oof(cohort, folds)
    oof[ev.PRED[ev.LOS]] = np.log1p(oof[ev.PRED[ev.LOS]])
    with pytest.warns(UserWarning, match="log1p"):
        ev.validate_oof(oof, folds, cohort)


def test_baseline_uses_other_folds_only(data):
    cohort, folds = data
    oof = make_oof(cohort, folds)
    before = ev.baseline_predictions(oof)
    k0 = oof["fold_id"] == 0
    oof.loc[k0, f"{ev.LOS}_true"] = 999.0
    after = ev.baseline_predictions(oof)
    pd.testing.assert_frame_equal(before[k0], after[k0])
    assert (after.loc[~k0, "los_mean"] > before.loc[~k0, "los_mean"]).all()


def test_bootstrap_keeps_patients_together(data):
    cohort, _ = data
    w = pd.DataFrame(ev.patient_weights(cohort[ev.PID], 20).T)
    assert (w.groupby(cohort[ev.PID]).nunique() == 1).all().all()


def test_baseline_scored_against_itself_has_no_skill(data):
    cohort, folds = data
    oof = make_oof(cohort, folds)
    base = ev.baseline_predictions(oof)
    oof = oof.assign(**{ev.PRED[ev.MORT]: base["mort"], ev.PRED[ev.STAY]: base["stay"],
                        ev.PRED[ev.LOS]: base["los_median"]})
    w = ev.patient_weights(oof[ev.PID], 50)
    skill = ev.skill_table(ev.losses(oof), ev.baseline_losses(oof, base), w,
                           ev.metric_table(oof, base, w))
    assert np.allclose(skill["skill"], 0)
    assert not skill["beats_baseline"].any()


def test_benjamini_hochberg_known_values():
    q = ev.benjamini_hochberg([0.04, 0.01, 0.03, 0.5])
    assert np.allclose(q, [0.16 / 3, 0.04, 0.16 / 3, 0.5])


def effects_frame(n, mort, stay, los, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=n)  # outputs share noise, as they do in the real data
    return pd.DataFrame({
        c: m + 0.1 * (shared + rng.normal(size=n))
        for c, m in ((ev.MORT, mort), (ev.STAY, stay), (ev.LOS, los))
    })


@pytest.mark.parametrize("means, conflict, split", [
    ((0.05, -0.05, -0.05), True, False),
    ((-0.05, 0.05, 0.05), True, False),
    ((0.05, 0.05, 0.05), False, False),
    ((0.05, 0.0, 0.0), False, False),
    ((0.05, 0.05, -0.15), False, True),
])
def test_conflict_rule(means, conflict, split):
    n = 1000
    w = ev.patient_weights(np.arange(n), 500)
    row = ev.conflict_test(effects_frame(n, *means), w)
    table = ev.finish_conflicts([row], "conflict")
    assert bool(table.loc[0, "conflict"]) is conflict
    assert row["within_stay_disagreement"] is split


def test_cli_finds_planted_input_conflict(data, tmp_path):
    cohort, folds = data
    oof = make_oof(cohort, folds)
    # Removing "planted" makes mortality worse and both stay outputs better.
    planted = oof.copy()
    planted[ev.PRED[ev.MORT]] = oof[f"{ev.MORT}_true"].mean()
    for out in (ev.STAY, ev.LOS):
        planted[ev.PRED[out]] = (oof[ev.PRED[out]] + oof[f"{out}_true"]) / 2
    ablation = pd.concat([planted.assign(ablated_input="planted"),
                          oof.assign(ablated_input="unused")])
    oof.to_csv(tmp_path / "oof.csv", index=False)
    ablation.to_csv(tmp_path / "ablation.csv", index=False)
    ev.main(["--oof", str(tmp_path / "oof.csv"), "--ablation", str(tmp_path / "ablation.csv"),
             "--out-dir", str(tmp_path / "out"), "--n-boot", "100"])
    found = pd.read_csv(tmp_path / "out" / "input_conflicts.csv").set_index("input")
    assert found.loc["planted", "conflict"]
    assert found.loc["planted", "direction"] == "helps mortality, hurts stay"
    assert not found.loc["unused", "conflict"]
    for name in ("metrics", "skill", "calibration", "los_errors", "band_screen",
                 "patient_cases", "input_conflict_stays"):
        assert (tmp_path / "out" / f"{name}.csv").exists()
