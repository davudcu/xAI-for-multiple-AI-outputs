"""Evaluate out-of-fold (OOF) predictions. Rules are defined in docs/evaluation_plan.md.

    python src/evaluate_oof.py                                  # metrics, errors, screening
    python src/evaluate_oof.py --ablation data/oof_ablation.csv # also tests input conflicts

The ablation file has the OOF schema plus `ablated_input`: one full set of OOF
predictions per input, from models refitted without that input.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
    mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error,
)

from preprocessing import get_feature_columns, load_cohort

ROOT = Path(__file__).resolve().parents[1]
ID, PID, FOLD = "patientunitstayid", "uniquepid", "fold_id"
MORT, STAY, LOS = "y_hosp_mortality", "y_prolonged_icu_stay", "y_icu_los_days"
PRED = {MORT: f"{MORT}_pred_proba", STAY: f"{STAY}_pred_proba", LOS: f"{LOS}_pred"}
SCHEMA = [ID, PID, FOLD] + [c for o in (MORT, STAY, LOS) for c in (f"{o}_true", PRED[o])]

PROLONGED_DAYS = 3.0
MIN_EFFECT = 0.005      # smallest effect of interest, as a fraction of baseline loss
FDR = 0.025             # simulated false-positive rate about 2% (docs/evaluation_plan.md)
METRIC_BOOT = 1000      # replicates for the slower metric intervals
MIN_STAYS, MIN_EVENTS = 50, 10


# ---------- loading and validation ----------

def validate_oof(oof, folds, cohort):
    """Return OOF rows in cohort order, or raise if they do not match the project data."""
    missing = [c for c in SCHEMA if c not in oof.columns]
    if missing:
        raise ValueError(f"OOF file is missing columns: {missing}")
    if oof[ID].duplicated().any():
        raise ValueError("OOF file has duplicate patientunitstayid values")
    if set(oof[ID]) != set(cohort[ID]):
        raise ValueError("OOF stays do not match cohort.csv exactly")
    if oof[SCHEMA].isna().any().any():
        raise ValueError("OOF file has missing values")
    oof = oof.set_index(ID).loc[cohort[ID]].reset_index()
    ref = folds.set_index(ID).loc[cohort[ID]]
    for col in (PID, FOLD):
        if not (oof[col].to_numpy() == ref[col].to_numpy()).all():
            raise ValueError(f"OOF {col} does not match folds.csv")
    for out in (MORT, STAY, LOS):
        if not np.allclose(oof[f"{out}_true"], cohort[out]):
            raise ValueError(f"{out}_true does not match cohort.csv")
        if not np.isfinite(oof[PRED[out]]).all():
            raise ValueError(f"{PRED[out]} has non-finite values")
    for out in (MORT, STAY):
        if not oof[PRED[out]].between(0, 1).all():
            raise ValueError(f"{PRED[out]} must be a probability in [0, 1]")
    if (oof[PRED[LOS]] < 0).any():
        raise ValueError("LOS predictions must be non-negative days")
    if oof[PRED[LOS]].median() < 1.5:
        warnings.warn("Median LOS prediction is below 1.5 days: is it still on the log1p scale?")
    return oof


def baseline_predictions(oof):
    """Constant predictions, estimated from the other folds only."""
    cols = ["mort", "stay", "los_mean", "los_median"]
    base = pd.DataFrame(index=oof.index, columns=cols, dtype=float)
    for k in oof[FOLD].unique():
        va = oof[FOLD] == k
        tr = oof[~va]
        base.loc[va, cols] = [
            tr[f"{MORT}_true"].mean(), tr[f"{STAY}_true"].mean(),
            tr[f"{LOS}_true"].mean(), tr[f"{LOS}_true"].median(),
        ]
    return base


# ---------- losses and bootstrap ----------

def losses(oof):
    """Per-stay loss: squared error for probabilities (Brier), absolute error for LOS."""
    return pd.DataFrame({
        MORT: (oof[f"{MORT}_true"] - oof[PRED[MORT]]) ** 2,
        STAY: (oof[f"{STAY}_true"] - oof[PRED[STAY]]) ** 2,
        LOS: (oof[f"{LOS}_true"] - oof[PRED[LOS]]).abs(),
    })


def baseline_losses(oof, base):
    return losses(oof.assign(**{
        PRED[MORT]: base["mort"], PRED[STAY]: base["stay"], PRED[LOS]: base["los_median"],
    }))


def patient_weights(pids, n_boot, seed=42):
    """Bootstrap whole patients. Returns one row of stay weights per replicate."""
    codes, uniques = pd.factorize(pids)
    n = len(uniques)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    return draws[:, codes].astype(float)


def ci(values):
    return np.nanpercentile(values, [2.5, 97.5])


def add_families(effects):
    """LOS and prolonged stay are one outcome, so they are averaged into one effect."""
    effects = effects.copy()
    effects["stay_family"] = (effects[STAY] + effects[LOS]) / 2
    return effects


def boot_means(values, weights):
    """Weighted column means for every replicate."""
    total = weights.sum(axis=1, keepdims=True)
    return (weights @ values) / np.where(total == 0, np.nan, total)


# ---------- metrics ----------

def crossfit_threshold(y, p, fold):
    """Per fold, the threshold maximising balanced accuracy on the other folds."""
    out = np.zeros(len(y))
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        grid = np.unique(np.quantile(p[tr], np.linspace(0.01, 0.99, 99)))
        out[va] = grid[np.argmax([balanced_accuracy_score(y[tr], p[tr] >= t) for t in grid])]
    return out


def metric_table(oof, base, weights):
    fold = oof[FOLD].to_numpy()
    rows = []

    def add(output, name, fn, y, p, baseline):
        reps = []
        for w in weights:
            keep = w > 0
            reps.append(fn(y[keep], p[keep], sample_weight=w[keep]))
        low, high = ci(reps)
        per_fold = [fn(y[fold == k], p[fold == k]) for k in np.unique(fold)]
        rows.append({
            "output": output, "metric": name, "value": fn(y, p), "ci_low": low, "ci_high": high,
            "fold_mean": np.mean(per_fold), "fold_sd": np.std(per_fold, ddof=1),
            "baseline": baseline,
        })

    for out, col in ((MORT, "mort"), (STAY, "stay")):
        y, p = oof[f"{out}_true"].to_numpy().astype(int), oof[PRED[out]].to_numpy()
        # Constant predictors have no ranking, so 0.5 and prevalence are used directly.
        add(out, "AUROC", roc_auc_score, y, p, 0.5)
        if out == MORT:
            add(out, "AUPRC", average_precision_score, y, p, y.mean())
        add(out, "Brier", brier_score_loss, y, p, brier_score_loss(y, base[col]))
        if out == STAY:
            for label, thr in (("0.5", 0.5), ("cross-fitted", crossfit_threshold(y, p, fold))):
                hard = (p >= thr).astype(int)
                add(out, f"F1 @ {label}", f1_score, y, hard, f1_score(y, np.ones_like(y)))
                add(out, f"Balanced accuracy @ {label}", balanced_accuracy_score, y, hard, 0.5)
    y, p = oof[f"{LOS}_true"].to_numpy(), oof[PRED[LOS]].to_numpy()
    add(LOS, "MAE", mean_absolute_error, y, p, mean_absolute_error(y, base["los_median"]))
    add(LOS, "RMSE", root_mean_squared_error, y, p, root_mean_squared_error(y, base["los_mean"]))
    add(LOS, "R2", r2_score, y, p, r2_score(y, base["los_mean"]))
    return pd.DataFrame(rows)


def skill_table(loss, base_loss, weights, metrics):
    """Skill = 1 - loss / baseline loss, plus the pass/fail rule and overall score."""
    model = boot_means(loss.to_numpy(), weights)
    base = boot_means(base_loss.to_numpy(), weights)
    boot = pd.DataFrame(1 - model / base, columns=loss.columns)
    point = 1 - loss.mean() / base_loss.mean()
    rows = []
    for out in (MORT, STAY, LOS):
        low, high = ci(boot[out])
        beats = low > 0
        if out != LOS:
            auc = metrics.query("output == @out and metric == 'AUROC'").iloc[0]
            beats = beats and auc["ci_low"] > 0.5
        rows.append({"output": out, "skill": point[out], "ci_low": low, "ci_high": high,
                     "beats_baseline": bool(beats)})
    overall = 0.5 * point[MORT] + 0.25 * (point[STAY] + point[LOS])
    low, high = ci(0.5 * boot[MORT] + 0.25 * (boot[STAY] + boot[LOS]))
    rows.append({"output": "overall", "skill": overall, "ci_low": low, "ci_high": high,
                 "beats_baseline": all(r["beats_baseline"] for r in rows)})
    return pd.DataFrame(rows)


# ---------- conflict cases ----------

def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
    return q


def conflict_test(effects, weights):
    """Test whether mortality and the stay family move in opposite directions.

    `effects` holds per-stay normalised loss reductions (positive = helps).
    Both sides must hold, so the p-value is the larger of the two one-sided ones.
    """
    effects = add_families(effects)
    cols = list(effects.columns)
    point = effects.mean()
    boot = pd.DataFrame(boot_means(effects.to_numpy(), weights), columns=cols).dropna()
    n = len(boot)
    p_pos = {c: (1 + (boot[c] <= 0).sum()) / (n + 1) for c in cols}
    p_neg = {c: (1 + (boot[c] >= 0).sum()) / (n + 1) for c in cols}
    row = {}
    for c in cols:
        row[c] = point[c]
        row[f"{c}_low"], row[f"{c}_high"] = ci(boot[c])
    a, b = "stay_family", MORT
    row["p_conflict"] = min(max(p_pos[b], p_neg[a]), max(p_neg[b], p_pos[a]))
    row["large_enough"] = bool(
        point[a] * point[b] < 0 and min(abs(point[a]), abs(point[b])) >= MIN_EFFECT
    )
    # LOS and prolonged stay pulling apart is a model inconsistency, not a conflict.
    row["within_stay_disagreement"] = bool(
        max(p_pos[STAY], p_neg[LOS]) < 0.05 or max(p_neg[STAY], p_pos[LOS]) < 0.05
    )
    varies = effects[[MORT, "stay_family"]].std().gt(0).all()
    row["effect_correlation"] = (
        effects[MORT].corr(effects["stay_family"], method="spearman") if varies else np.nan
    )
    return row


def finish_conflicts(rows, label):
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["q_conflict"] = benjamini_hochberg(table["p_conflict"])
    table[label] = (
        table["large_enough"] & (table["q_conflict"] < FDR) & ~table["within_stay_disagreement"]
    )
    table["direction"] = np.where(table[MORT] > 0, "helps mortality, hurts stay",
                                  "hurts mortality, helps stay")
    table.loc[~table[label], "direction"] = ""
    return table.sort_values("q_conflict").reset_index(drop=True)


def ablation_conflicts(oof, ablation, folds, cohort, base_loss, weights):
    """Confirmatory test: an input helps an output if removing it raises the loss."""
    if "ablated_input" not in ablation.columns:
        raise ValueError("ablation file is missing column: ablated_input")
    full, scale = losses(oof), base_loss.mean()
    rows, per_stay = [], {}
    for name, part in ablation.groupby("ablated_input"):
        part = validate_oof(part.drop(columns="ablated_input"), folds, cohort)
        effects = (losses(part) - full) / scale
        per_stay[name] = effects
        rows.append({"input": name, **conflict_test(effects, weights)})
    return finish_conflicts(rows, "conflict"), per_stay


def input_bands(series):
    """Split an input into categories, or tertiles when it has many values."""
    if series.nunique() > 10:
        bands = pd.qcut(series, 3, duplicates="drop").astype(str)
    else:
        bands = series.astype(str)
    return bands.where(series.notna(), "missing")


def screen_bands(oof, cohort, loss, base_loss, weights):
    """Exploratory: input ranges where the model has skill on one family only."""
    effects = (base_loss - loss) / base_loss.mean()
    rows = []
    for col in get_feature_columns(cohort):
        bands = input_bands(cohort[col])
        for band in sorted(bands.unique()):
            m = (bands == band).to_numpy()
            deaths, prolonged = oof.loc[m, f"{MORT}_true"].sum(), oof.loc[m, f"{STAY}_true"].sum()
            if m.sum() < MIN_STAYS or min(deaths, prolonged) < MIN_EVENTS:
                continue
            rows.append({"input": col, "band": band, "n": int(m.sum()), "deaths": int(deaths),
                         **conflict_test(effects[m], weights[:, m])})
    return finish_conflicts(rows, "candidate")


def patient_cases(oof, loss, base_loss, tail=0.10):
    """Individual stays to read by hand. These are examples, not evidence."""
    p, los = oof[PRED[STAY]], oof[PRED[LOS]]
    effects = add_families((base_loss - loss) / base_loss.mean())
    ranks = effects[[MORT, "stay_family"]].rank(pct=True)
    hi, lo = ranks > 1 - tail, ranks <= tail
    flags = {
        "incoherent stay predictions": ((p >= 0.6) & (los < PROLONGED_DAYS - 0.5))
        | ((p <= 0.4) & (los > PROLONGED_DAYS + 0.5)),
        "good on mortality, poor on stay": hi[MORT] & lo["stay_family"],
        "poor on mortality, good on stay": lo[MORT] & hi["stay_family"],
    }
    parts = [
        pd.concat([oof[m], effects.loc[m, [MORT, "stay_family"]].add_suffix("_gain")], axis=1)
        .assign(case_type=name)
        for name, m in flags.items()
    ]
    return pd.concat(parts, ignore_index=True)


# ---------- error analysis ----------

def calibration_table(oof, bins=10):
    parts = []
    for out in (MORT, STAY):
        d = pd.DataFrame({"pred": oof[PRED[out]], "obs": oof[f"{out}_true"]})
        d["bin"] = pd.qcut(d["pred"].rank(method="first"), bins, labels=False)
        g = d.groupby("bin").agg(n=("obs", "size"), mean_pred=("pred", "mean"),
                                 observed=("obs", "mean"))
        parts.append(g.reset_index().assign(output=out))
    return pd.concat(parts, ignore_index=True)


def los_error_table(oof):
    y, p = oof[f"{LOS}_true"], oof[PRED[LOS]]
    band = pd.cut(y, [0, 2, 3, 7, np.inf], labels=["1-2", "2-3", "3-7", ">7"])
    d = pd.DataFrame({"band_days": band, "abs_error": (p - y).abs(), "bias": p - y})
    return d.groupby("band_days", observed=True).agg(
        n=("bias", "size"), mae=("abs_error", "mean"), bias=("bias", "mean")).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=ROOT / "data" / "oof_predictions.csv")
    ap.add_argument("--ablation", help="optional leave-one-input-out OOF predictions")
    ap.add_argument("--folds", default=ROOT / "data" / "folds.csv")
    ap.add_argument("--cohort", default=ROOT / "data" / "cohort.csv")
    ap.add_argument("--out-dir", default=ROOT / "results")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if not Path(args.oof).exists():
        raise SystemExit(f"{args.oof} not found: push the OOF predictions first")

    cohort, folds = load_cohort(args.cohort), pd.read_csv(args.folds)
    oof = validate_oof(pd.read_csv(args.oof), folds, cohort)
    base = baseline_predictions(oof)
    loss, base_loss = losses(oof), baseline_losses(oof, base)
    weights = patient_weights(oof[PID], args.n_boot, args.seed)

    metrics = metric_table(oof, base, weights[:METRIC_BOOT])
    tables = {
        "metrics": metrics,
        "skill": skill_table(loss, base_loss, weights, metrics),
        "calibration": calibration_table(oof),
        "los_errors": los_error_table(oof),
        "band_screen": screen_bands(oof, cohort, loss, base_loss, weights),
        "patient_cases": patient_cases(oof, loss, base_loss),
    }
    if args.ablation:
        tables["input_conflicts"], per_stay = ablation_conflicts(
            oof, pd.read_csv(args.ablation), folds, cohort, base_loss, weights)
        confirmed = tables["input_conflicts"].query("conflict")["input"]
        if len(confirmed):
            tables["input_conflict_stays"] = pd.concat([
                pd.concat([oof[[ID, PID]], add_families(per_stay[i])], axis=1)
                .query(f"{MORT} * stay_family < 0").assign(input=i)
                for i in confirmed
            ])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    print(metrics.round(3).to_string(index=False), "\n")
    print(tables["skill"].round(3).to_string(index=False), "\n")
    print(tables["patient_cases"]["case_type"].value_counts().to_string())
    print(f"band candidates: {int(tables['band_screen'].get('candidate', pd.Series()).sum())}")
    if args.ablation:
        print(f"confirmed input conflicts: {int(tables['input_conflicts']['conflict'].sum())}")
    else:
        print("no ablation file: input-level conflicts were not tested")
    print(f"tables written to {out_dir}")


if __name__ == "__main__":
    main()
