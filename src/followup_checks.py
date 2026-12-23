"""Reproduce two sets of numbers quoted in docs/.

1. False-positive rate and power of the conflict rule (docs/evaluation_plan.md).
2. Exploratory early-death check (docs/section1_results.md).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_oof as ev

ROOT = Path(__file__).resolve().parents[1]


def simulate_rule(means, weights, n_sims=400):
    """Share of simulated inputs called a conflict at several p-value cutoffs."""
    n = weights.shape[1]
    p, large = [], []
    for seed in range(n_sims):
        rng = np.random.default_rng(seed)
        shared = rng.normal(size=n)
        effects = pd.DataFrame({
            out: mean + 0.1 * (shared + rng.normal(size=n))
            for out, mean in zip((ev.MORT, ev.STAY, ev.LOS), means)
        })
        row = ev.conflict_test(effects, weights)
        p.append(row["p_conflict"])
        large.append(row["large_enough"])
    return {f"p<{a}": (np.array(large) & (np.array(p) < a)).mean() for a in (0.10, 0.05, 0.025)}


def early_death_check(oof, weights, min_risk):
    """Is prolonged stay over-predicted more for deaths than for survivors?"""
    pred, true = oof[ev.PRED[ev.STAY]], oof[f"{ev.STAY}_true"]
    error = (pred - true).to_numpy()
    high = oof[ev.PRED[ev.MORT]] >= min_risk
    died = oof[f"{ev.MORT}_true"] == 1
    a, b = (high & died).to_numpy(), (high & ~died).to_numpy()
    wa, wb = weights * a, weights * b
    boot = wa @ error / wa.sum(axis=1) - wb @ error / wb.sum(axis=1)
    low, high_ci = ev.ci(boot)
    return {
        "min_risk": min_risk, "n_died": a.sum(), "n_survived": b.sum(),
        "died_pred": pred[a].mean(), "died_observed": true[a].mean(),
        "survived_pred": pred[b].mean(), "survived_observed": true[b].mean(),
        "difference": error[a].mean() - error[b].mean(), "ci_low": low, "ci_high": high_ci,
    }


def main():
    weights = ev.patient_weights(np.arange(1000), 1000)
    cases = {"no stay effect": (0.05, 0, 0), "no effect": (0, 0, 0),
             "true effect 0.015": (0.015, -0.015, -0.015)}
    rows = [{"case": name, **simulate_rule(m, weights)} for name, m in cases.items()]
    print("Share of inputs called a conflict\n", pd.DataFrame(rows).round(3).to_string(index=False))

    oof = pd.read_csv(ROOT / "data" / "oof_predictions.csv")
    weights = ev.patient_weights(oof[ev.PID], 2000)
    rows = [early_death_check(oof, weights, r) for r in (0.0, 0.1, 0.2)]
    print("\nEarly-death check\n", pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
