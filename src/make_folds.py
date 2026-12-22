import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from preprocessing import GROUP_COLUMN, load_cohort

STRATIFY_COLUMN = "y_hosp_mortality"


def assign_folds(df, n_splits=5, seed=42):
    y = df[STRATIFY_COLUMN].astype(int).to_numpy()
    groups = df[GROUP_COLUMN].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    fold_ids = pd.Series(index=df.index, dtype=int)
    for fold_id, (_, val_idx) in enumerate(splitter.split(df, y, groups)):
        fold_ids.iloc[val_idx] = fold_id
    out = df[["patientunitstayid", GROUP_COLUMN]].copy()
    out["fold_id"] = fold_ids.astype(int).to_numpy()
    return out.sort_values("patientunitstayid").reset_index(drop=True)


def check_group_disjoint(folds):
    per_group = folds.groupby(GROUP_COLUMN)["fold_id"].nunique()
    bad = per_group[per_group > 1]
    if len(bad) > 0:
        raise ValueError(
            f"{len(bad)} patients span multiple folds, "
            f"e.g. {bad.index[:5].tolist()}"
        )
    return True


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default=str(root / "data" / "cohort.csv"))
    parser.add_argument("--out", default=str(root / "data" / "folds.csv"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_cohort(args.cohort)
    folds = assign_folds(df, n_splits=args.n_splits, seed=args.seed)
    check_group_disjoint(folds)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out, index=False)
    print(f"wrote {len(folds)} rows to {args.out}")
    print(folds["fold_id"].value_counts().sort_index())


if __name__ == "__main__":
    main()