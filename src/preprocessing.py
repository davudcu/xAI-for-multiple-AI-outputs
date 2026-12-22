import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMNS = ["patientunitstayid", "uniquepid", "hospitalid", "unitvisitnumber"]
OUTPUT_COLUMNS = ["y_hosp_mortality", "y_icu_los_days", "y_prolonged_icu_stay"]
CATEGORICAL_COLUMNS = ["admission_group"]
DROP_COLUMNS = ["urine_output", "temperature_trend"]
GROUP_COLUMN = "uniquepid"


def load_cohort(path):
    df = pd.read_csv(path)
    required = set(ID_COLUMNS + OUTPUT_COLUMNS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cohort.csv is missing columns: {sorted(missing)}")
    return df


def get_feature_columns(df):
    drop = set(ID_COLUMNS + OUTPUT_COLUMNS + DROP_COLUMNS)
    return [c for c in df.columns if c not in drop]


def split_Xy(df):
    X = df[get_feature_columns(df)].copy()
    y = df[OUTPUT_COLUMNS].copy()
    return X, y


def build_preprocessor(df):
    feature_cols = get_feature_columns(df)
    categorical_cols = [c for c in feature_cols if c in CATEGORICAL_COLUMNS]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric_cols),
         ("cat", categorical_pipe, categorical_cols)],
        verbose_feature_names_out=True,
    )


def build_pipeline(df, model):
    return Pipeline([
        ("pre", build_preprocessor(df)),
        ("model", model),
    ])
