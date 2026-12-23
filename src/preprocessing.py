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
# listing model inputs explicitly so new columns never become features:
FEATURE_COLUMNS = [
    "age", "bmi", "surgery", "admission_group",
    "heart_rate_p5", "heart_rate_median", "heart_rate_p95", "heart_rate_iqr", "heart_rate_trend",
    "respiratory_rate_p5", "respiratory_rate_median", "respiratory_rate_p95", "respiratory_rate_trend",
    "spo2_p5", "spo2_median", "spo2_p95", "spo2_trend",
    "systolic_bp_p5", "systolic_bp_median", "systolic_bp_p95", "systolic_bp_iqr", "systolic_bp_trend",
    "temperature_p5", "temperature_median", "temperature_p95",
    "gcs", "creatinine", "sodium", "glucose", "lactate_measured",
    "mechanical_ventilation", "vasopressors", "dialysis",
]


def load_cohort(path):
    df = pd.read_csv(path)
    required = set(ID_COLUMNS + OUTPUT_COLUMNS + FEATURE_COLUMNS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cohort.csv is missing columns: {sorted(missing)}")
    return df


def get_feature_columns(df):
    return [c for c in FEATURE_COLUMNS if c in df.columns]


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
