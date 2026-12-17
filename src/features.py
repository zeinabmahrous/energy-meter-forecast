"""Feature engineering and preprocessing pipelines for the ASHRAE project."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "meter_reading"
GROUP_COL = "building_id"
TIME_COL = "timestamp"
CAT_COLS = ("primary_use", "site_id")
LEAKAGE_COLS = ("outlier_z", "is_outlier", "rel")
SPARSE_META_COLS = ("year_built", "floor_count", "year_built_missing", "floor_count_missing")

FEATURE_CHANGELOG: list[dict[str, str]] = [
    {
        "feature": "hour, dayofweek, is_weekend, month, dayofyear",
        "action": "Created",
        "reason": "Captures daily working-hour ramps, weekend drop (~84% on electricity), and opposite thermal seasonality (EDA §3).",
    },
    {
        "feature": "hour_sin, hour_cos, doy_sin, doy_cos",
        "action": "Created",
        "reason": "Cyclical continuity so 23:00 sits next to 00:00 and Dec 31 next to Jan 1; ablation confirmed dayofyear + cyclical improved steam RMSLE.",
    },
    {
        "feature": "log_square_feet",
        "action": "Created (replaces raw square_feet)",
        "reason": "Floor area is heavily right-skewed across buildings (EDA deep-dive #48); log1p linearises scale.",
    },
    {
        "feature": "cdh, hdh",
        "action": "Created",
        "reason": "Cooling/Heating Degree Hours around 18°C capture the nonlinear hockey-stick HVAC response (EDA §4).",
    },
    {
        "feature": "temp_dew_diff",
        "action": "Created",
        "reason": "Dew-point depression proxies relative humidity, which drives latent cooling load.",
    },
    {
        "feature": "year_built, floor_count (+ _missing flags)",
        "action": "Kept (after ablation)",
        "reason": "Initially tested dropping them due to 53.4%/75.5% missingness, but 5-fold GroupKFold ablation showed dropping them degraded RMSLE (+0.055 hotwater, +0.050 steam); trees exploit non-null values and missingness natively.",
    },
    {
        "feature": "wind_direction",
        "action": "Removed",
        "reason": "Circular compass angle with minimal predictive signal on building load.",
    },
    {
        "feature": "outlier_z, is_outlier, rel",
        "action": "Excluded from X",
        "reason": "Computed from meter_reading — including them in X would cause target leakage.",
    },
    {
        "feature": "building_id, meter, timestamp",
        "action": "Excluded from X",
        "reason": "building_id is used only for GroupKFold grouping (unseen-building goal); meter is constant per per-meter model; raw timestamp is replaced by calendar features.",
    },
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    # Extract calendar and cyclical time features from timestamp.
    out = df.copy(deep=False)
    ts = out[TIME_COL].dt

    hour = ts.hour.astype("int8")
    dayofweek = ts.dayofweek.astype("int8")
    dayofyear = ts.dayofyear.astype("int16")

    out["hour"] = hour
    out["dayofweek"] = dayofweek
    out["is_weekend"] = (dayofweek >= 5).astype("int8")
    out["month"] = ts.month.astype("int8")
    out["dayofyear"] = dayofyear

    # Cyclical encodings so 23:00 is next to 00:00 and Dec 31 is next to Jan 1
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0).astype("float32")
    out["doy_sin"] = np.sin(2 * np.pi * dayofyear / 366.0).astype("float32")
    out["doy_cos"] = np.cos(2 * np.pi * dayofyear / 366.0).astype("float32")
    return out

def add_building_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create log-scaled floor area and enforce compact building dtypes."""
    out = df.copy(deep=False)
    out["log_square_feet"] = np.log1p(out["square_feet"]).astype("float32")
    out["square_feet"] = out["square_feet"].astype("float32")
    out["site_id"] = out["site_id"].astype("int8")
    out["primary_use"] = out["primary_use"].astype("category")
    return out

def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    # Create HVAC physics weather features and drop raw wind_direction."""
    out = df.copy(deep=False)
    out["cdh"] = np.maximum(out["air_temperature"] - 18.0, 0.0).astype("float32")
    out["hdh"] = np.maximum(18.0 - out["air_temperature"], 0.0).astype("float32")
    out["temp_dew_diff"] = (out["air_temperature"] - out["dew_temperature"]).astype("float32")
    out = out.drop(columns=["wind_direction"], errors="ignore")
    return out

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all stateless time, building, and weather feature transformations."""
    out = df.copy(deep=False)
    out = add_time_features(out)
    out = add_building_features(out)
    out = add_weather_features(out)
    assert len(out) == len(df)
    return out


def split_X_y_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate safe input features ``X``, target ``y``, and building ``groups``."""
    y = df[TARGET_COL]
    groups = df[GROUP_COL]
    X = df.drop(
        columns=[
            TARGET_COL,
            GROUP_COL,
            TIME_COL,
            "meter",
            *LEAKAGE_COLS,
            "wind_direction",
            "square_feet",
        ],
        errors="ignore",
    )
    forbidden = {TARGET_COL, GROUP_COL, TIME_COL, "meter", *LEAKAGE_COLS}
    assert forbidden.isdisjoint(X.columns), f"Leakage columns in X: {forbidden & set(X.columns)}"
    return X, y, groups


def feature_changelog_df() -> pd.DataFrame:
    """Return the feature creation/modification/removal log as a DataFrame."""
    return pd.DataFrame(FEATURE_CHANGELOG)


def get_feature_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split ``X`` column names into ``(num_cols, cat_cols)`` preserving order."""
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def make_sklearn_preprocessor(
    num_cols: list[str],
    cat_cols: list[str] | None = None,
    *,
    scale: bool = True,
    min_frequency: int | None = 10,
):
    """Fold-safe preprocessor for Ridge (``scale=True``) and RandomForest (``scale=False``).

    Fits median imputation, optional standardization, and one-hot encoding strictly on
    each training fold when wrapped inside an sklearn ``Pipeline``.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = list(CAT_COLS) if cat_cols is None else list(cat_cols)
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(num_cols)),
            ("cat", cat_pipe, cats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_lgbm_preprocessor(
    num_cols: list[str],
    cat_cols: list[str] | None = None,
):
    """Fold-safe preprocessor for LightGBM.

    Keeps numeric NaNs intact for LightGBM's native missing-value splits and encodes
    categorical columns to integer codes (with ``-1`` for unseen/missing categories).
    Returns a pandas DataFrame with original column names for clean SHAP explanations.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder

    cats = list(CAT_COLS) if cat_cols is None else list(cat_cols)
    cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        dtype=np.int32,
    )
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(num_cols)),
            ("cat", cat_encoder, cats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

