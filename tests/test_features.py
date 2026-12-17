"""Unit tests for stateless feature engineering in src.features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import (  # noqa: E402
    LEAKAGE_COLS,
    add_building_features,
    add_time_features,
    add_weather_features,
    build_features,
    feature_changelog_df,
    get_feature_columns,
    make_lgbm_preprocessor,
    make_sklearn_preprocessor,
    split_X_y_groups,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "building_id": np.array([10, 10, 20], dtype="int16"),
            "meter": np.array([3, 3, 3], dtype="int8"),
            "timestamp": pd.to_datetime(
                ["2016-01-02 00:00", "2016-07-04 14:00", "2016-12-31 23:00"]
            ),
            "meter_reading": np.array([0.0, 25.0, 100.0], dtype="float32"),
            "outlier_z": np.array([np.nan, 0.5, 9.2], dtype="float32"),
            "is_outlier": np.array([False, False, True], dtype="bool"),
            "site_id": np.array([1, 1, 2], dtype="int8"),
            "primary_use": pd.Categorical(["Education", "Education", "Office"]),
            "square_feet": np.array([1000.0, 1000.0, 50000.0], dtype="float32"),
            "year_built": np.array([1990.0, 1990.0, np.nan], dtype="float32"),
            "floor_count": np.array([np.nan, np.nan, 5.0], dtype="float32"),
            "year_built_missing": np.array([False, False, True], dtype="bool"),
            "floor_count_missing": np.array([True, True, False], dtype="bool"),
            "air_temperature": np.array([10.0, 30.0, np.nan], dtype="float32"),
            "dew_temperature": np.array([8.0, 20.0, 5.0], dtype="float32"),
            "cloud_coverage": np.array([np.nan, 2.0, 0.0], dtype="float32"),
            "precip_depth_1_hr": np.array([np.nan, 0.0, 1.0], dtype="float32"),
            "sea_level_pressure": np.array([1015.0, 1010.0, np.nan], dtype="float32"),
            "wind_direction": np.array([180.0, 350.0, 10.0], dtype="float32"),
            "wind_speed": np.array([3.0, 2.0, 4.0], dtype="float32"),
        }
    )


def test_add_time_features_extracts_calendar_and_cyclical():
    out = add_time_features(_sample_frame())
    assert out["hour"].tolist() == [0, 14, 23]
    assert out["month"].tolist() == [1, 7, 12]
    # 2016-01-02 is Saturday (weekend), 2016-07-04 is Monday (weekday), 2016-12-31 is Saturday
    assert out["is_weekend"].tolist() == [1, 0, 1]
    assert out["hour_sin"].iloc[0] == pytest.approx(0.0, abs=1e-5)
    assert out["hour_cos"].iloc[0] == pytest.approx(1.0, abs=1e-5)


def test_add_building_features_logs_area_and_keeps_sparse_meta():
    out = add_building_features(_sample_frame())
    assert out["log_square_feet"].iloc[0] == pytest.approx(np.log1p(1000.0), rel=1e-5)
    assert str(out["primary_use"].dtype) == "category"
    for kept in ("year_built", "floor_count", "year_built_missing", "floor_count_missing"):
        assert kept in out.columns


def test_add_weather_features_physics_and_nan_propagation():
    out = add_weather_features(_sample_frame())
    assert "wind_direction" not in out.columns
    # Row 0: temp=10 -> cdh=0, hdh=8, diff=2
    assert out["cdh"].iloc[0] == pytest.approx(0.0)
    assert out["hdh"].iloc[0] == pytest.approx(8.0)
    assert out["temp_dew_diff"].iloc[0] == pytest.approx(2.0)
    # Row 1: temp=30 -> cdh=12, hdh=0, diff=10
    assert out["cdh"].iloc[1] == pytest.approx(12.0)
    assert out["hdh"].iloc[1] == pytest.approx(0.0)
    assert out["temp_dew_diff"].iloc[1] == pytest.approx(10.0)
    # Row 2: air_temperature is NaN -> derived weather features stay NaN
    assert np.isnan(out["cdh"].iloc[2])
    assert np.isnan(out["hdh"].iloc[2])
    assert np.isnan(out["temp_dew_diff"].iloc[2])


def test_build_and_split_removes_all_leakage_and_preserves_rows():
    df = _sample_frame()
    feat_df = build_features(df)
    assert len(feat_df) == len(df)

    X, y, groups = split_X_y_groups(feat_df)
    assert len(X) == len(y) == len(groups) == len(df)
    for col in ("meter_reading", "building_id", "timestamp", "meter", "square_feet", *LEAKAGE_COLS):
        assert col not in X.columns
    assert groups.tolist() == [10, 10, 20]
    assert y.tolist() == [0.0, 25.0, 100.0]


def test_sklearn_preprocessor_imputes_scales_and_handles_unknown_categories():
    X, _, _ = split_X_y_groups(build_features(_sample_frame()))
    num_cols, cat_cols = get_feature_columns(X)

    prep = make_sklearn_preprocessor(num_cols, cat_cols, scale=True, min_frequency=None)
    Xt_train = prep.fit_transform(X.iloc[:2])
    assert not np.isnan(Xt_train).any()

    # Row 2 has NaN air_temperature/sea_level_pressure and an unseen category ("Office", site 2)
    Xt_val = prep.transform(X.iloc[2:])
    assert not np.isnan(Xt_val).any()
    assert Xt_val.shape[1] == Xt_train.shape[1]


def test_lgbm_preprocessor_preserves_nans_and_encodes_unseen_as_minus_one():
    X, _, _ = split_X_y_groups(build_features(_sample_frame()))
    num_cols, cat_cols = get_feature_columns(X)

    prep = make_lgbm_preprocessor(num_cols, cat_cols)
    prep.fit(X.iloc[:2])
    Xt_val = prep.transform(X.iloc[2:])

    # Preserves original column names and keeps numeric NaNs intact
    assert list(Xt_val.columns) == num_cols + cat_cols
    assert np.isnan(Xt_val["air_temperature"].iloc[0])
    # Unseen category ("Office") and unseen site (2) safely map to -1
    assert Xt_val["primary_use"].iloc[0] == -1
    assert Xt_val["site_id"].iloc[0] == -1


def test_feature_changelog_has_required_columns():
    df = feature_changelog_df()
    assert {"feature", "action", "reason"}.issubset(df.columns)
    assert len(df) >= 5
