"""Unit tests for baseline, pipelines, metrics, and GroupKFold CV in src.train."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import build_features, get_feature_columns, split_X_y_groups  # noqa: E402
from src.train import (  # noqa: E402
    cross_validate_model,
    group_mean_baseline_fit,
    group_mean_baseline_predict,
    make_full_regressor,
    rmsle,
    safe_expm1,
    score_predictions,
)


def _synthetic_panel(n_buildings: int = 10, hours_per_building: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    uses = ["Education", "Office", "Healthcare"]
    for b in range(n_buildings):
        use = uses[b % len(uses)]
        site = b % 3
        sqft = float(5_000 + 2_000 * b)
        ts = pd.date_range("2016-06-01", periods=hours_per_building, freq="h")
        temp = 15.0 + 10.0 * np.sin(np.linspace(0, np.pi, hours_per_building))
        reading = np.maximum(0.0, 20.0 + 0.002 * sqft + 2.0 * temp + rng.normal(0, 2.0, hours_per_building))
        for i in range(hours_per_building):
            rows.append(
                {
                    "building_id": np.int16(b),
                    "meter": np.int8(3),
                    "timestamp": ts[i],
                    "meter_reading": np.float32(reading[i]),
                    "outlier_z": np.float32(0.0),
                    "is_outlier": False,
                    "site_id": np.int8(site),
                    "primary_use": use,
                    "square_feet": np.float32(sqft),
                    "year_built": np.float32(1990.0 if b % 2 == 0 else np.nan),
                    "floor_count": np.float32(3.0 if b % 3 == 0 else np.nan),
                    "year_built_missing": b % 2 != 0,
                    "floor_count_missing": b % 3 != 0,
                    "air_temperature": np.float32(temp[i]),
                    "dew_temperature": np.float32(temp[i] - 5.0),
                    "cloud_coverage": np.float32(2.0 if i % 2 == 0 else np.nan),
                    "precip_depth_1_hr": np.float32(0.0),
                    "sea_level_pressure": np.float32(1013.0),
                    "wind_direction": np.float32(180.0),
                    "wind_speed": np.float32(3.0),
                }
            )
    return pd.DataFrame(rows)


def test_safe_expm1_clips_negatives_and_large_values():
    out = safe_expm1(np.array([-5.0, 0.0, np.log1p(50.0), 100.0]))
    assert out[0] == 0.0
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(50.0, rel=1e-5)
    assert np.isfinite(out[3])


def test_score_predictions_exact_zero_on_perfect_preds():
    y = np.array([0.0, 10.0, 100.0])
    g = np.array([1, 1, 2])
    scores = score_predictions(y, y, groups=g)
    assert scores["rmsle"] == pytest.approx(0.0)
    assert scores["macro_building_rmsle"] == pytest.approx(0.0)
    assert scores["rmse"] == pytest.approx(0.0)
    assert scores["mae"] == pytest.approx(0.0)
    assert scores["r2"] == pytest.approx(1.0)
    assert rmsle(y, np.array([-5.0, 10.0, 100.0])) == pytest.approx(0.0)


def test_group_mean_baseline_falls_back_on_unseen_category():
    X_tr = pd.DataFrame({"primary_use": ["Office", "Office"], "hour": [10, 10]})
    y_tr = np.array([2.0, 4.0])
    state = group_mean_baseline_fit(X_tr, y_tr)

    X_va = pd.DataFrame({"primary_use": ["Office", "UnknownUse", "UnknownUse"], "hour": [10, 10, 22]})
    preds = group_mean_baseline_predict(state, X_va)
    assert preds.tolist() == pytest.approx([3.0, 3.0, 3.0])


@pytest.mark.parametrize("model_name", ["baseline", "ridge", "rf"])
def test_cross_validate_model_runs_for_all_candidates(model_name: str):
    df = build_features(_synthetic_panel())
    X, y, groups = split_X_y_groups(df)
    params = {"n_estimators": 5, "max_depth": 4} if model_name == "rf" else None

    res = cross_validate_model(
        X,
        y,
        groups,
        model_name,
        params=params,
        n_splits=3,
        min_frequency=None,
    )
    assert res["model"] == model_name
    assert np.isfinite(res["rmsle_mean"])
    assert np.isfinite(res["macro_building_rmsle_mean"])
    assert res["fit_seconds_mean"] >= 0.0
    assert len(res["complexity"]) >= 1


@pytest.mark.parametrize("model_name", ["ridge", "rf"])
def test_full_regressor_joblib_roundtrip_and_unseen_inputs(tmp_path, model_name: str):
    import joblib

    df = build_features(_synthetic_panel())
    X, y, _ = split_X_y_groups(df)
    num_cols, cat_cols = get_feature_columns(X)
    params = {"n_estimators": 5, "max_depth": 4} if model_name == "rf" else {"alpha": 10.0}

    reg = make_full_regressor(
        model_name, num_cols, cat_cols, params=params, n_train_rows=len(X), min_frequency=None
    )
    reg.fit(X, y.to_numpy(dtype=np.float64))

    model_path = tmp_path / f"{model_name}.joblib"
    joblib.dump(reg, model_path)
    reloaded = joblib.load(model_path)

    # Exact parity after reload
    preds_orig = reg.predict(X.iloc[:5])
    preds_reloaded = reloaded.predict(X.iloc[:5])
    assert np.allclose(preds_orig, preds_reloaded)
    assert np.all(preds_reloaded >= 0.0)

    # Handles unseen category and missing optional metadata without crashing
    edge = X.iloc[:1].copy()
    edge["primary_use"] = pd.Categorical(["BrandNewCategory"])
    edge["year_built"] = np.nan
    edge["floor_count"] = np.nan
    edge_pred = reloaded.predict(edge)
    assert np.isfinite(edge_pred[0]) and edge_pred[0] >= 0.0
