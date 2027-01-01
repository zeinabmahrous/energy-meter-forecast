"""Tests for the Streamlit app (app/forecast_service.py and app/streamlit_app.py).

Run from the project root:
    python -m unittest -v tests/test_app.py

The tests work without trained models or report files: the app falls back to its
demo forecaster and to "not found" messages, so they also run in CI.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.forecast_service import (  # noqa: E402
    METER_SPECS,
    PRIMARY_USES,
    add_uncertainty_band,
    build_24h_feature_frame,
    compute_grid_kpis,
    compute_window_breakdown,
    default_inputs,
    evaluate_counterfactual_replay,
    get_building_profile,
    inspect_artifacts,
    load_holdout_info,
    load_meter_info,
    load_shap_shares,
    make_sample_actual_replay,
    predict_24h,
    predict_hour,
)

# The 25 columns the saved pipelines expect (reports/model_manifest.json).
MODEL_COLUMNS = [
    "site_id", "primary_use", "year_built", "floor_count", "year_built_missing",
    "floor_count_missing", "air_temperature", "cloud_coverage", "dew_temperature",
    "precip_depth_1_hr", "sea_level_pressure", "wind_speed", "hour", "dayofweek",
    "is_weekend", "month", "dayofyear", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "log_square_feet", "cdh", "hdh", "temp_dew_diff",
]

TOU = {"enabled": True, "peak_start": 13, "peak_end": 18, "peak_rate": 0.22, "offpeak_rate": 0.09}


def _hourly(values: np.ndarray | None = None) -> pd.DataFrame:
    if values is None:
        hours = np.arange(24, dtype=float)
        values = 50.0 + 10.0 * np.exp(-((hours - 14.0) ** 2) / 20.0)
    return pd.DataFrame({"hour": np.arange(24), "value": values, "unit": "kWh"})


class TestForecastService(unittest.TestCase):
    def test_meter_units_match_ashrae_specs(self):
        self.assertEqual(METER_SPECS["Electricity"]["unit"], "kWh")
        self.assertEqual(METER_SPECS["Chilled water"]["unit"], "ton-hours")
        self.assertEqual(METER_SPECS["Steam"]["unit"], "kBTU")
        self.assertEqual(METER_SPECS["Hot water"]["unit"], "kBTU")
        self.assertEqual([m["code"] for m in METER_SPECS.values()], [0, 1, 2, 3])

    def test_feature_frame_has_the_25_model_columns(self):
        frame = build_24h_feature_frame(default_inputs())
        self.assertEqual(len(frame), 24)
        model_input = frame.drop(columns=["timestamp", "square_feet"])
        self.assertEqual(sorted(model_input.columns), sorted(MODEL_COLUMNS))
        self.assertEqual(len(model_input.columns), 25)

    def test_feature_values_follow_features_py(self):
        hot = build_24h_feature_frame({**default_inputs(), "air_temperature": 25.0})
        cold = build_24h_feature_frame({**default_inputs(), "air_temperature": 12.0})
        self.assertAlmostEqual(float(hot["cdh"].iloc[0]), 7.0, places=4)
        self.assertAlmostEqual(float(hot["hdh"].iloc[0]), 0.0, places=4)
        self.assertAlmostEqual(float(cold["cdh"].iloc[0]), 0.0, places=4)
        self.assertAlmostEqual(float(cold["hdh"].iloc[0]), 6.0, places=4)
        self.assertEqual(hot["hour"].tolist(), list(range(24)))
        self.assertAlmostEqual(float(hot["log_square_feet"].iloc[0]), float(np.log1p(50_000)), places=3)

    def test_unknown_year_and_floors_become_missing_flags(self):
        frame = build_24h_feature_frame({**default_inputs(), "year_built": None, "floor_count": None})
        self.assertTrue(frame["year_built"].isna().all())
        self.assertTrue(frame["floor_count"].isna().all())
        self.assertTrue(frame["year_built_missing"].all())
        self.assertTrue(frame["floor_count_missing"].all())
        known = build_24h_feature_frame(default_inputs())
        self.assertFalse(known["year_built_missing"].any())

    def test_every_primary_use_has_a_building_profile(self):
        self.assertEqual(len(PRIMARY_USES), 16)
        for use in PRIMARY_USES:
            profile = get_building_profile({"primary_use": use})
            self.assertEqual(profile["primary_use"], use)
            self.assertTrue(profile["archetype"])
            self.assertGreater(profile["intensity"], 0)

    def test_predict_24h_without_models_uses_labelled_demo(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            for meter in METER_SPECS:
                result = predict_24h({**default_inputs(), "meter": meter}, models_dir=Path(empty_dir))
                self.assertTrue(result.is_demo)
                self.assertEqual(len(result.hourly), 24)
                self.assertTrue((result.hourly["value"] >= 0).all())
                self.assertEqual(result.unit, METER_SPECS[meter]["unit"])
                self.assertIn("Demo", result.model_label)

    def test_predict_hour_returns_the_requested_hour(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            row = predict_hour({**default_inputs(), "local_hour": 9}, models_dir=Path(empty_dir))
        self.assertEqual(row["hour"], 9)
        self.assertGreaterEqual(row["value"], 0)

    def test_grid_kpis_with_flat_and_tou_pricing(self):
        df = _hourly()
        flat = compute_grid_kpis(df, meter="Electricity", unit="kWh", unit_price=0.10, co2_factor=0.4)
        self.assertAlmostEqual(flat["daily_cost"], df["value"].sum() * 0.10, places=6)
        self.assertAlmostEqual(flat["co2_kg"], df["value"].sum() * 0.4, places=6)
        self.assertTrue(0 < flat["load_factor"] <= 1)
        self.assertEqual(len(flat["cheapest_hours"]), 4)

        tou = compute_grid_kpis(df, meter="Electricity", unit="kWh", tou_config=TOU)
        hours = df["hour"].to_numpy()
        rates = np.where((hours >= 13) & (hours <= 18), 0.22, 0.09)
        self.assertAlmostEqual(tou["daily_cost"], float(np.sum(df["value"].to_numpy() * rates)), places=6)

    def test_co2_only_for_electricity_and_no_cost_without_price(self):
        steam = compute_grid_kpis(_hourly(), meter="Steam", unit="kBTU", unit_price=None, co2_factor=0.4)
        self.assertIsNone(steam["co2_kg"])
        self.assertIsNone(steam["daily_cost"])

    def test_window_breakdown_adds_up_to_the_daily_total(self):
        df = _hourly()
        parts = compute_window_breakdown(df, peak_start=13, peak_end=18)
        self.assertAlmostEqual(sum(parts.values()), float(df["value"].sum()), places=6)

    def test_counterfactual_csv_replay(self):
        df = _hourly()
        actual = pd.DataFrame({"hour": df["hour"], "actual": df["value"] * 0.9})
        replay = evaluate_counterfactual_replay(df, actual)
        self.assertEqual(replay["hours_matched"], 24)
        self.assertAlmostEqual(replay["savings_pct"], 10.0, places=4)
        with self.assertRaises(ValueError):
            evaluate_counterfactual_replay(df, pd.DataFrame({"x": [1, 2]}))
        with self.assertRaises(ValueError):
            evaluate_counterfactual_replay(df, pd.DataFrame({"hour": [0, 1]}))

    def test_sample_replay_is_synthetic_and_lower_than_forecast(self):
        df = _hourly()
        sample = make_sample_actual_replay(df, reduction_pct=12.0)
        self.assertEqual(len(sample), 24)
        self.assertLess(sample["actual"].sum(), df["value"].sum())

    def test_uncertainty_band_wraps_the_forecast(self):
        banded = add_uncertainty_band(_hourly(), -0.8, 1.1)
        self.assertTrue((banded["low"] >= 0).all())
        self.assertTrue((banded["low"] <= banded["value"]).all())
        self.assertTrue((banded["high"] >= banded["value"]).all())

    def test_report_loaders_never_raise(self):
        for meter in METER_SPECS:
            for loader in (load_meter_info, load_holdout_info, load_shap_shares):
                out = loader(meter)
                self.assertTrue(out is None or isinstance(out, dict))

    def test_app_feature_columns_match_the_trained_model_manifest(self):
        """The dashboard and the saved pipelines must agree on the input schema."""
        manifest = json.loads((ROOT / "reports" / "model_manifest.json").read_text(encoding="utf-8"))
        for meter, entry in manifest["meters"].items():
            self.assertEqual(sorted(entry["feature_columns"]), sorted(MODEL_COLUMNS), meter)

    def test_inspect_artifacts_handles_an_empty_project_folder(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            found = inspect_artifacts(Path(empty_dir))
        self.assertFalse(found["has_trained_model"])
        self.assertEqual(found["model_files"], [])
        self.assertEqual(found["figure_count"], 0)
        self.assertFalse(found["has_eda_findings"])


try:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
except Exception:  # pragma: no cover - streamlit not installed
    HAS_STREAMLIT = False

APP_FILE = str(ROOT / "app" / "streamlit_app.py")
PAGES = ["Overview", "Team", "Forecast", "Reports"]


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is not installed")
class TestStreamlitAppSmoke(unittest.TestCase):
    def test_every_page_renders_without_exceptions(self):
        at = AppTest.from_file(APP_FILE, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        for page in PAGES:
            at.sidebar.radio[0].set_value(page).run()
            self.assertEqual(len(at.exception), 0, f"{page}: {[e.value for e in at.exception]}")

    def test_navigation_pages_are_the_four_dashboard_pages(self):
        at = AppTest.from_file(APP_FILE, default_timeout=60).run()
        self.assertEqual(list(at.sidebar.radio[0].options), PAGES)

    def test_forecast_page_works_for_every_meter(self):
        at = AppTest.from_file(APP_FILE, default_timeout=60).run()
        at.sidebar.radio[0].set_value("Forecast").run()
        for meter in METER_SPECS:
            at.sidebar.selectbox[0].set_value(meter).run()
            self.assertEqual(len(at.exception), 0, f"{meter}: {[e.value for e in at.exception]}")


if __name__ == "__main__":
    unittest.main()