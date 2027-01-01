"""Forecast service and model-integration adapter for the Streamlit app.

Designed to run standalone with an EDA-calibrated demo forecaster while
trained models (Step 05) and SHAP explanations (Step 07) are still in progress,
and to load saved pipelines automatically once placed in ``models/``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PRIMARY_USES: tuple[str, ...] = (
    "Education",
    "Office",
    "Entertainment/public assembly",
    "Public services",
    "Lodging/residential",
    "Other",
    "Healthcare",
    "Parking",
    "Warehouse/storage",
    "Manufacturing/industrial",
    "Retail",
    "Services",
    "Technology/science",
    "Food sales and service",
    "Utility",
    "Religious worship",
)

# Physical units per ASHRAE meter code (meters must never be summed across types).
METER_SPECS: dict[str, dict[str, Any]] = {
    "Electricity": {
        "code": 0,
        "unit": "kWh",
        "default_price": 0.12,
        "description": "Building electrical load (site 0 converted from kBTU to kWh).",
    },
    "Chilled water": {
        "code": 1,
        "unit": "ton-hours",
        "default_price": None,
        "description": "Space cooling load; peaks sharply in summer and warm weather.",
    },
    "Steam": {
        "code": 2,
        "unit": "kBTU",
        "default_price": None,
        "description": "District/central steam heating; highest in winter.",
    },
    "Hot water": {
        "code": 3,
        "unit": "kBTU",
        "default_price": None,
        "description": "Domestic and space heating hot water; peaks in cold weather.",
    },
}

# Relative intensity multipliers inspired by ASHRAE EDA findings (kWh/sq ft scale).
_USE_MULTIPLIER: dict[str, float] = {
    "Utility": 2.40,
    "Healthcare": 1.85,
    "Technology/science": 1.65,
    "Food sales and service": 1.55,
    "Manufacturing/industrial": 1.35,
    "Education": 1.15,
    "Office": 1.05,
    "Lodging/residential": 0.95,
    "Entertainment/public assembly": 0.95,
    "Public services": 0.90,
    "Retail": 0.88,
    "Services": 0.85,
    "Other": 0.80,
    "Warehouse/storage": 0.50,
    "Religious worship": 0.45,
    "Parking": 0.25,
}

_USE_PROFILES: dict[str, tuple[str, str]] = {
    "Education": ("campus", "Daytime occupancy ramp (08:00–17:00), clear weekend drop, and cooling-driven peak."),
    "Office": ("tower", "HVAC-driven midday peak (13:00–17:00) with steep drop after business hours."),
    "Entertainment/public assembly": ("public", "Event-driven occupancy spikes with strong afternoon and evening cooling loads."),
    "Public services": ("public", "Steady civic operating hours with moderate weekday-to-weekend contrast."),
    "Lodging/residential": ("lodging", "Continuous evening/morning baseload with softer midday peak variation."),
    "Other": ("tower", "Mixed-use commercial profile driven by floor area and local temperature swings."),
    "Healthcare": ("healthcare", "High 24/7 baseload (80%+) with minimal weekend reduction."),
    "Parking": ("parking", "Low-intensity lighting & ventilation profile; minimal seasonal HVAC sensitivity."),
    "Warehouse/storage": ("industrial", "Low envelope intensity; suited for off-peak load shifting and BESS."),
    "Manufacturing/industrial": ("industrial", "Process-heavy load profile; strong candidate for peak demand shaving."),
    "Retail": ("public", "Extended daytime and weekend retail hours with steady cooling and lighting loads."),
    "Services": ("tower", "Commercial service schedule peaking mid-afternoon on weekdays."),
    "Technology/science": ("healthcare", "High-density lab/IT equipment baseload with sustained cooling demand."),
    "Food sales and service": ("public", "Refrigeration baseload plus high daytime kitchen and HVAC loads."),
    "Utility": ("industrial", "Central plant / high-intensity utility infrastructure with strong seasonal swings."),
    "Religious worship": ("campus", "Intermittent assembly spikes with low baseline load outside service hours."),
}


def get_building_profile(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return architectural archetype, EDA intensity multiplier, and summary metadata."""
    merged = {**default_inputs(), **inputs}
    primary_use = str(merged["primary_use"])
    meter = str(merged["meter"])
    archetype, tagline = _USE_PROFILES.get(
        primary_use,
        ("tower", "Commercial building profile driven by weather and occupancy schedule."),
    )
    return {
        "primary_use": primary_use,
        "archetype": archetype,
        "tagline": tagline,
        "intensity": _USE_MULTIPLIER.get(primary_use, 1.0),
        "meter": meter,
        "unit": meter_unit(meter),
        "site_id": int(merged["site_id"]),
        "square_feet": int(merged["square_feet"]),
        "year_built": merged.get("year_built"),
        "floor_count": merged.get("floor_count"),
    }

# Monthly seasonal factors (index 1..12) calibrated to EDA findings.
_SEASONAL_FACTOR: dict[str, tuple[float, ...]] = {
    "Electricity": (0.98, 0.96, 0.95, 0.94, 0.97, 1.03, 1.07, 1.07, 1.02, 0.97, 0.96, 0.98),
    "Chilled water": (0.29, 0.32, 0.48, 0.72, 1.08, 1.56, 1.88, 1.96, 1.52, 0.96, 0.52, 0.33),
    "Steam": (1.72, 1.58, 1.28, 0.92, 0.62, 0.45, 0.42, 0.44, 0.55, 0.88, 1.26, 1.62),
    "Hot water": (1.78, 1.64, 1.32, 0.90, 0.58, 0.40, 0.36, 0.38, 0.52, 0.86, 1.30, 1.68),
}


@dataclass(frozen=True)
class ForecastResult:
    """Container for a 24-hour forecast and its feature-level drivers."""

    hourly: pd.DataFrame
    contributions: dict[str, float]
    unit: str
    meter: str
    is_demo: bool
    model_label: str


def default_inputs() -> dict[str, Any]:
    """Return a complete, valid input dictionary matching the model feature schema."""
    return {
        "site_id": 0,
        "primary_use": "Education",
        "meter": "Electricity",
        "square_feet": 50_000,
        "year_built": 1990,
        "floor_count": 3,
        "forecast_date": date(2016, 7, 15),
        "local_hour": 14,
        "is_weekend": False,
        "air_temperature": 25.0,
        "dew_temperature": 14.0,
        "wind_speed": 3.0,
        "cloud_coverage": 3,
        "sea_level_pressure": 1015.0,
        "precip_depth_1_hr": 0.0,
    }


def meter_unit(meter: str) -> str:
    """Return the physical measurement unit for a meter name."""
    return METER_SPECS.get(meter, METER_SPECS["Electricity"])["unit"]


def inspect_artifacts(root: Path = ROOT) -> dict[str, Any]:
    """Check which team artifacts (models, EDA reports, figures) exist on disk."""
    models_dir = root / "models"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"

    model_exts = {".joblib", ".pkl"}
    model_files = sorted(
        p for p in models_dir.glob("*") if p.is_file() and p.suffix.lower() in model_exts
    ) if models_dir.exists() else []

    image_exts = {".png", ".jpg", ".jpeg"}
    top_figures = sorted(
        p for p in figures_dir.glob("*") if p.is_file() and p.suffix.lower() in image_exts
    ) if figures_dir.exists() else []

    deep_dir = figures_dir / "deep_dive"
    deep_figures = sorted(
        p for p in deep_dir.glob("*") if p.is_file() and p.suffix.lower() in image_exts
    ) if deep_dir.exists() else []

    return {
        "has_trained_model": len(model_files) > 0,
        "model_files": [p.name for p in model_files],
        "top_figures": top_figures,
        "deep_figures": deep_figures,
        "figure_count": len(top_figures) + len(deep_figures),
        "has_eda_findings": (reports_dir / "eda_findings.md").exists(),
        "has_data_report": (reports_dir / "data_report.md").exists(),
        "has_feature_ablation": (reports_dir / "feature_ablation.json").exists(),
    }


def _parse_date(value: Any) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()


def build_24h_feature_frame(inputs: dict[str, Any]) -> pd.DataFrame:
    """Build a 24-hour feature DataFrame aligned with ``src/features.py``.

    Each row represents one hour (00:00..23:00) on ``forecast_date`` so a trained
    pipeline from Step 05 can score it directly.
    """
    merged = {**default_inputs(), **inputs}
    fdate = _parse_date(merged["forecast_date"])
    timestamps = pd.date_range(f"{fdate.isoformat()} 00:00:00", periods=24, freq="h")

    year_built = merged.get("year_built")
    floor_count = merged.get("floor_count")
    cloud_cov = merged.get("cloud_coverage")
    precip = merged.get("precip_depth_1_hr")
    pressure = merged.get("sea_level_pressure")
    wind_speed = merged.get("wind_speed")
    air_temp = float(merged["air_temperature"])
    dew_temp = float(merged["dew_temperature"])
    sq_ft = float(merged["square_feet"])

    hour = timestamps.hour.astype("int8")
    dayofweek = np.int8(fdate.weekday())
    dayofyear = np.int16(fdate.timetuple().tm_yday)
    month = np.int8(fdate.month)
    is_weekend = np.int8(1 if merged.get("is_weekend", fdate.weekday() >= 5) else 0)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "site_id": np.full(24, int(merged["site_id"]), dtype="int8"),
            "primary_use": pd.Categorical([merged["primary_use"]] * 24, categories=list(PRIMARY_USES)),
            "square_feet": np.full(24, sq_ft, dtype="float32"),
            "log_square_feet": np.full(24, np.log1p(sq_ft), dtype="float32"),
            "year_built": np.full(24, np.nan if year_built is None else float(year_built), dtype="float32"),
            "floor_count": np.full(24, np.nan if floor_count is None else float(floor_count), dtype="float32"),
            "year_built_missing": np.full(24, year_built is None, dtype=bool),
            "floor_count_missing": np.full(24, floor_count is None, dtype=bool),
            "air_temperature": np.full(24, air_temp, dtype="float32"),
            "dew_temperature": np.full(24, dew_temp, dtype="float32"),
            "cloud_coverage": np.full(24, np.nan if cloud_cov is None else float(cloud_cov), dtype="float32"),
            "precip_depth_1_hr": np.full(24, np.nan if precip is None else float(precip), dtype="float32"),
            "sea_level_pressure": np.full(24, np.nan if pressure is None else float(pressure), dtype="float32"),
            "wind_speed": np.full(24, np.nan if wind_speed is None else float(wind_speed), dtype="float32"),
            "cdh": np.full(24, max(air_temp - 18.0, 0.0), dtype="float32"),
            "hdh": np.full(24, max(18.0 - air_temp, 0.0), dtype="float32"),
            "temp_dew_diff": np.full(24, air_temp - dew_temp, dtype="float32"),
            "hour": hour,
            "dayofweek": np.full(24, dayofweek, dtype="int8"),
            "is_weekend": np.full(24, is_weekend, dtype="int8"),
            "month": np.full(24, month, dtype="int8"),
            "dayofyear": np.full(24, dayofyear, dtype="int16"),
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype("float32"),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype("float32"),
            "doy_sin": np.full(24, np.sin(2.0 * np.pi * dayofyear / 366.0), dtype="float32"),
            "doy_cos": np.full(24, np.cos(2.0 * np.pi * dayofyear / 366.0), dtype="float32"),
        }
    )


# --------------------------------------------------------------------------- #
# Loading the trained pipelines (models/model_meter_{0..3}_*.joblib)
# --------------------------------------------------------------------------- #
METER_FILES: dict[str, str] = {
    "Electricity": "model_meter_0_electricity.joblib",
    "Chilled water": "model_meter_1_chilledwater.joblib",
    "Steam": "model_meter_2_steam.joblib",
    "Hot water": "model_meter_3_hotwater.joblib",
}


def _find_saved_model(meter: str, models_dir: Path) -> Path | None:
    """Return the saved pipeline file for a meter, or None if it is missing."""
    path = models_dir / METER_FILES.get(meter, "")
    return path if path.exists() else None


def _ensure_unpickle_helpers() -> None:
    """Saved pipelines reference ``src.train.safe_expm1``.

    If the local ``src/train.py`` is older and does not define it, define it here
    so the pipeline can be unpickled without touching teammates' files.
    """
    import src.train as train_module

    if not hasattr(train_module, "safe_expm1"):

        def safe_expm1(z):
            return np.expm1(np.clip(z, -1.0, 20.0)).clip(min=0.0)

        train_module.safe_expm1 = safe_expm1


@lru_cache(maxsize=4)
def _load_pipeline(path_str: str):
    """Open a saved pipeline once and keep it in memory."""
    import joblib

    _ensure_unpickle_helpers()
    return joblib.load(path_str)


def _try_predict_with_saved_model(
    model_path: Path, feature_df: pd.DataFrame
) -> np.ndarray | None:
    """Predict with a saved pipeline.

    The saved pipelines already apply expm1 internally (TransformedTargetRegressor),
    so no second inverse transform is applied here.
    """
    try:
        pipeline = _load_pipeline(str(model_path))
        drop_cols = [c for c in ("timestamp", "square_feet") if c in feature_df.columns]
        X = feature_df.drop(columns=drop_cols)
        if hasattr(pipeline, "feature_names_in_"):
            X = X[list(pipeline.feature_names_in_)]
        pred = np.asarray(pipeline.predict(X), dtype=np.float64)
        return np.clip(pred, 0.0, None)
    except Exception as exc:
        print(f"[MODEL ERROR] {model_path.name}: {exc}")
        return None


# --------------------------------------------------------------------------- #
# Saved reports: model manifest, holdout evaluation and SHAP summaries
# --------------------------------------------------------------------------- #
MANIFEST_PATH = REPORTS_DIR / "model_manifest.json"
EVAL_PATH = REPORTS_DIR / "evaluation_results.json"
XAI_PATH = REPORTS_DIR / "xai_summary.json"

_MANIFEST_KEY: dict[str, str] = {
    "Electricity": "electricity",
    "Chilled water": "chilledwater",
    "Steam": "steam",
    "Hot water": "hotwater",
}


def _read_json(path: Path) -> dict | None:
    """Read a JSON file (UTF-8, with or without BOM). Returns None if unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"[REPORTS] could not read {path.name}: {exc}")
        return None


def load_meter_info(meter: str) -> dict[str, Any] | None:
    """Allowed sites/uses and CV scores for a meter, from reports/model_manifest.json."""
    data = _read_json(MANIFEST_PATH)
    if not data:
        return None
    try:
        m = data["meters"][_MANIFEST_KEY[meter]]
        return {
            "sites": m["allowed_site_id"],
            "uses": m["allowed_primary_use"],
            "rmsle": m["cv_metrics"]["rmsle_mean"],
            "r2": m["cv_metrics"]["r2_mean"],
            "model": m["selected_label"],
        }
    except Exception as exc:
        print(f"[MANIFEST] unexpected structure: {exc}")
        return None


def load_holdout_info(meter: str) -> dict[str, Any] | None:
    """Final test results on the held-out buildings (reports/evaluation_results.json)."""
    data = _read_json(EVAL_PATH)
    if not data:
        return None
    m = data.get(_MANIFEST_KEY.get(meter, ""))
    if not m:
        return None
    return {
        "rmsle": m["holdout"]["rmsle"],
        "r2": m["holdout"]["r2"],
        "within2": m["share_within_factor_2"],
        "q10": m["residual_q10_q90_log"][0],
        "q90": m["residual_q10_q90_log"][1],
        "buildings": m["buildings"],
    }


def load_shap_shares(meter: str, top: int = 8) -> dict[str, float] | None:
    """Share of total SHAP importance per feature (reports/xai_summary.json), largest first."""
    data = _read_json(XAI_PATH)
    if not data:
        return None
    m = data.get(_MANIFEST_KEY.get(meter, ""))
    if not m:
        return None
    return dict(list(m["importance_share_pct"].items())[:top])


def add_uncertainty_band(hourly_df: pd.DataFrame, q10: float, q90: float) -> pd.DataFrame:
    """Add low/high columns using the 10th/90th percentile of holdout log errors."""
    out = hourly_df.copy()
    base = np.log1p(out["value"].to_numpy(dtype=np.float64))
    out["low"] = np.clip(np.expm1(base + q10), 0.0, None)
    out["high"] = np.expm1(base + q90)
    return out


def _demo_forecast_values(inputs: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    """EDA-calibrated fallback forecast while trained models are not yet saved."""
    merged = {**default_inputs(), **inputs}
    meter = str(merged["meter"])
    fdate = _parse_date(merged["forecast_date"])
    month_idx = fdate.month - 1

    sq_ft = float(merged["square_feet"])
    use_mult = _USE_MULTIPLIER.get(str(merged["primary_use"]), 1.0)
    season_mult = _SEASONAL_FACTOR.get(meter, _SEASONAL_FACTOR["Electricity"])[month_idx]

    meter_base_scale = {
        "Electricity": 0.0022,
        "Chilled water": 0.0026,
        "Steam": 0.0045,
        "Hot water": 0.0032,
    }.get(meter, 0.0022)
    base = sq_ft * meter_base_scale * use_mult

    air_temp = float(merged["air_temperature"])
    dew_temp = float(merged["dew_temperature"])
    wind_raw = merged.get("wind_speed")
    cloud_raw = merged.get("cloud_coverage")
    wind_speed = 0.0 if wind_raw is None else float(wind_raw)
    cloud_cov = 0.0 if cloud_raw is None else float(cloud_raw)
    cdh = max(air_temp - 18.0, 0.0)
    hdh = max(18.0 - air_temp, 0.0)
    year_built = merged.get("year_built")
    age_delta = (2000 - int(year_built)) if year_built is not None else 10
    is_weekend = bool(merged.get("is_weekend", fdate.weekday() >= 5))

    if meter == "Chilled water":
        temp_impact = (cdh * 0.095 - hdh * 0.035) * base
    elif meter in {"Steam", "Hot water"}:
        temp_impact = (hdh * 0.085 - cdh * 0.025) * base
    else:
        temp_impact = (cdh * 0.028 + hdh * 0.012) * base

    humidity_proxy = max(0.0, 15.0 - max(air_temp - dew_temp, 0.0))
    contributions = {
        "Temperature (CDH/HDH)": float(temp_impact),
        "Seasonality (month)": float((season_mult - 1.0) * base * 0.65),
        "Dew point / humidity": float(humidity_proxy * base * 0.006),
        "Wind speed": float(-wind_speed * base * 0.005),
        "Cloud coverage": float(cloud_cov * base * 0.004),
        "Building age": float(age_delta * base * 0.0025),
        "Weekend schedule": float(-0.16 * base if is_weekend else 0.05 * base),
    }

    level = max(base + sum(contributions.values()), 0.0)
    hours = np.arange(24, dtype=np.float64)

    if merged["primary_use"] in {"Lodging/residential", "Healthcare"}:
        daily_shape = 0.82 + 0.28 * np.exp(-((hours - 15.0) ** 2) / 36.0)
    elif is_weekend:
        daily_shape = 0.72 + 0.30 * np.exp(-((hours - 14.0) ** 2) / 28.0)
    else:
        daily_shape = 0.68 + 0.52 * np.exp(-((hours - 14.5) ** 2) / 22.0)

    values = np.clip(level * daily_shape, 0.0, None)
    return values, contributions


def predict_24h(inputs: dict[str, Any], models_dir: Path = MODELS_DIR) -> ForecastResult:
    """Produce a 24-hour forecast using a saved model if present, else demo fallback."""
    merged = {**default_inputs(), **inputs}
    meter = str(merged["meter"])
    unit = meter_unit(meter)
    feature_df = build_24h_feature_frame(merged)

    model_path = _find_saved_model(meter, models_dir)
    if model_path is not None:
        preds = _try_predict_with_saved_model(model_path, feature_df)
        if preds is not None:
            _, approx_contrib = _demo_forecast_values(merged)
            hourly = pd.DataFrame(
                {
                    "hour": np.arange(24, dtype=int),
                    "value": preds,
                    "unit": unit,
                }
            )
            return ForecastResult(
                hourly=hourly,
                contributions=approx_contrib,
                unit=unit,
                meter=meter,
                is_demo=False,
                model_label=f"Saved model ({model_path.name})",
            )

    values, contributions = _demo_forecast_values(merged)
    hourly = pd.DataFrame(
        {
            "hour": np.arange(24, dtype=int),
            "value": values,
            "unit": unit,
        }
    )
    return ForecastResult(
        hourly=hourly,
        contributions=contributions,
        unit=unit,
        meter=meter,
        is_demo=True,
        model_label="Demo value, not a real prediction",
    )


def predict_hour(inputs: dict[str, Any], models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Single-hour prediction entry point.

    Returns a dummy/demo value clearly labeled ``Demo value, not a real prediction``
    until a trained model pipeline is placed in ``models/``.
    """
    merged = {**default_inputs(), **inputs}
    local_hour = int(merged.get("local_hour", 14)) % 24
    result = predict_24h(merged, models_dir=models_dir)
    row = result.hourly.loc[result.hourly["hour"] == local_hour].iloc[0]
    return {
        "hour": local_hour,
        "value": float(row["value"]),
        "unit": result.unit,
        "meter": result.meter,
        "is_demo": result.is_demo,
        "label": "Demo value, not a real prediction" if result.is_demo else result.model_label,
    }


def compute_hourly_tariffs(
    hourly_df: pd.DataFrame,
    *,
    unit_price: float | None = None,
    tou_config: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Compute hourly unit rates for flat or Time-of-Use (ToU) pricing."""
    hours = hourly_df["hour"].to_numpy(dtype=int)
    if tou_config and tou_config.get("enabled"):
        p_start = int(tou_config.get("peak_start", 13))
        p_end = int(tou_config.get("peak_end", 18))
        peak_rate = float(tou_config.get("peak_rate", 0.22))
        offpeak_rate = float(tou_config.get("offpeak_rate", 0.09))
        in_peak = (hours >= p_start) & (hours <= p_end)
        return np.where(in_peak, peak_rate, offpeak_rate)
    if unit_price is not None and unit_price > 0:
        return np.full(len(hours), float(unit_price), dtype=np.float64)
    return None


def compute_grid_kpis(
    hourly_df: pd.DataFrame,
    *,
    meter: str,
    unit: str,
    unit_price: float | None = None,
    tou_config: dict[str, Any] | None = None,
    co2_factor: float = 0.40,
) -> dict[str, Any]:
    """Compute grid-modernization & sustainability KPIs from a 24h profile."""
    vals = hourly_df["value"].to_numpy(dtype=np.float64)
    hours = hourly_df["hour"].to_numpy(dtype=int)

    total = float(vals.sum())
    peak = float(vals.max()) if len(vals) else 0.0
    peak_hour = int(hours[int(np.argmax(vals))]) if len(vals) else 0
    avg = float(vals.mean()) if len(vals) else 0.0
    load_factor = (avg / peak) if peak > 0 else 0.0
    peak_to_avg = (peak / avg) if avg > 0 else 0.0

    p_start = int(tou_config.get("peak_start", 13)) if tou_config else 13
    p_end = int(tou_config.get("peak_end", 18)) if tou_config else 18
    peak_mask = (hours >= p_start) & (hours <= p_end)
    peak_window_share = (float(vals[peak_mask].sum()) / total * 100.0) if total > 0 else 0.0

    # Cheapest / lowest-load 4 hours for flexible operations
    rates = compute_hourly_tariffs(hourly_df, unit_price=unit_price, tou_config=tou_config)
    if rates is not None and tou_config and tou_config.get("enabled"):
        # Rank primarily by tariff rate, then by base load
        order = np.lexsort((vals, rates))
        daily_cost = float(np.sum(vals * rates))
    else:
        order = np.argsort(vals)
        daily_cost = float(total * unit_price) if (unit_price is not None and unit_price > 0) else None

    cheapest_hours = sorted(int(hours[i]) for i in order[:4])
    co2_kg = float(total * co2_factor) if (meter == "Electricity" and co2_factor > 0) else None

    return {
        "total": total,
        "peak": peak,
        "peak_hour": peak_hour,
        "average": avg,
        "load_factor": load_factor,
        "peak_to_avg": peak_to_avg,
        "peak_window_share_pct": peak_window_share,
        "cheapest_hours": cheapest_hours,
        "daily_cost": daily_cost,
        "co2_kg": co2_kg,
        "unit": unit,
    }


def compute_window_breakdown(
    hourly_df: pd.DataFrame,
    *,
    peak_start: int = 13,
    peak_end: int = 18,
) -> dict[str, float]:
    """Split 24h energy total into Peak, Mid-day/Shoulder, and Off-peak windows."""
    hours = hourly_df["hour"].to_numpy(dtype=int)
    vals = hourly_df["value"].to_numpy(dtype=np.float64)

    peak_mask = (hours >= peak_start) & (hours <= peak_end)
    day_mask = ((hours >= 7) & (hours <= 21)) & (~peak_mask)
    offpeak_mask = ~(peak_mask | day_mask)

    return {
        "Peak": float(vals[peak_mask].sum()),
        "Mid-day": float(vals[day_mask].sum()),
        "Off-peak": float(vals[offpeak_mask].sum()),
    }


def simulate_peak_shaving(
    hourly_df: pd.DataFrame,
    *,
    shift_pct: float = 20.0,
    battery_kwh: float = 0.0,
    peak_start: int = 13,
    peak_end: int = 18,
    charge_start: int = 1,
    charge_end: int = 6,
    unit_price: float | None = None,
    tou_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate peak-shaving / battery load-shifting across a 24-hour forecast."""
    vals = hourly_df["value"].to_numpy(dtype=np.float64).copy()
    hours = hourly_df["hour"].to_numpy(dtype=int)

    peak_mask = (hours >= peak_start) & (hours <= peak_end)
    charge_mask = (hours >= charge_start) & (hours <= charge_end)
    if not peak_mask.any() or not charge_mask.any():
        charge_mask = ~peak_mask

    requested_shave = np.zeros_like(vals)
    requested_shave[peak_mask] = vals[peak_mask] * (max(shift_pct, 0.0) / 100.0)
    total_requested = float(requested_shave.sum())

    if battery_kwh > 0 and total_requested > battery_kwh:
        scale = battery_kwh / total_requested
        discharged = requested_shave * scale
    else:
        discharged = requested_shave

    total_shifted = float(discharged.sum())
    # Account for ~92% round-trip efficiency when routing through a battery
    efficiency = 0.92 if battery_kwh > 0 else 1.0
    charge_energy = total_shifted / efficiency if total_shifted > 0 else 0.0

    shaved = vals - discharged
    n_charge = int(charge_mask.sum())
    if n_charge > 0 and charge_energy > 0:
        shaved[charge_mask] += charge_energy / n_charge

    base_peak = float(vals.max())
    new_peak = float(shaved.max())
    peak_reduction_pct = ((base_peak - new_peak) / base_peak * 100.0) if base_peak > 0 else 0.0

    rates = compute_hourly_tariffs(hourly_df, unit_price=unit_price, tou_config=tou_config)
    cost_savings: float | None = None
    if rates is not None:
        base_cost = float(np.sum(vals * rates))
        new_cost = float(np.sum(shaved * rates))
        cost_savings = base_cost - new_cost

    cmp_df = pd.DataFrame(
        {
            "hour": hours,
            "baseline": vals,
            "shaved": shaved,
            "delta": shaved - vals,
            "unit": hourly_df["unit"].iloc[0],
        }
    )
    return {
        "hourly": cmp_df,
        "shifted_energy": total_shifted,
        "base_peak": base_peak,
        "new_peak": new_peak,
        "peak_reduction_pct": peak_reduction_pct,
        "cost_savings": cost_savings,
    }


def evaluate_counterfactual_replay(
    forecast_df: pd.DataFrame,
    actual_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare uploaded 24h actual readings against the counterfactual forecast."""
    df = actual_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "hour" not in df.columns:
        raise ValueError("CSV must contain an 'hour' column (0-23).")

    value_col = next(
        (c for c in ("actual", "meter_reading", "value", "kwh", "reading") if c in df.columns),
        None,
    )
    if value_col is None:
        raise ValueError("CSV must contain an 'actual' (or 'meter_reading' / 'value') column.")

    clean_actual = (
        df[["hour", value_col]]
        .rename(columns={value_col: "actual"})
        .assign(
            hour=lambda d: pd.to_numeric(d["hour"], errors="coerce"),
            actual=lambda d: pd.to_numeric(d["actual"], errors="coerce"),
        )
        .dropna()
    )
    clean_actual["hour"] = clean_actual["hour"].astype(int)
    clean_actual = clean_actual[(clean_actual["hour"] >= 0) & (clean_actual["hour"] <= 23)]
    clean_actual = clean_actual.groupby("hour", as_index=False)["actual"].mean()

    merged = forecast_df[["hour", "value"]].rename(columns={"value": "forecast"}).merge(
        clean_actual, on="hour", how="inner"
    )
    if merged.empty:
        raise ValueError("No valid hourly rows (0-23) matched between CSV and forecast.")

    merged["savings"] = merged["forecast"] - merged["actual"]
    forecast_total = float(merged["forecast"].sum())
    actual_total = float(merged["actual"].sum())
    savings_total = forecast_total - actual_total
    savings_pct = (savings_total / forecast_total * 100.0) if forecast_total > 0 else 0.0

    return {
        "hourly": merged,
        "hours_matched": len(merged),
        "forecast_total": forecast_total,
        "actual_total": actual_total,
        "savings_total": savings_total,
        "savings_pct": savings_pct,
        "peak_forecast": float(merged["forecast"].max()),
        "peak_actual": float(merged["actual"].max()),
    }


def make_sample_actual_replay(forecast_df: pd.DataFrame, reduction_pct: float = 12.0) -> pd.DataFrame:
    """Create a deterministic sample 24h CSV representing post-retrofit meter readings."""
    rng = np.random.default_rng(42)
    factor = 1.0 - (reduction_pct / 100.0) + rng.normal(0.0, 0.02, size=len(forecast_df))
    actual = np.clip(forecast_df["value"].to_numpy(dtype=np.float64) * factor, 0.0, None)
    return pd.DataFrame({"hour": forecast_df["hour"].astype(int), "actual": np.round(actual, 2)})


def compare_scenarios(
    base_inputs: dict[str, Any],
    scenario_inputs: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Compare baseline and scenario 24-hour forecasts."""
    base = predict_24h(base_inputs, models_dir=models_dir)
    scen = predict_24h(scenario_inputs, models_dir=models_dir)

    base_total = float(base.hourly["value"].sum())
    scen_total = float(scen.hourly["value"].sum())
    diff_total = scen_total - base_total
    pct_change = (diff_total / base_total * 100.0) if base_total > 0 else 0.0

    hourly_cmp = pd.DataFrame(
        {
            "hour": base.hourly["hour"],
            "current": base.hourly["value"],
            "scenario": scen.hourly["value"],
            "delta": scen.hourly["value"] - base.hourly["value"],
            "unit": base.unit,
        }
    )
    return {
        "base": base,
        "scenario": scen,
        "base_total": base_total,
        "scenario_total": scen_total,
        "diff_total": diff_total,
        "pct_change": pct_change,
        "hourly": hourly_cmp,
    }