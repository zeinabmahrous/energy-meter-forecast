"""Tests for the cleaning and alignment helpers in src.data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    SITE_UTC_OFFSET,
    clean_weather,
    convert_units,
    estimate_peak_hour,
    robust_log_z,
    shift_to_local,
    site_of,
    zero_run_lengths,
)


def test_zero_run_lengths_marks_full_runs():
    ts = pd.date_range("2016-01-01", periods=6, freq="h")
    reading = np.array([0, 0, 0, 5, 0, 0], dtype="float32")
    runs = zero_run_lengths(
        np.zeros(6, dtype="int16"), np.zeros(6, dtype="int8"),
        ts.values, reading,
    )
    assert runs.tolist() == [3, 3, 3, 0, 2, 2]


def test_zero_run_breaks_on_gap():
    ts = pd.to_datetime(["2016-01-01 00:00", "2016-01-01 01:00", "2016-01-01 05:00"])
    reading = np.zeros(3, dtype="float32")
    runs = zero_run_lengths(
        np.zeros(3, dtype="int16"), np.zeros(3, dtype="int8"), ts.values, reading,
    )
    assert runs.tolist() == [2, 2, 1]


def test_zero_run_separates_series():
    ts = pd.date_range("2016-01-01", periods=4, freq="h")
    building = np.array([1, 1, 2, 2], dtype="int16")
    reading = np.zeros(4, dtype="float32")
    runs = zero_run_lengths(building, np.zeros(4, dtype="int8"), ts.values, reading)
    assert runs.tolist() == [2, 2, 2, 2]


def test_convert_units_only_touches_site_zero_electricity():
    train = pd.DataFrame({
        "building_id": np.array([1, 2, 3], dtype="int16"),
        "meter": np.array([0, 0, 1], dtype="int8"),
        "meter_reading": np.array([100.0, 100.0, 100.0], dtype="float32"),
    })
    buildings = pd.DataFrame({
        "building_id": np.array([1, 2, 3], dtype="int16"),
        "site_id": np.array([0, 1, 0], dtype="int8"),
    })
    n = convert_units(train, buildings)
    assert n == 1
    assert train.loc[0, "meter_reading"] == pytest.approx(29.31, rel=1e-4)
    assert train.loc[1, "meter_reading"] == 100.0
    assert train.loc[2, "meter_reading"] == 100.0


def test_site_of_maps_every_building():
    train = pd.DataFrame({"building_id": np.array([1, 2], dtype="int16")})
    buildings = pd.DataFrame({
        "building_id": np.array([1, 2], dtype="int16"),
        "site_id": np.array([7, 3], dtype="int8"),
    })
    assert site_of(train, buildings).tolist() == [7, 3]


def test_shift_to_local_uses_the_site_offset():
    weather = pd.DataFrame({
        "site_id": np.array([0, 1], dtype="int8"),
        "timestamp": pd.to_datetime(["2016-01-01 12:00", "2016-01-01 12:00"]),
    })
    out = shift_to_local(weather)
    assert out.loc[0, "timestamp"] == pd.Timestamp("2016-01-01 08:00")  # offset 4
    assert out.loc[1, "timestamp"] == pd.Timestamp("2016-01-01 12:00")  # offset 0


def test_every_site_has_an_offset():
    assert sorted(SITE_UTC_OFFSET) == list(range(16))


def test_clean_weather_shifts_before_it_fills():
    ts = pd.date_range("2016-01-01 00:00", periods=24, freq="h")
    weather = pd.DataFrame({
        "site_id": np.array([0] * 24, dtype="int8"),
        "timestamp": ts,
        "air_temperature": np.linspace(10, 20, 24),
    })
    out = clean_weather(weather, max_gap=6)
    # site 0 is UTC+4, so the local grid starts four hours earlier
    assert out["timestamp"].min() == pd.Timestamp("2015-12-31 20:00")


def test_estimate_peak_hour_finds_the_afternoon():
    ts = pd.date_range("2016-01-01", periods=48, freq="h")
    hours = ts.hour.to_numpy()
    # temperature peaks at 15:00 local
    temp = 20 - np.abs(hours - 15)
    weather = pd.DataFrame({
        "site_id": np.array([0] * 48, dtype="int8"),
        "timestamp": ts,
        "air_temperature": temp.astype("float64"),
    })
    peak = estimate_peak_hour(weather)
    assert int(peak.loc[0]) == 15


def test_robust_log_z_ignores_zeros():
    # a steady series with one spike; zeros are excluded from the scale estimate
    train = pd.DataFrame({
        "building_id": np.array([1] * 7, dtype="int16"),
        "meter": np.array([0] * 7, dtype="int8"),
        "meter_reading": np.array([0, 10, 11, 12, 13, 10, 5000], dtype="float32"),
    })
    z = robust_log_z(train)
    assert np.isnan(z.iloc[0])          # zeros are a regime, not an outlier
    assert abs(z.iloc[6]) > 8           # the spike is flagged
    assert abs(z.iloc[1:6]).max() < 3   # ordinary readings are not


def test_robust_log_z_is_nan_when_the_series_is_flat():
    train = pd.DataFrame({
        "building_id": np.array([1] * 4, dtype="int16"),
        "meter": np.array([0] * 4, dtype="int8"),
        "meter_reading": np.array([5, 5, 5, 5], dtype="float32"),
    })
    # MAD is zero, so there is no scale to standardise against: nothing is flagged
    assert robust_log_z(train).isna().all()
