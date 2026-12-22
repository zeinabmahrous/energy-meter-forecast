"""Loading, unit conversion and cleaning helpers for the ASHRAE project.

Design rules
------------
* Never impute the target (``meter_reading``). Rows are kept, flagged or dropped.
* Every rule is parameterised and its effect is counted, so the report can quote it.
* Functions are pure (no hidden global state) so notebooks and tests can reuse them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

KBTU_TO_KWH = 0.2931
METER_NAMES = {0: "electricity", 1: "chilledwater", 2: "steam", 3: "hotwater"}
WEATHER_CONTINUOUS = [
    "air_temperature",
    "dew_temperature",
    "sea_level_pressure",
    "wind_speed",
]


def load_raw(nrows: int | None = None, raw_dir: Path = RAW):
    """Read the three training-side files with memory-friendly dtypes."""
    train = pd.read_csv(
        raw_dir / "train.csv",
        nrows=nrows,
        parse_dates=["timestamp"],
        dtype={"building_id": "int16", "meter": "int8", "meter_reading": "float32"},
    )
    buildings = pd.read_csv(
        raw_dir / "building_metadata.csv",
        dtype={"site_id": "int8", "building_id": "int16"},
    )
    weather = pd.read_csv(
        raw_dir / "weather_train.csv",
        parse_dates=["timestamp"],
        dtype={"site_id": "int8"},
    )
    return train, buildings, weather


def load_clean(
    columns: list[str] | None = None,
    meter: int | None = None,
    processed_dir: Path = PROCESSED,
) -> pd.DataFrame:
    """Read the cleaned training parquet, optionally filtered to one meter and specific columns."""
    filters = [("meter", "==", meter)] if meter is not None else None
    return pd.read_parquet(
        processed_dir / "train_clean.parquet",
        columns=columns,
        filters=filters,
    )


def site_of(train: pd.DataFrame, buildings: pd.DataFrame) -> pd.Series:
    """site_id for every row of ``train`` (aligned to train's index)."""
    mapping = buildings.set_index("building_id")["site_id"]
    return train["building_id"].map(mapping)


def convert_units(train: pd.DataFrame, buildings: pd.DataFrame) -> int:
    """Convert site 0 electricity from kBTU to kWh IN PLACE. Returns rows converted.

    Not idempotent: call exactly once per loaded frame.
    """
    sites = site_of(train, buildings)
    unknown = train.loc[sites.isna(), "building_id"].unique()
    if len(unknown):
        raise ValueError(
            f"{len(unknown)} building_id(s) are missing from building_metadata, so their site is "
            f"unknown and the unit conversion cannot be applied: {unknown[:10].tolist()}"
        )
    mask = (train["meter"] == 0) & (sites == 0)
    train.loc[mask, "meter_reading"] = (
        train.loc[mask, "meter_reading"] * np.float32(KBTU_TO_KWH)
    )
    return int(mask.sum())


def zero_run_lengths(
    building_id: np.ndarray,
    meter: np.ndarray,
    timestamp: np.ndarray,
    reading: np.ndarray,
) -> np.ndarray:
    """Length of the consecutive-hour run of zeros each row belongs to (0 if non-zero).

    Inputs must be sorted by (building_id, meter, timestamp). A run is broken by a
    change of series, by a non-zero reading, or by a gap in the hourly timeline.
    """
    n = len(reading)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    is_zero = reading == 0
    hours = timestamp.astype("datetime64[h]").astype("int64")

    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (
        (building_id[1:] != building_id[:-1])
        | (meter[1:] != meter[:-1])
        | (is_zero[1:] != is_zero[:-1])
        | ((hours[1:] - hours[:-1]) != 1)
    )
    run_id = np.cumsum(new_run) - 1
    sizes = np.bincount(run_id)
    out = sizes[run_id].astype(np.int64)
    out[~is_zero] = 0
    return out


def robust_log_z(train: pd.DataFrame, fit_mask: pd.Series | None = None) -> pd.Series:
    """Per-series robust z-score of log1p(reading): (y - median) / (1.4826 * MAD).

    Zero readings are excluded from both the scale estimate and the flagging: seasonal
    zeros (no cooling in winter) are a regime, not an outlier, and would otherwise
    shrink the MAD and make ordinary non-zero readings look extreme. Zeros get NaN.

    ``fit_mask`` limits the median and the MAD to the rows used for fitting (the
    training window); the scale is then applied to every row, so the validation period
    never contributes to the definition of an outlier. Leave it ``None`` only for
    exploratory work, never for a table whose scores will be reported.
    """
    y = np.log1p(train["meter_reading"].astype("float64"))
    y = y.where(train["meter_reading"] > 0)
    keys = [train["building_id"], train["meter"]]

    if fit_mask is None:
        med = y.groupby(keys).transform("median")
        mad = (y - med).abs().groupby(keys).transform("median")
    else:
        fit = y.where(fit_mask)
        frame = pd.DataFrame(
            {"building_id": train["building_id"], "meter": train["meter"], "y": fit}
        )
        stats = frame.groupby(["building_id", "meter"])["y"].agg(
            med="median", mad=lambda s: (s - s.median()).abs().median()
        )
        idx = pd.MultiIndex.from_arrays(keys, names=["building_id", "meter"])
        med = pd.Series(stats["med"].reindex(idx).to_numpy(), index=train.index)
        mad = pd.Series(stats["mad"].reindex(idx).to_numpy(), index=train.index)

    return (y - med) / (1.4826 * mad.replace(0, np.nan))


# Weather timestamps are GMT; meter readings are local time. Subtracting this
# offset puts the weather on the same clock as the readings. Verified on
# weather_train.csv: before the shift the temperature peak ranges over 14-23h
# across sites, after it every site peaks between 14:00 and 16:00.
SITE_UTC_OFFSET: dict[int, int] = {
    0: 4, 1: 0, 2: 7, 3: 4, 4: 7, 5: 0, 6: 4, 7: 4,
    8: 4, 9: 5, 10: 7, 11: 4, 12: 0, 13: 5, 14: 4, 15: 4,
}


def shift_to_local(weather: pd.DataFrame) -> pd.DataFrame:
    """Move weather timestamps from GMT to local time, per site."""
    out = weather.copy()
    offset = out["site_id"].map(SITE_UTC_OFFSET)
    if offset.isna().any():
        unknown = sorted(out.loc[offset.isna(), "site_id"].unique().tolist())
        raise ValueError(
            f"no UTC offset for site(s) {unknown}; add them to SITE_UTC_OFFSET before shifting"
        )
    out["timestamp"] = out["timestamp"] - pd.to_timedelta(offset, unit="h")
    return out


def clean_weather(
    weather: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    max_gap: int = 6,
) -> pd.DataFrame:
    """Shift to local time, then put each site on a complete hourly grid and fill only SHORT gaps.

    The shift happens first, and here rather than after the merge, because the merge
    in notebook 02 joins on (site_id, timestamp): a later shift has already matched
    the wrong hour.

    * temperature / dew point / pressure / wind speed: time interpolation, at most
      ``max_gap`` hours, never extrapolated past the first/last observation.
    * cloud_coverage and wind_direction: forward fill, at most ``max_gap`` hours
      (wind direction is circular, so it must not be linearly interpolated).
    * precip_depth_1_hr: left as is. Inventing rain is worse than a missing value,
      and LightGBM handles NaN natively.
    """
    weather = shift_to_local(weather)

    start = start if start is not None else weather["timestamp"].min()
    end = end if end is not None else weather["timestamp"].max()
    grid = pd.date_range(start, end, freq="h")
    parts = []
    for site, g in weather.groupby("site_id"):
        g = g.drop(columns="site_id").set_index("timestamp").sort_index()
        g = g[~g.index.duplicated(keep="first")].reindex(grid)
        cont = [c for c in WEATHER_CONTINUOUS if c in g.columns]
        g[cont] = g[cont].interpolate(method="time", limit=max_gap, limit_area="inside")
        for col in ("cloud_coverage", "wind_direction"):
            if col in g.columns:
                g[col] = g[col].ffill(limit=max_gap)
        g.insert(0, "site_id", np.int8(site))
        parts.append(g.rename_axis("timestamp").reset_index())
    return pd.concat(parts, ignore_index=True)


def estimate_peak_hour(weather: pd.DataFrame) -> pd.Series:
    """Hour of day at which mean air temperature peaks, per site.

    Local solar-time peaks sit around 14-16h. A site far from that range suggests
    the weather timestamps are not in the same time zone as the meter readings.
    """
    w = weather.dropna(subset=["air_temperature"])
    by_hour = w.groupby(["site_id", w["timestamp"].dt.hour])["air_temperature"].mean()
    return by_hour.groupby(level=0).idxmax().map(lambda t: t[1])
