"""Step A: build the cleaned table for the 290 HOLDOUT buildings only.

Why only holdout? The models never saw these buildings, so they are the honest
test set for Evaluation (06) and Explainable AI (07). Cleaning only 290 buildings
is much faster and lighter on RAM than cleaning all 1,449.

The cleaning rules are EXACTLY the ones in notebooks/02_cleaning.ipynb
(same functions from src/data.py, same parameters).

Run from the project root:   python -m src.holdout
Output:                      data/processed/holdout_clean.parquet
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data import (
    PROCESSED,
    RAW,
    clean_weather,
    convert_units,
    load_raw,
    robust_log_z,
    zero_run_lengths,
)

# ---- same parameters as notebook 02 ----
MIN_ZERO_RUN_ELECTRIC = 24
OUTLIER_Z = 8.0
MAX_WEATHER_GAP = 6
VALIDATION_START = "2016-09-01"

SPLIT_PATH = ROOT / "reports" / "building_split.json"
OUT_PATH = PROCESSED / "holdout_clean.parquet"


def main() -> None:
    t0 = time.time()

    # 1) check the files exist, with a friendly message
    for name in ("train.csv", "building_metadata.csv", "weather_train.csv"):
        if not (RAW / name).exists():
            sys.exit(f"ERROR: {RAW / name} not found. Put the 3 Kaggle files inside data/raw/")
    if not SPLIT_PATH.exists():
        sys.exit(f"ERROR: {SPLIT_PATH} not found (it comes with the GitHub project).")

    holdout_ids = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["holdout_building_ids"])
    print(f"Holdout buildings: {len(holdout_ids)}")

    # 2) load (this is the slow step, 1-3 minutes)
    print("Loading train.csv ... (be patient)")
    train, buildings, weather = load_raw()
    t_min, t_max = train["timestamp"].min(), train["timestamp"].max()
    print(f"  raw rows: {len(train):,}")

    # keep only holdout buildings right away to save memory
    train = train[train["building_id"].isin(holdout_ids)].reset_index(drop=True)
    print(f"  rows of holdout buildings: {len(train):,}")

    # 3) kBTU -> kWh for site 0 electricity
    n_conv = convert_units(train, buildings)
    print(f"  rows converted kBTU->kWh: {n_conv:,}")

    # 4) remove electricity outages (24h+ of exact zeros)
    train = train.sort_values(["building_id", "meter", "timestamp"]).reset_index(drop=True)
    run = zero_run_lengths(
        train["building_id"].to_numpy(),
        train["meter"].to_numpy(),
        train["timestamp"].to_numpy(),
        train["meter_reading"].to_numpy(),
    )
    outage = (run >= MIN_ZERO_RUN_ELECTRIC) & (train["meter"] == 0).to_numpy()
    train = train.loc[~outage].reset_index(drop=True)
    print(f"  electricity outage rows removed: {int(outage.sum()):,}")

    # 5) flag outliers (kept, only flagged); never used as a model input
    fit_mask = train["timestamp"] < pd.Timestamp(VALIDATION_START)
    with np.errstate(all="ignore"):
        z = robust_log_z(train, fit_mask=fit_mask)
    train["outlier_z"] = z
    train["is_outlier"] = (z.abs() > OUTLIER_Z).fillna(False)

    # 6) weather: shift to local time, fill only short gaps
    weather_clean = clean_weather(weather, start=t_min, end=t_max, max_gap=MAX_WEATHER_GAP)

    # 7) building metadata flags + merge
    buildings = buildings.copy()
    buildings["year_built_missing"] = buildings["year_built"].isna()
    buildings["floor_count_missing"] = buildings["floor_count"].isna()
    buildings["primary_use"] = buildings["primary_use"].astype("category")
    buildings["square_feet"] = buildings["square_feet"].astype("float32")

    df = train.merge(buildings, on="building_id", how="left", validate="m:1")
    df = df.merge(weather_clean, on=["site_id", "timestamp"], how="left", validate="m:1")
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    df["site_id"] = df["site_id"].astype("int8")

    # 8) safety checks (same as notebook 02)
    assert not df.duplicated(["building_id", "meter", "timestamp"]).any(), "duplicate keys"
    assert (df["meter_reading"] >= 0).all(), "negative readings"
    assert df["meter_reading"].notna().all(), "NaN in target"

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nDONE: {len(df):,} rows, {df['building_id'].nunique()} buildings")
    print(f"Saved: {OUT_PATH}")
    print(f"Time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
