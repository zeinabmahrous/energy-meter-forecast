"""Paths, constants and the random seed.

Every module imports its paths from here so nobody hardcodes one.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "figures"

RANDOM_SEED = 42

# Meter readings are in kBTU. 1 kBTU = 0.2931 kWh.
KBTU_TO_KWH = 0.2931

METER_TYPES = {
    0: "electricity",
    1: "chilledwater",
    2: "steam",
    3: "hotwater",
}
