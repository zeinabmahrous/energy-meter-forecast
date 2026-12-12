"""Smoke tests so CI has something to run from day one."""

from src.config import KBTU_TO_KWH, METER_TYPES


def test_unit_conversion_constant():
    assert 0.29 < KBTU_TO_KWH < 0.30


def test_meter_types_are_complete():
    assert set(METER_TYPES) == {0, 1, 2, 3}
