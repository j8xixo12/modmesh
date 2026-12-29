# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Validation of optional thermal replay fields."""

import numpy as np
import pytest

from solvcon.apps.suspension import _simresult
from tracklab import telemetry


@pytest.fixture
def thermal_capture():
    capture = telemetry.Telemetry(2)
    for stamp in (0, telemetry.PERIOD):
        data = {key: 0.0 for _, key in telemetry._SCALARS}
        data.update({key: [0.0] * size
                     for _, key, size in telemetry._VECTORS})
        data.update(time=stamp, gear=1, centers=[[0] * 3 for _ in range(4)])
        data["tires"] = [{key: 0.0 for _, key in telemetry._TIRES}
                         for _ in range(4)]
        data.update({key: [0.5] * 4 for key in telemetry._HEAT})
        capture.append(data)
    return capture.arrays()


def test_complete_thermal_group(thermal_capture):
    result = _simresult.convert(thermal_capture)
    for key in telemetry._HEAT:
        np.testing.assert_array_equal(result[key], thermal_capture[key])


@pytest.mark.parametrize("key,value,reason", [
    ("tread_c", np.zeros((2, 3), dtype='float64'), "must have shape"),
    ("carcass_c", np.full((2, 4), np.nan, dtype='float64'),
     "must contain only finite values"),
    ("gas_c", np.full((2, 4), "bad", dtype='U3'), "must contain real numbers"),
    ("tire_kpa", np.full((2, 4), -1, dtype='float64'), "must be nonnegative"),
    ("tire_wear", np.full((2, 4), 2, dtype='float64'), "must lie in"),
    ("grip_factor", np.full((2, 4), -1, dtype='float64'),
     "must be nonnegative"),
])
def test_invalid_thermal_columns(thermal_capture, key, value, reason):
    thermal_capture[key] = value
    with pytest.raises(ValueError, match=f"{key} {reason}"):
        _simresult.convert(thermal_capture)


def test_incomplete_thermal_group(thermal_capture):
    del thermal_capture["gas_c"]
    with pytest.raises(ValueError, match="together"):
        _simresult.convert(thermal_capture)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
