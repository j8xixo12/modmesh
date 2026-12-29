"""Check the synthetic nonspinning tire reference."""

import json

import pytest

from tracklab import legacy


def test_reference_signs_and_repeatability():
    result = legacy.compare()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert legacy.compare() == result
    coast = result["legacy"]["coast"]
    brake = result["legacy"]["brake"]
    assert brake["speed_m_s"] < coast["speed_m_s"]
    assert coast["yaw_rate_rad_s"] > 0
    assert brake["yaw_rate_rad_s"] > 0
    for name, wheel in brake["wheels"].items():
        assert wheel["normal_force_n"] > 0
        assert wheel["longitudinal_force_n"] < 0
        assert wheel["inverse_slip_ratio"] < 0
        assert coast["wheels"][name]["normal_force_n"] > 0
        assert coast["wheels"][name]["inverse_slip_ratio"] == 0


def test_invalid_profile():
    with pytest.raises(ValueError, match="unknown profile"):
        legacy.compare("invalid")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
