"""Directional and tracking checks for the synthetic hybrid skidpad."""

import json
import math

import pytest

from tracklab import skidpad


@pytest.mark.parametrize(("direction", "turn"), (("left", 1), ("right", -1)))
def test_hybrid_skidpad(direction, turn):
    pair = skidpad._pair(("hybrid", direction))
    assert json.loads(json.dumps(pair, allow_nan=False)) == pair
    assert math.isfinite(pair["handwheel_gradient_rad_per_m_s2"])
    low, high = pair["cases"]
    for case in (low, high):
        mean = case["mean"]
        assert case["settled"]
        assert case["rms"]["path_error_m"] < 0.5
        assert case["rms"]["speed_error_m_s"] < 0.25
        assert case["last_sample_s"] - case["first_sample_s"] > 2.5
        assert turn * mean["handwheel_rad"] > 0
        assert turn * mean["yaw_rate_rad_s"] > 0
        assert turn * mean["lateral_accel_m_s2"] == pytest.approx(
            case["target_lateral_accel_m_s2"], rel=0.1)
        assert case["rms"]["steering_effort_nm"] > 0
        assert min(case["min_load_n"].values()) > 0
        for axle in ("front", "rear"):
            assert mean[f"{axle}_transfer_n"] > 0
        for corner in skidpad.CORNERS:
            assert f"{corner}_travel_m" in mean
        assert "sideslip_rad" in mean
        assert "roll_rad" in mean

    assert turn * (high["mean"]["lateral_accel_m_s2"]
                   - low["mean"]["lateral_accel_m_s2"]) > 1.0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
