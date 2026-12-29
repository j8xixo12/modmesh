import json
import math

import pytest

from tracklab.tirerig import audit


@pytest.fixture(scope="module")
def result():
    return audit()


def test_tirerig_json_and_steady_states(result):
    json.dumps(result, allow_nan=False)
    for law in result["laws"].values():
        for name in ("longitudinal", "lateral", "combined_brake",
                     "combined_steer", "camber", "load", "speed"):
            for point in law[name]:
                assert point["rate_s"] == pytest.approx((0, 0), abs=1e-10)
                assert point["fz_n"] == pytest.approx(point["load_target_n"])
                assert math.hypot(point["fx_n"], point["fy_n"]) <= (
                    point["capacity_n"] + 1e-8)


def test_tirerig_signs_and_sensitivity(result):
    for law in result["laws"].values():
        assert law["locked"]["fx_n"] < 0
        assert law["longitudinal"][-1]["fx_n"] > 0
        assert law["lateral"][0]["fy_n"] > 0
        assert law["lateral"][-1]["fy_n"] < 0
        assert law["combined_brake"][-1]["fx_n"] < 0
        assert law["combined_steer"][-1]["fy_n"] < 0
        assert law["camber"][0]["fy_n"] > 0 > law["camber"][-1]["fy_n"]
        assert law["load"][-1]["capacity_n"] > law["load"][0]["capacity_n"]
        assert law["transient"]["max_error"] < 2e-5
        assert law["transient"]["points"][-1]["fx_n"] > 0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
