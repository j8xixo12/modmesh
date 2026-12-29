"""Checks for the frozen-motion wheel stability bench."""

import json
import math

import pytest

from tracklab.fastwheel import _motion, _refined, audit
from tracklab.vehicle import Setup, tire_spec


@pytest.fixture(scope="module")
def result():
    return audit()


def test_fastwheel_finite_and_coverage(result):
    json.dumps(result, allow_nan=False)
    assert "not chassis" in result["scope"]
    for law in result["laws"].values():
        for count in ("1", "9"):
            cases = law[count]["cases"]
            assert len(cases) == 11
            assert {p["speed_km_h"] for p in cases if "speed_km_h" in p} == {
                100, 160, 200}
            assert {p["name"] for p in cases} == {
                "locked_braking", "combined", "rolling", "low_vx_sideslip",
                "standstill_spin"}
            assert all(p["active_stations"] == int(count) for p in cases)
            assert all(len(p["steps"]) == 3 for p in cases)


def test_fastwheel_analytic_and_refinement(result):
    for law in result["laws"].values():
        for count in ("1", "9"):
            cases = law[count]["cases"]
            for case in cases[:9]:
                for row in case["steps"]:
                    f = row["frozen_factor"]
                    assert row["frozen_rk4_amplification"] == pytest.approx(
                        sum((-f)**n / math.factorial(n) for n in range(5)))
                    assert all(math.isfinite(x) for x in row["exact_state"])
                    for axis, length in enumerate((0.2, 0.3)):
                        rate = case["initial_rate_per_s"][axis]
                        decay = f * 0.2 / length
                        steady = rate * row["dt_s"] / decay
                        assert row["exact_state"][axis] == pytest.approx(
                            steady * (1 - math.exp(-decay)), abs=1e-12)
                        assert row["rk4_state"][axis] == pytest.approx(
                            steady * (1 - sum(
                                (-decay)**n / math.factorial(n)
                                for n in range(5))), abs=1e-12)
            stress = law[count]["stress"]
            assert stress["old_rk4_amplification"] > 1
            assert stress["old_error_growth_factor"] > 1
            assert stress["max_accepted_factor"] <= 0.75
            assert stress["rejected_steps"] > 0
            assert stress["state"][0] == pytest.approx(
                stress["exact_x"], abs=1e-6)
        for a, b in zip(law["1"]["cases"], law["9"]["cases"]):
            assert a["initial_rate_per_s"] == pytest.approx(
                b["initial_rate_per_s"], abs=1e-9)
            assert a["frozen_relaxation_rate_per_s"] == pytest.approx(
                b["frozen_relaxation_rate_per_s"], abs=1e-9)


def test_fastwheel_low_speed_refinement_against_small_steps():
    spec = tire_spec(Setup(camber=0, trail=0))
    motion = _motion(spec, 0, 0, 20)
    coarse = _refined(spec, motion, (0, 0), 0.003, 10)
    fine = _refined(spec, motion, (0, 0), 0.00001, 3000)
    assert coarse["max_accepted_factor"] <= 0.75
    assert coarse["state"] == pytest.approx(fine["state"], abs=1e-4)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
