import json
import math

import pytest

from tracklab.axlerig import audit
from tracklab.geometry import vehicle_model


@pytest.mark.parametrize("profile", ["hybrid", "street", "cup"])
def test_axlerig_roll_and_heave(profile):
    result = audit() if profile == "hybrid" else audit(profile)
    assert result["profile"] == profile
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    vm = vehicle_model(profile)

    for name, front in (("front", True), ("rear", False)):
        end = result[name]
        track, tire = end["track_m"], end["tire_vertical_rate_n_per_m"]
        assert track == vm.track(front)
        assert tire == getattr(vm, name).tire_k
        checks = end["checks"]
        for check in ("bare_heave_minus_twice_kc_n_per_m",
                      "bare_roll_travel_minus_heave_n_per_m",
                      "arb_heave_increment_n_per_m"):
            assert checks[check] == pytest.approx(0.0, abs=1e-4)
        assert checks["arb_roll_increment_nm_per_rad"] > 0.0

        for variant in ("without_arb", "with_arb"):
            case = end[variant]
            heave, roll = case["equal_travel"], case["opposite_travel"]
            assert heave["left_effort_n"] == pytest.approx(
                heave["right_effort_n"])
            assert roll["left_offset_m"] == pytest.approx(
                [-travel for travel in roll["right_offset_m"]])
            assert roll["moment_nm"] == pytest.approx(
                [force * track / 2 for force in roll["effort_difference_n"]])
            angle = roll["angle_rad"]
            assert angle == pytest.approx(
                [math.atan(2 * t / track) for t in roll["left_offset_m"]])
            moment = roll["moment_nm"]
            kr = roll["stiffness_nm_per_rad"]
            assert kr == pytest.approx(
                (moment[-1] - moment[0]) / (angle[-1] - angle[0]))
            kh = heave["stiffness_n_per_m"]
            kh_series = case["series_heave_stiffness_n_per_m"]
            kr_series = case["series_roll_stiffness_nm_per_rad"]
            assert 0 < kh_series < kh
            assert 0 < kr_series < kr
            assert 1 / kh_series == pytest.approx(1 / kh + 1 / (2 * tire))
            assert 1 / kr_series == pytest.approx(
                1 / kr + 2 / (tire * track**2))
            mass = vm.corner_sprung_mass(front)
            for basis, rate in (("suspension", kh), ("series", kh_series)):
                omega = 2 * math.pi * case[f"{basis}_ride_frequency_hz"]
                assert omega**2 * mass == pytest.approx(rate / 2)

    for variant, shares in result["roll_distribution"].items():
        front, rear = (result[name][variant] for name in ("front", "rear"))
        for basis, rates in (
            ("suspension_only",
             [end["opposite_travel"]["stiffness_nm_per_rad"]
              for end in (front, rear)]),
            ("series_tire",
             [end["series_roll_stiffness_nm_per_rad"] for end in (front, rear)]
             ),
        ):
            share = shares[basis]
            assert share["total_nm_per_rad"] == pytest.approx(sum(rates))
            assert share["front_fraction"] == pytest.approx(
                rates[0] / sum(rates))
            assert share["front_fraction"] + share["rear_fraction"] == (
                pytest.approx(1.0))


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
def test_axlerig_damper_and_stop_onset(profile):
    vm = vehicle_model(profile)
    result = audit(profile)
    for name in ("front", "rear"):
        model = getattr(vm, name)
        end = result[name]
        damper = end["damper"]
        assert damper["law"] == "linear"
        for kind, sign in (("compression", -1), ("rebound", 1)):
            trace = damper[kind]
            speeds = trace["shaft_velocity_m_per_s"]
            assert speeds[0] == 0.0
            assert all(sign * speed > 0.0 for speed in speeds[1:])
            assert trace["shaft_force_n"] == pytest.approx(
                [model.spring_c * speed for speed in speeds])

        stops = end["stops"]
        assert stops["static"]["engaged"] == 0
        for kind, sign in (("bump", 1), ("droop", -1)):
            check = stops[kind]
            onset = check["onset_wheel_travel_m"]
            assert onset == model.stops[f"{kind}_travel"]
            inside, outside = check["inside"], check["outside"]
            assert sign * inside["wheel_travel_m"] < sign * onset
            assert sign * outside["wheel_travel_m"] > sign * onset
            length = check["onset_length_m"]
            assert sign * outside["length_m"] < sign * length
            assert sign * length < sign * inside["length_m"]
            assert inside["engaged"] == inside["force_n"] == 0
            assert outside["engaged"] == -sign
            penetration = sign * (length - outside["length_m"])
            assert outside["penetration_m"] == pytest.approx(penetration)
            assert outside["force_n"] > 0.0
            assert outside["force_n"] == pytest.approx(
                model.stops["k"] * penetration
                + model.stops["k2"] * penetration**2)


def test_axlerig_rejects_unknown_profile():
    with pytest.raises(ValueError, match="unknown profile"):
        audit("race")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
