"""Check matched schedules, saturation and work signs in the ablations."""

from dataclasses import asdict
import json

import pytest

from tracklab.differential import audit
from tracklab.vehicle import Setup


@pytest.fixture(scope="module")
def report():
    return audit()


def test_differential_schedule_and_dynamics(report):
    json.dumps(report, allow_nan=False)
    for name, case in report["cases"].items():
        steer = {"straight_split": 0, "corner_positive": 1.8,
                 "corner_negative": -1.8}[name]
        straight = steer == 0
        expected = [("powered", 325, 1)]
        if not straight:
            expected.append(("lift_off", 305, 0))
        assert [(phase, frames, c["throttle"])
                for phase, frames, c in case["schedule"]] == expected
        for _, _, command in case["schedule"]:
            assert command["gear"] == 2
            assert command["clutch"] == 1
            assert command.get("steer", 0) == steer
            assert command.get("brake", 0) == 0
            assert "capacity" not in command
        baseline = case["variants"]["open"]["phases"]["powered"]["dynamics"]
        assert set(case["variants"]) == (
            {"open", "lsd"} if straight else
            {"open", "lsd", "open_kpc", "lsd_kpc"})
        for variant, result in case["variants"].items():
            setup = result["setup"]
            assert setup == asdict(Setup(
                speed=10, rpm=2750, scalar=True, stations=3,
                road="split" if straight else "flat",
                lsd=variant.startswith("lsd"), kpc=variant.endswith("_kpc"),
            ))
            assert setup["elastic_clutch"]
            dynamics = result["phases"]["powered"]["dynamics"]
            for angle in ("yaw", "pitch", "roll"):
                stats = dynamics[f"{angle}_rad"]
                assert abs(stats["signed_peak"]) >= abs(stats["end"])
                assert stats["change"] == pytest.approx(
                    stats["end"] - stats["start"])
            for wheel_field, factor in (("load_n", 1),
                                        ("travel_m", 0.5),
                                        ("wheel_speed_rad_s", 0.5)):
                stats = dynamics[wheel_field]
                assert stats["wheel"]["start"] == (
                    baseline[wheel_field]["wheel"]["start"])
                for key in ("start", "end", "change"):
                    fl, fr, rl, rr = stats["wheel"][key]
                    assert stats["axle"][key] == pytest.approx(
                        [factor * (fl + fr), factor * (rl + rr)])
                    assert stats["left_minus_right"][key] == pytest.approx(
                        [fl - fr, rl - rr])
            if not straight:
                coast = result["phases"]["lift_off"]["dynamics"]
                assert coast["yaw_rad"]["start"] == dynamics["yaw_rad"]["end"]


def test_differential_loaded_caps_and_passive_power(report):
    for name, case in report["cases"].items():
        for result in case["variants"].values():
            for phase in result["phases"].values():
                power = phase["powertrain"]
                brake = phase["brakes"]
                assert power["lsd_split_error_nm"] <= 1e-7
                assert power["lsd_cap_excess_nm"] <= 1e-7
                assert min(power["min_loss_w"].values()) >= -1e-9
                assert min(phase["dissipated_work_j"].values()) >= -1e-7
                assert brake["max_brake_power_w"] <= 1e-7
                assert brake["run_max_caliper_power_w"] <= 1e-7
                assert phase["signed_brake_work_j"] <= 1e-7
                if not result["setup"]["lsd"]:
                    assert power["lsd_transfer_nm"]["signed_peak"] == 0
                    assert power["loaded_cap_hits"] == dict(drive=0, coast=0)
                    assert phase["dissipated_work_j"]["differential"] == 0
        key = "powered" if name == "straight_split" else "lift_off"
        phase = case["variants"]["lsd"]["phases"][key]
        side = "drive" if name == "straight_split" else "coast"
        assert phase["powertrain"]["loaded_cap_hits"][side] > 0
        assert phase["powertrain"]["min_loss_at_loaded_hit_w"] > 0
        assert phase["dissipated_work_j"]["differential"] > 0


def test_differential_kpc_capacity_and_work(report):
    for name, case in report["cases"].items():
        for result in case["variants"].values():
            for phase in result["phases"].values():
                brake = phase["brakes"]
                assert brake["peak_pressure_pa"] == [0] * 4
                assert brake["added_capacity_error_nm"] < 1e-9
                if not result["setup"]["kpc"]:
                    assert brake["peak_added_capacity_nm"] == [0] * 4
                    assert brake["peak_applied_torque_nm"] == [0] * 4
                    assert phase["signed_brake_work_j"] == 0
                    continue
                inside = 2 if name == "corner_positive" else 3
                assert 0 <= brake["peak_kpc_nm"] <= 30
                for corner, capacity in enumerate(
                        brake["peak_added_capacity_nm"]):
                    expected = brake["peak_kpc_nm"] if corner == inside else 0
                    assert capacity == pytest.approx(expected)
                for corner, torque in enumerate(
                        brake["peak_applied_torque_nm"]):
                    assert torque <= brake["peak_added_capacity_nm"][corner]
            if result["setup"]["kpc"]:
                coast = result["phases"]["lift_off"]
                assert coast["brakes"]["kpc_cap_hits"] > 0
                assert coast["brakes"]["min_brake_power_w"] < 0
                assert coast["signed_brake_work_j"] < 0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
