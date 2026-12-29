"""Exercise the handling scripts and check qualitative synthetic responses."""

import json
from dataclasses import replace

import pytest

from tracklab import handling
from tracklab.vehicle import PERIOD


@pytest.fixture(scope="module")
def audit():
    return handling.audit()


def test_handling_commands_are_aligned_and_independent():
    enabled, commands = handling.scenario("abs_stop")
    disabled, other = handling.scenario("locked_stop")
    assert enabled.speed * 3.6 == pytest.approx(100)
    assert replace(enabled, abs_enabled=False) == disabled
    assert enabled.abs_enabled
    assert commands == other
    commands[0]["brake"] = 0
    assert commands[1]["brake"] == other[0]["brake"] == 1
    for name in handling.CASES:
        _, commands = handling.scenario(name)
        assert commands and len(commands) % 2 == 0
        assert commands[::2] == commands[1::2]
        assert all("frames" not in command for command in commands)
    with pytest.raises(ValueError, match="unknown handling scenario"):
        handling.scenario("unknown")


def test_handling_audit_covers_every_frame(audit):
    json.dumps(audit, allow_nan=False)
    assert audit["period_s"] == PERIOD == 0.003
    assert tuple(audit["cases"]) == handling.CASES
    for name, case in audit["cases"].items():
        assert case["frames"] == len(handling.scenario(name)[1])
        assert case["min_corner_load_n"] >= 0
        last = 0
        for phase in case["phases"].values():
            assert phase["start_s"] == last
            assert phase["end_s"] > last
            assert len(phase["peak_abs_slip_speed_m_s"]) == 4
            assert phase["brake_work_j"] <= 0
            last = phase["end_s"]
        assert last == case["duration_s"] == case["frames"] * PERIOD


def test_handling_stops_and_coast(audit):
    cases = audit["cases"]
    enabled, disabled = cases["abs_stop"], cases["locked_stop"]
    assert enabled["abs_dumps"] > disabled["abs_dumps"] == 0
    assert (sum(disabled["locked_above_2m_s"])
            > sum(enabled["locked_above_2m_s"]))
    for stop in (enabled, disabled):
        braking = stop["phases"]["brake"]
        assert braking["brake_work_j"] < 0
        low, high = braking["axle_load_change_n"]
        assert high[0] > 0 > low[1]
        assert stop["stopping"]["settled"]["duration_s"] >= 0.5
    assert audit["abs_stop_difference"]["spin_rad_s"] > 0
    coast = cases["coast"]
    assert 0 < coast["end_forward_speed_m_s"] < 100 / 3.6
    assert coast["phases"]["coast"]["brake_work_j"] == 0
    assert coast["peak_brake_pressure_pa"] == [0] * 4


def test_handling_steering_and_pedal_transients(audit):
    cases = audit["cases"]
    step = cases["step_steer"]["phases"]
    approach, turn = step["approach"], step["step"]
    assert turn["yaw_rate_rad_s"][1] > approach["yaw_rate_rad_s"][1]
    assert turn["axle_right_minus_left_n"][1][0] > approach[
        "axle_right_minus_left_n"][1][0]
    assert turn["peak_abs_slip_speed_m_s"][0][1] > approach[
        "peak_abs_slip_speed_m_s"][0][1]
    for cycle in cases["slalom"]["phases"].values():
        low, high = cycle["yaw_rate_rad_s"]
        assert low < 0 < high
    lift = cases["lift_off"]["phases"]
    assert lift["loaded_turn"]["rear_drive_torque_nm"][1] > 0
    assert lift["lift"]["rear_drive_torque_nm"][0] < 0
    trail = cases["trail_braking"]["phases"]["trail"]
    assert trail["brake_work_j"] < 0
    assert trail["yaw_rate_rad_s"][1] > 0
    power = cases["power_out"]["phases"]
    assert power["braked_entry"]["brake_work_j"] < 0
    assert power["powered_steer"]["rear_drive_torque_nm"][1] > 0
    assert power["powered_steer"]["yaw_rate_rad_s"][1] > 0
    assert power["exit"]["engine_rad_s"][1] > power["loaded_turn"][
        "engine_rad_s"][1]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
