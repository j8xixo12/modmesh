"""Distinguish first reversal, transient creep, and sustained standstill."""

import numpy as np
import pytest

from tracklab import study, validation, vehicle


def _trace(count):
    return dict(speed=np.zeros(count, dtype="float64"),
                velocity=np.zeros((count, 3), dtype="float64"),
                omega=np.zeros((count, 4), dtype="float64"),
                position=np.zeros((count, 3), dtype="float64"))


def test_no_stop_when_never_moving():
    data = _trace(180)
    assert study.stopping(data) == {}
    data["speed"][:] = 1.1
    data["velocity"][:, 0] = data["speed"]
    assert study.stopping(data) == {}


@pytest.mark.parametrize("sign", [-1, 1])
def test_settle_requires_a_continuous_final_half_second(sign):
    data = _trace(200)
    data["speed"][:4] = sign * np.array([2, 0.1, -0.1, 0], dtype="float64")
    data["velocity"][:, 0] = data["speed"]
    data["position"][1:, 0] = sign * 0.02
    data["position"][3, 0] = sign * 0.019
    data["position"][4:, 0] = sign * 0.021
    data["omega"][31, 3] = -2e-5
    result = study.stopping(data)
    cross = result["zero_crossing"]
    assert cross["time_s"] == pytest.approx(1.5 * vehicle.PERIOD)
    assert cross["rebound_m_s"] == pytest.approx(0.1)
    assert cross["retreat_x_m"] == pytest.approx(0.001)
    assert result["settled"]["time_s"] == pytest.approx(32 * vehicle.PERIOD)
    assert result["settled"]["duration_s"] == pytest.approx(0.501)
    data["velocity"][32, 1] = 0.01
    assert "settled" not in study.stopping(data)


def test_power_difference_is_separate_from_trajectory_limits():
    cfg = vehicle.Setup(speed=5.0, scalar=True)
    commands = [dict(brake=0.5)] * 3
    a = validation.run(cfg, commands)
    b = validation.run(cfg, commands)
    a.series["brake_work"][1:] -= [1, 3, 4]
    a.series["brake_torque"][1, 0] += 14
    result = validation.compare(a, b)
    assert result["limits"] == validation.LIMIT
    assert result["errors"]["brake_work_j"] == pytest.approx(4)
    assert result["errors"]["brake_step_work_j"] == pytest.approx(2)
    assert result["errors"]["brake_nm"] == pytest.approx(14)
    assert "brake_nm" in result["diagnostic_only"]
    assert result["ok"]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
