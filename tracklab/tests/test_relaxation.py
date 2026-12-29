"""Stress the low-forward-speed, high-slip region of the tire model."""

from dataclasses import replace
import math

import pytest

from tracklab import validation, vehicle


@pytest.mark.parametrize("gear", [1, -1])
@pytest.mark.parametrize("substeps", [1, 2, 3])
def test_high_rpm_wheelspin_keeps_bristles_bounded(gear, substeps):
    cfg = vehicle.Setup(rpm=7000, scalar=True, substeps=substeps)
    command = dict(gear=gear, throttle=1.0, clutch=1.0)
    runner = vehicle.build(cfg)
    reference = vehicle.build(replace(cfg, substeps=24))
    peak = 0
    for frame in range(1, 121):
        s = runner.step(**command)
        peak = max(peak, max(map(abs, s["slip_x"] + s["slip_y"])))
        assert peak < 2.01
        validation.check_clock(s, frame, cfg)
    fine = reference.step(**command, frames=120)
    assert 0.1 < peak
    assert s["relaxation_splits"] > 0
    assert s["speed"] == pytest.approx(fine["speed"], abs=0.003)
    assert s["slip_x"] == pytest.approx(fine["slip_x"], abs=0.01)
    assert s["balance"]["work"]["slip"] < 0


@pytest.mark.parametrize("speed", [-20, 20])
@pytest.mark.parametrize("tilt", [-0.08, 0.08])
def test_trail_is_conjugate_to_heading_and_independent_of_spin(speed, tilt):
    cfg = vehicle.Setup()
    spec = vehicle.tire_spec(cfg)
    axis = (0, math.cos(tilt), math.sin(tilt))
    z = spec["radius"] * axis[1] - 0.01
    motion = dict(center=(0, 0, z), axis=axis, velocity=(speed, 0, 0),
                  omega=axis[1] * speed / z, slip=(0, 0.002))
    for yaw in (0, 0.4):
        motion["carrier"] = (0, 0, yaw)
        a = vehicle.probe(spec, **motion)
        b = vehicle.probe(dict(spec, trail=0), **motion)
        assert a["sy"] - b["sy"] == pytest.approx(yaw * a["mz"] / a["fy"])
        moment = [x - y for x, y in zip(a["moment"], b["moment"])]
        assert abs(sum(x * y for x, y in zip(axis, moment))) < 1e-9
        assert moment[2] == pytest.approx(a["mz"])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
