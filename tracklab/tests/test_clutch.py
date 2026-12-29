"""Plate slip, shaft storage and power balance at the gearbox input."""

from dataclasses import replace
import math

import numpy as np
import pytest

from solvcon.multibody import track
from tracklab.vehicle import PERIOD, Setup, build


@pytest.mark.parametrize("gear", [-1, 0, 1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("clutch", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("angle", [-0.2, 0.0, 0.16])
def test_slip_and_torsion_power(gear, clutch, angle):
    cfg = Setup()
    rpm = 4000
    engine = math.pi * rpm / 30
    for left, right in ((0, 0), (30, 32), (155, 151), (-40, -45)):
        p = track.drive(rpm, left, right, 1, clutch, gear, True, angle)
        torque = p["clutch_torque"]
        rate = p["twist_rate"]
        slip = p["clutch_slip"]
        assert torque == pytest.approx(
            cfg.shaft_stiffness * angle + cfg.shaft_damping * rate)
        limit = cfg.clutch_capacity * clutch
        assert abs(torque) <= limit
        if gear:
            assert rate + slip == pytest.approx(engine - p["shaft_speed"])
            if abs(torque) < limit:
                assert slip == 0
        else:
            assert torque == slip == 0
        assert p["clutch_loss"] == pytest.approx(torque * slip)
        assert p["shaft_energy"] == pytest.approx(
            0.5 * cfg.shaft_stiffness * angle**2)
        assert p["shaft_damping_loss"] == pytest.approx(
            cfg.shaft_damping * rate**2)
        assert min(p[k] for k in p if k.endswith("_loss")) >= 0
        work = (cfg.engine_inertia * engine * p["engine_rate"]
                + left * p["left_torque"] + right * p["right_torque"]
                + cfg.shaft_stiffness * angle * rate
                + sum(p[k] for k in p if k.endswith("_loss")))
        assert engine * p["engine_torque"] == pytest.approx(work, abs=1e-7)


def test_fully_engaged_can_carry_full_load_without_slip():
    engine = 4000 * math.pi / 30
    wheel = engine / 2.866
    load = 20.9 * 9.80665
    p = track.drive(4000, wheel, wheel, 1, 1, 6, False,
                    load / Setup.shaft_stiffness)
    assert p["clutch_torque"] == pytest.approx(load)
    assert abs(p["engine_rate"]) < 1e-9
    assert abs(p["twist_rate"]) < 1e-9
    assert p["clutch_slip"] == p["clutch_loss"] == 0
    assert p["shaft_damping_loss"] < 1e-12
    old = track.drive(4000, wheel, wheel, 1, 1, 6, False)
    assert abs(old["clutch_torque"]) < 1e-9


@pytest.mark.parametrize("scalar", [False, True])
def test_torsion_coordinate_and_neutral_unwind(scalar):
    cfg = Setup(speed=15, rpm=4050, scalar=scalar)
    runner = build(cfg)
    held = runner.step(gear=2, clutch=1, throttle=0.75, frames=130)
    p = held["powertrain"]
    assert p["clutch_torque"] > 100
    assert p["clutch_slip"] == 0
    assert abs(p["twist_rate"]) < 0.1
    state = np.asarray(runner.coordinates(include_twist=True))
    np.testing.assert_array_equal(state[:-1], np.asarray(runner.coordinates()))
    assert state[-1] == p["twist"] > 0
    free = runner.step(gear=0)
    after = free["powertrain"]
    decay = math.exp(-PERIOD * cfg.shaft_stiffness / cfg.shaft_damping)
    assert after["twist"] == pytest.approx(p["twist"] * decay, rel=1e-5)
    assert after["clutch_torque"] == 0
    work = [s["balance"]["work"] for s in (held, free)]
    assert work[1]["shaft_damping"] - work[0]["shaft_damping"] == (
        pytest.approx(after["shaft_energy"] - p["shaft_energy"], abs=0.001))
    legacy = build(replace(cfg, elastic_clutch=False))
    old = legacy.step(gear=2, clutch=1, throttle=0.75, frames=130)
    assert old["powertrain"]["clutch_slip"] > 10
    assert old["powertrain"]["twist"] == 0


@pytest.mark.parametrize("bad", [
    dict(elastic_clutch=1), dict(shaft_stiffness=0),
    dict(shaft_damping=-1), dict(clutch_capacity=-0.1),
])
def test_invalid_clutch(bad):
    with pytest.raises(ValueError):
        Setup(**bad)


def test_invalid_drive_twist():
    with pytest.raises(ValueError):
        track.drive(4000, 40, 40, 1, 1, 2, True, math.nan)


def test_unresolved_neutral_decay_needs_finer_steps():
    cfg = Setup(substeps=2, shaft_stiffness=17000)
    with pytest.raises(ValueError, match="shaft"):
        build(cfg)
    build(replace(cfg, elastic_clutch=False))
    car = build(replace(cfg, substeps=24))
    loaded = car.step(gear=1, clutch=0.1, frames=8)
    assert loaded["powertrain"]["clutch_torque"] == pytest.approx(30)
    assert loaded["powertrain"]["twist"] == pytest.approx(
        30 / cfg.shaft_stiffness)
    assert abs(car.step()["powertrain"]["twist"]) < 1e-6


@pytest.mark.parametrize("scalar", [False, True])
def test_sticking_clutch_resolves_reflected_wheel_inertia(scalar):
    cfg = Setup(rpm=7000, scalar=scalar, shaft_damping=30)
    with pytest.raises(ValueError, match="shaft damping"):
        build(cfg)
    with pytest.raises(ValueError, match="shaft damping"):
        build(replace(cfg, shaft_damping=10, substeps=1))
    build(replace(cfg, elastic_clutch=False))
    build(replace(cfg, clutch_capacity=0))

    def launch(substeps):
        car = build(replace(cfg, substeps=substeps))
        end = car.step(gear=1, clutch=1, throttle=1, frames=120)
        work = end["balance"]["work"]
        assert abs(end["balance"]["work_error"]) < 0.001
        return [end["rpm"], end["speed"], end["powertrain"]["twist"],
                work["clutch"], work["shaft_damping"]]

    np.testing.assert_allclose(launch(12), launch(24), rtol=1e-4)


@pytest.mark.parametrize("scalar", [False, True])
def test_shift_dissipation_and_storage_converge(scalar):
    cfg = Setup(speed=12.0, rpm=3900, scalar=scalar)

    def shift(substeps):
        car = build(replace(cfg, substeps=substeps))
        car.step(gear=2, throttle=0.7, clutch=1, frames=90)
        car.step(gear=2, clutch=0, frames=5)
        free = car.step(gear=0, frames=20)
        assert free["powertrain"]["shaft_energy"] < 1e-10
        car.step(gear=3, clutch=0.3, frames=15)
        result = car.step(gear=3, throttle=0.4, clutch=1, frames=50)
        work = result["balance"]["work"]
        assert work["clutch"] < 0 and work["shaft_damping"] < 0
        assert -work["shaft_elastic"] == result["powertrain"]["shaft_energy"]
        return np.array([work["clutch"], work["shaft_damping"],
                         result["rpm"], result["powertrain"]["twist"]],
                        dtype="float64")

    coarse, base, fine = (shift(n) for n in (3, 12, 24))
    np.testing.assert_allclose(base, fine, rtol=0.001, atol=1e-6)
    np.testing.assert_allclose(coarse, fine, rtol=0.01, atol=1e-6)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
