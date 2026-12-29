"""Synthetic checks for the optional inner-rear KPC brake."""

import pytest

from tracklab.vehicle import Setup, build


@pytest.mark.parametrize("steer,inner", [
    (0.6, 2), (-0.6, 3), (2.0, 2), (-2.0, 3),
])
def test_kpc_inner_corner_and_dissipation(steer, inner):
    car = build(Setup(speed=15, kpc=True))
    s = car.step(steer=steer, frames=120)
    torque = s["kpc_torque"]
    assert 0 < torque <= 30
    if abs(steer) == 2:
        assert torque == pytest.approx(30)
    capacity = [0.0] * 4
    capacity[inner] = torque
    assert s["brake_capacity"] == pytest.approx(capacity)
    assert s["brake_power"] < 0
    assert s["max_caliper_power"] <= 1e-7
    assert s["balance"]["work"]["brake"] < 0


@pytest.mark.parametrize("enabled,speed,steer", [
    (False, 15, 0.6), (True, 15, 0), (True, 15, 0.1),
    (True, 4, 0.6),
])
def test_kpc_disabled_or_below_trigger(enabled, speed, steer):
    car = build(Setup(speed=speed, kpc=enabled))
    s = car.step(steer=steer, frames=120)
    assert s["kpc_torque"] == 0
    assert s["brake_capacity"] == [0] * 4


@pytest.mark.parametrize("command", [
    dict(capacity=[0, 0, 0, 0]),
    dict(capacity=[0, 0, 100, 200]),
    dict(brake=0.3),
])
def test_kpc_yields_to_brake_commands(command):
    car = build(Setup(speed=15, kpc=True))
    assert car.step(steer=0.6, frames=120)["kpc_torque"] > 0
    s = car.step(steer=0.6, frames=4, **command)
    assert s["kpc_torque"] == 0
    if "capacity" in command:
        assert s["brake_capacity"] == command["capacity"]
    else:
        assert sum(s["brake_capacity"]) > 0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
