"""Synthetic checks of the coupled native tire and vehicle."""

from dataclasses import replace

import numpy as np
import pytest

from tracklab.vehicle import LAWS, Setup, TIRE_OPTIONS, build, probe, tire_spec


HEAT = ("tread_c", "carcass_c", "gas_c", "tire_kpa", "tire_wear",
        "grip_factor")


@pytest.mark.parametrize("depth", [0.003, 0.015, 0.04])
def test_radius_and_offset_couple(depth):
    spec = tire_spec(Setup(effective_radius=True, rolling=0))
    z = spec["radius"] - depth
    speed, omega = 10.0, 25.0
    args = dict(center=(0, 0, z), velocity=(speed, 0, 0),
                omega=omega, slip=(0.08, -0.02))
    out = probe(spec, **args)
    extension = max(0, 0.91 * depth - 0.00436)
    assert out["loaded_radius"] == pytest.approx(z)
    assert out["radius"] == pytest.approx(z + extension)
    assert out["sx"] == pytest.approx(speed - omega * out["radius"])
    legacy = probe(dict(spec, effective_radius=False), **args)
    assert out["moment"][1] - legacy["moment"][1] == pytest.approx(
        -extension * out["fx"])
    power = np.dot(out["force"], args["velocity"])
    power += omega * out["moment"][1]
    assert power == pytest.approx(
        out["normal_power"] + out["slip_power"] + out["rolling_power"]
        + out["surface_power"], abs=1e-8)


@pytest.mark.parametrize("speed", [-12.0, 12.0])
def test_launch_uses_effective_radius(speed):
    car = build(Setup(speed=speed, effective_radius=True, scalar=True))
    s = car.snapshot()
    for tire, omega in zip(s["tires"], s["omega"], strict=True):
        assert tire["radius"] > tire["loaded_radius"]
        assert tire["sx"] == pytest.approx(0, abs=1e-10)
        assert omega * tire["radius"] == pytest.approx(speed, rel=0.003)


def test_rim_and_no_tension():
    spec = tire_spec(Setup(rim=True))
    radius = spec["radius"]
    depth = 0.30 * radius
    out = probe(spec, center=(0, 0, radius - depth))
    rim = 400000 * (depth - 0.25 * radius)
    assert out["rim_load"] == pytest.approx(rim)
    assert out["fz"] == pytest.approx(spec["stiffness"] * depth + rim)
    assert probe(spec, center=(0, 0, radius - 0.2 * radius))["rim_load"] == 0
    separating = probe(spec, center=(0, 0, radius - depth),
                       velocity=(0, 0, 1000))
    assert separating["fz"] == separating["rim_load"] == 0


@pytest.mark.parametrize("alternate", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
def test_dry_reverse_and_low_speed(alternate, direction):
    spec = tire_spec(Setup(dry_compound=True, alternate=alternate, rolling=0))
    z = spec["radius"] - 0.015
    args = dict(center=(0, 0, z), velocity=(10 * direction, 0, 0),
                slip=(-0.1 * direction, 0.05 * direction))
    out = probe(spec, **args)
    assert out["fx"] * direction < 0
    assert out["fy"] * direction > 0
    assert np.hypot(out["fx"], out["fy"]) <= out["capacity"] + 1e-8
    slow = probe(spec, center=(0, 0, z),
                 velocity=(0.01 * direction, 0, 0))
    assert slow["fx"] * direction < 0
    assert slow["rate"][0] * direction < 0


def test_heat_probe_feedback_and_validation():
    spec = tire_spec(Setup(thermal=True, dry_compound=True))
    z = spec["radius"] - 0.015
    args = dict(center=(0, 0, z), velocity=(12, 0, 0),
                omega=30, slip=(-0.2, 0.1))
    cold = probe(dict(spec, heat_state=[25, 25, 25, 0]), **args)
    hot = probe(dict(spec, heat_state=[80, 80, 80, 0.2]), **args)
    assert hot["tire_kpa"] > cold["tire_kpa"]
    assert hot["fz"] != pytest.approx(cold["fz"])
    assert hot["capacity"] != pytest.approx(cold["capacity"])
    assert hot["fx"] != pytest.approx(cold["fx"])
    assert len(hot["heat_rate"]) == 4
    assert hot["heat_rate"][3] > 0
    with pytest.raises(ValueError):
        probe(dict(spec, heat_state=[25, 25, 25, 1.1]), **args)
    with pytest.raises(ValueError):
        probe(dict(spec, thermal=False, heat_state=[25, 25, 25, 0]),
              **args)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("direction", [-1, 1])
def test_steady_slip_and_rolling_loss_enter_heat_once(law, direction):
    spec = tire_spec(Setup(thermal=True, road_c=25.0).with_law(law))
    radius = spec["radius"] - 0.015
    speed = 10 * direction
    out = probe(spec, center=(0, 0, radius), velocity=(speed, 0.5, 0),
                omega=0.9 * speed / radius, slip=(-0.1 * direction, -0.05))
    np.testing.assert_allclose(out["rate"], [0, 0], atol=1e-12)
    tread, carcass, gas, wear = out["heat_rate"]
    loss = -out["slip_power"] - out["rolling_power"]
    assert loss > -out["slip_power"] > 0
    assert 12000 * tread + 40000 * carcass + 1000 * gas == pytest.approx(loss)
    assert wear * 1e8 == pytest.approx(-out["slip_power"])


def test_disabled_legacy_contact_compatibility():
    spec = tire_spec(Setup())
    legacy = {k: v for k, v in spec.items() if k not in TIRE_OPTIONS}
    args = dict(center=(0, 0, spec["radius"] - 0.015),
                velocity=(10, 0.5, 0), omega=30, slip=(-0.1, 0.02))
    assert probe(spec, **args) == probe(legacy, **args)
    assert "heat_rate" not in probe(spec, **args)
    assert not any(k in build(Setup(scalar=True)).snapshot() for k in HEAT)


def test_thermal_runner_restart_and_feedback():
    cfg = Setup(speed=15, scalar=True, thermal=True, dry_compound=True,
                effective_radius=True, rim=True)
    car = build(cfg)
    start = car.snapshot()
    end = car.step(steer=0.5, brake=0.5, frames=100)
    assert max(end["fz"]) - min(end["fz"]) > 100
    for key in HEAT:
        assert len(start[key]) == len(end[key]) == 4
        assert np.isfinite(end[key]).all()
        assert not np.array_equal(start[key], end[key]), key
    fresh = build(cfg)
    for _ in range(100):
        replay = fresh.step(steer=0.5, brake=0.5)
    assert replay == end
    np.testing.assert_array_equal(fresh.coordinates(), car.coordinates())
    disabled = build(replace(cfg, thermal=False))
    other = disabled.step(steer=0.5, brake=0.5, frames=100)
    assert not any(key in other for key in HEAT)
    assert np.linalg.norm(np.asarray(end["fx"]) - other["fx"]) > 1


def test_failed_step_rolls_back_thermal_publication():
    cfg = Setup(length_x=1e-8, length_y=1e-8, substeps=2, scalar=True,
                stations=9, thermal=True)
    car = build(cfg)
    held = dict(gear=1, clutch=0.1, capacity=[10000] * 4)
    last = car.step(**held)
    coords = np.array(car.coordinates(include_twist=True), dtype="float64",
                      copy=True)
    with pytest.raises(RuntimeError, match="relaxation"):
        car.step(steer=9, gear=1, clutch=1, capacity=[10000] * 4)
    assert car.snapshot() == last
    np.testing.assert_array_equal(coords, car.coordinates(include_twist=True))
    with pytest.raises(RuntimeError, match="restarted"):
        car.step()
    restart = build(cfg)
    assert restart.step(**held) == last


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
