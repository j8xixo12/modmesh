import math

import numpy as np
import pytest

from solvcon import multibody as mb
from tracklab.vehicle import Setup, probe, tire_spec


@pytest.mark.parametrize("index", range(3))
def test_invalid_surface_query(index):
    xyz = [0.0] * 3
    xyz[index] = math.nan
    with pytest.raises(ValueError):
        mb.track.surface("bump", *xyz)


@pytest.mark.parametrize("stations", [1, 3, 9])
@pytest.mark.parametrize("magic", [False, True])
def test_flat_load_and_free_rolling(stations, magic):
    spec = tire_spec(Setup(stations=stations, magic_formula=magic))
    depth = 0.01
    z = spec["radius"] - depth
    result = probe(spec, center=(0, 0, z), velocity=(10, 0, 0),
                   omega=10 / z)
    assert result["active"] == stations
    assert result["fz"] == pytest.approx(spec["stiffness"] * depth)
    assert sum(result["loads"]) == pytest.approx(result["fz"])
    assert result["normal_energy"] == pytest.approx(
        0.5 * spec["stiffness"] * depth ** 2)
    assert result["sx"] == pytest.approx(0, abs=1e-12)
    assert result["rate"] == pytest.approx((0, 0), abs=1e-12)
    assert result["fx"] == pytest.approx(0, abs=1e-12)
    assert result["fy"] == pytest.approx(0, abs=1e-12)


def test_rest_bristles_and_transient_relaxation():
    spec = tire_spec(Setup(rolling=0))
    z = spec["radius"] - 0.01
    rest = probe(spec, center=(0, 0, z), slip=(0.02, -0.01))
    assert rest["rate"] == pytest.approx((0, 0))
    assert rest["fx"] > 0 > rest["fy"]

    speed, spin, dt = 10.0, 33.0, 0.0001
    slip = 0.0
    for _ in range(1000):
        out = probe(spec, center=(0, 0, z), velocity=(speed, 0, 0),
                    omega=spin, slip=(slip, 0))
        slip += dt * out["rate"][0]
    equilibrium = (spin * z - speed) / speed
    exact = equilibrium * (1 - math.exp(-speed * 0.1 / spec["length_x"]))
    assert slip == pytest.approx(exact, abs=2e-5)
    assert out["fx"] > 0


@pytest.mark.parametrize("magic", [False, True])
@pytest.mark.parametrize("slip", [(10, 0), (0, -10), (10, -10)])
def test_saturation_and_signs(magic, slip):
    spec = tire_spec(Setup(magic_formula=magic, rolling=0))
    z = spec["radius"] - 0.01
    out = probe(spec, center=(0, 0, z), velocity=(10, 0, 0), slip=slip)
    assert math.hypot(out["fx"], out["fy"]) <= out["capacity"] + 1e-9
    if slip[0]:
        assert out["fx"] > 0
    if slip[1]:
        assert out["fy"] < 0
    if not magic:
        assert math.hypot(out["fx"], out["fy"]) == pytest.approx(
            out["capacity"])


@pytest.mark.parametrize("stations", [1, 3, 9])
def test_split_grip_and_station_weights(stations):
    spec = tire_spec(Setup(stations=stations, rolling=0))
    z = spec["radius"] - 0.01
    high = probe(spec, center=(0, -1, z), road="split", slip=(10, 0))
    low = probe(spec, center=(0, 1, z), road="split", slip=(10, 0))
    mixed = probe(spec, center=(0, 0, z), road="split", slip=(10, 0))
    assert low["fz"] == pytest.approx(high["fz"])
    assert low["capacity"] == pytest.approx(0.45 * high["capacity"])
    assert mixed["capacity"] == pytest.approx(
        0.5 * (high["capacity"] + low["capacity"]))
    sharp = probe(spec, center=(0, 0, z), road="split_step", slip=(10, 0))
    fraction = 0 if stations == 1 else 0.25
    assert sharp["capacity"] == pytest.approx(
        high["capacity"] * (1 - 0.55 * fraction))
    y = np.linspace(-0.2, 0.2, 201, dtype="float64")
    load = [probe(spec, center=(0, pos, z), road="split")["capacity"]
            for pos in y]
    assert max(np.diff(load)) < 1e-8
    assert max(abs(np.diff(load))) < high["capacity"] * 0.025


@pytest.mark.parametrize("speed", [-10, 10])
def test_lock_reverse_and_rolling_resistance(speed):
    spec = tire_spec()
    z = spec["radius"] - 0.01
    locked = probe(spec, center=(0, 0, z), velocity=(speed, 0, 0))
    assert locked["rate"][0] * speed < 0
    rolling = probe(spec, center=(0, 0, z), velocity=(speed, 0, 0),
                    omega=speed / z)
    expected = -spec["rolling"] * z * rolling["fz"]
    expected *= math.tanh(speed / z)
    assert rolling["my"] == pytest.approx(expected)
    assert rolling["rolling_power"] <= 0


def test_no_tension_and_lift_recontact():
    spec = tire_spec()
    z = spec["radius"] - 0.01
    separating = probe(spec, center=(0, 0, z), velocity=(0, 0, 100))
    assert separating["fz"] == 0
    assert separating["active"] == 0
    high = spec["radius"] + 0.02
    lifted = probe(spec, center=(0, 0, high), road="lift", time=0)
    contact = probe(spec, center=(0, 0, high), road="lift", time=1)
    assert lifted["active"] == 0
    assert contact["fz"] == pytest.approx(spec["stiffness"] * 0.02)


@pytest.mark.parametrize("road,center,time", [
    ("lift", (0, 0, 0.32), 0.5),
    ("bank", (18, 0.4, 0.3), 0.0),
    ("rumble", (10.2, 0.8, 0.3), 0.0),
])
@pytest.mark.parametrize("stations", [1, 3, 9])
def test_power_conjugacy(road, center, time, stations):
    spec = tire_spec(Setup(stations=stations))
    angle = 0.08
    axis = (0, math.cos(angle), math.sin(angle))
    velocity = np.array((8.0, 0.3, -0.1), dtype="float64")
    carrier = np.array((0.2, 0.0, 0.1), dtype="float64")
    omega = 25.0
    angular = carrier + omega * np.array(axis, dtype="float64")
    out = probe(spec, center=center, velocity=velocity, axis=axis,
                carrier=carrier, omega=omega, slip=(0.03, -0.02),
                road=road, time=time)
    assert out["active"] > 0
    body_power = np.dot(out["force"], velocity)
    body_power += np.dot(out["moment"], angular)
    components = (out["normal_power"] + out["slip_power"]
                  + out["rolling_power"] + out["surface_power"])
    assert body_power == pytest.approx(components, abs=1e-8)


def test_surface_derivatives_and_sharp_road():
    h = 1e-5
    x, y, t = 10.2, 0.8, 0.4
    surface = mb.track.surface("rumble", x, y, t)
    for index, delta in enumerate(((h, 0, 0), (0, h, 0), (0, 0, h)), 1):
        plus = mb.track.surface("rumble", x + delta[0], y + delta[1],
                                t + delta[2])[0]
        minus = mb.track.surface("rumble", x - delta[0], y - delta[1],
                                 t - delta[2])[0]
        assert surface[index] == pytest.approx((plus - minus) / (2 * h),
                                               abs=1e-8)
    spec = tire_spec(Setup(stations=9))
    out = probe(spec, center=(x, y, 0.3), road="rumble")
    assert out["active"] > 0
    assert all(math.isfinite(v) for v in out["force"] + out["moment"])
    assert out["material"] == 1


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
