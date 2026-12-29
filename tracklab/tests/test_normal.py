"""Normal contact work on synthetic roads."""

import math

import numpy as np
import pytest

from solvcon import multibody as mb
from tracklab.vehicle import Setup, build, probe, tire_spec


ROADS = [
    ("flat", 3.2, 0.7, 0.4),
    ("kerb", 9.3, 0.68, 0.4),
    ("bump", 8.5, 0.7, 0.4),
    ("bank", 10.0, 0.7, 0.4),
    ("rumble", 10.2, 0.7, 0.4),
    ("hill", 20.0, 0.7, 0.4),
    ("lift", 3.2, 0.7, 0.4),
]


def spec_for(stations, damping):
    spec = tire_spec(Setup(stations=stations, rolling=0, trail=0, camber=0,
                           low_speed_damping=0))
    spec["damping"] = damping
    return spec


def advance(axis, angular, dt):
    moved = axis + dt * np.cross(angular, axis)
    return moved / np.linalg.norm(moved)


@pytest.mark.parametrize("road,x,y,time", ROADS)
@pytest.mark.parametrize("stations", [1, 3, 9])
@pytest.mark.parametrize("damping", [0.0, 1000.0])
def test_normal_energy_rate(road, x, y, time, stations, damping):
    spec = spec_for(stations, damping)
    height = mb.track.surface(road, x, y, time)[0]
    center = np.array((x, y, height + spec["radius"] - 0.025), dtype="float64")
    axis = np.array((0.03, math.cos(0.08), math.sin(0.08)), dtype="float64")
    axis /= np.linalg.norm(axis)
    velocity = np.array((1.3, -0.27, -0.19), dtype="float64")
    carrier = np.array((0.23, -0.11, 0.17), dtype="float64")
    spin = 7.0
    angular = carrier + spin * axis
    out = probe(spec, center=center, axis=axis, velocity=velocity,
                carrier=carrier, omega=spin, road=road, time=time)
    assert out["active"] > 0
    dt = 1e-6
    energies = [
        probe(spec, center=center + sign * dt * velocity,
              axis=advance(axis, angular, sign * dt), road=road,
              time=time + sign * dt)["normal_energy"]
        for sign in (1, -1)
    ]
    rate = (energies[0] - energies[1]) / (2 * dt)
    work_rate = (np.dot(out["force"], velocity)
                 + np.dot(out["moment"], angular) - out["surface_power"])
    assert work_rate == pytest.approx(out["normal_power"], abs=1e-9)
    if damping:
        assert work_rate + rate <= 1e-3
    else:
        assert work_rate == pytest.approx(-rate, abs=1e-3)


@pytest.mark.parametrize("stations", [1, 3, 9])
def test_normal_pure_spin(stations):
    spec = spec_for(stations, 0)
    axis = (0, math.cos(0.11), math.sin(0.11))
    center = (0, 0, spec["radius"] - 0.02)
    still = probe(spec, center=center, axis=axis)
    spinning = probe(spec, center=center, axis=axis, omega=47)
    assert still["active"] > 0
    assert spinning["normal_energy"] == pytest.approx(still["normal_energy"])
    assert spinning["normal_power"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("stations", [1, 3, 9])
def test_normal_closed_camber_cycle(stations):
    spec = spec_for(stations, 0)
    count = 2048
    dt = 2 * math.pi / count
    work = 0.0
    for i in range(count):
        t = (i + 0.5) * dt
        angle = 0.11 + 0.05 * math.sin(t)
        angle_rate = 0.05 * math.cos(t)
        compression = 0.014 - 0.008 * math.cos(t)
        z = spec["radius"] * math.cos(angle) - compression
        vz = -spec["radius"] * math.sin(angle) * angle_rate
        vz -= 0.008 * math.sin(t)
        out = probe(spec, center=(0, 0, z), velocity=(0, 0, vz),
                    axis=(0, math.cos(angle), math.sin(angle)),
                    carrier=(angle_rate, 0, 0))
        assert out["active"] > 0
        work += out["normal_power"] * dt
    assert work == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("road", ["flat", "circuit"])
@pytest.mark.parametrize("stations", [1, 3, 9])
@pytest.mark.parametrize("scalar", [False, True])
def test_normal_initial_free_rolling(road, stations, scalar):
    state = build(Setup(road=road, speed=12, stations=stations,
                        scalar=scalar)).snapshot()
    active = [t for t in state["tires"] if t["active"]]
    assert active
    assert all(abs(t["sx"]) < 1e-9 for t in active)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
