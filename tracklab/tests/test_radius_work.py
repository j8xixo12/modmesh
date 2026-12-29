"""Synthetic instantaneous work checks, not a full tire energy proof."""

import math

import numpy as np
import pytest

from solvcon import multibody as mb
from tracklab.vehicle import Setup, probe, tire_spec


@pytest.mark.parametrize("stations", [3, 9])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("road", ["flat", "lift"])
@pytest.mark.parametrize("warm", [False, True])
def test_radius_couple_and_work(stations, direction, road, warm):
    spec = tire_spec(Setup(stations=stations, effective_radius=True,
                           dry_compound=warm, thermal=warm, rolling=0))
    if warm:
        spec["heat_state"] = [80, 75, 70, 0.1]
    x, y, time = 3.2, 0.7, 0.4
    height = mb.track.surface(road, x, y, time)[0]
    axis = np.array([0.03, math.cos(0.09), math.sin(0.09)], dtype="float64")
    axis /= np.linalg.norm(axis)
    carrier = np.array([0.23, -0.11, 0.17], dtype="float64")
    carrier -= np.dot(carrier, axis) * axis
    spin = 31.0 * direction
    velocity = np.array([12.0 * direction, -0.4, -0.15], dtype="float64")
    args = dict(center=(x, y, height + spec["radius"] - 0.025),
                axis=axis, velocity=velocity, carrier=carrier, omega=spin,
                slip=(-0.08 * direction, 0.03), road=road, time=time)
    out = probe(spec, **args)
    old = probe(dict(spec, effective_radius=False), **args)
    extension = out["radius"] - out["loaded_radius"]
    assert out["active"] == stations
    assert extension > 0.001
    assert out["loaded_radius"] == pytest.approx(old["radius"])
    assert out["sx"] - old["sx"] == pytest.approx(-spin * extension)
    np.testing.assert_allclose(out["force"], old["force"], atol=1e-8)
    np.testing.assert_allclose(np.asarray(out["moment"]) - old["moment"],
                               -extension * out["fx"] * axis, atol=1e-8)
    angular = carrier + spin * axis
    work = np.dot(out["force"], velocity) + np.dot(out["moment"], angular)
    components = sum(out[k] for k in ("normal_power", "slip_power",
                                      "rolling_power", "surface_power"))
    assert work == pytest.approx(components, abs=1e-8)


@pytest.mark.parametrize("direction", [-1, 1])
def test_low_speed_effective_radius_brush_passivity(direction):
    # Fixed load and one-dimensional brush only; no transient energy claim.
    spec = tire_spec(Setup(effective_radius=True, rolling=0, camber=0,
                           trail=0))
    z = 0.012 * direction
    velocity = 0.1 * direction
    spin = 4.0 * direction
    out = probe(spec, center=(0, 0, spec["radius"] - 0.02),
                velocity=(velocity, 0, 0), omega=spin, slip=(z, 0))
    curve = spec["curve"].longitudinal
    tire = spec["curve"]
    peak = curve["mu"] * out["fz"] * (out["fz"] / tire.fz0) ** (
        curve["load_exponent"] - 1)
    stiffness = curve["stiffness"] * curve["shape"] * peak
    q = stiffness * abs(z) / (3 * out["capacity"])
    spring_force = stiffness * z * (1 - q + q * q / 3)
    assert q < 1
    assert out["radius"] > out["loaded_radius"]
    assert out["sx"] == pytest.approx(velocity - spin * out["radius"])
    stored_rate = (spec["length_x"] * spec["low_speed_scale"]
                   * spring_force * out["rate"][0])
    assert out["slip_power"] + stored_rate <= 1e-8


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
