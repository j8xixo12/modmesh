"""Synthetic engineering checks, not measured accuracy."""

from dataclasses import replace
import math

import numpy as np
import pytest

from tracklab.vehicle import Setup, build


@pytest.mark.parametrize("speed", [-30.0, 50.0])
@pytest.mark.parametrize("substeps", [2, 3])
def test_explicit_spin_does_not_drain_free_rolling_energy(speed, substeps):
    cfg = Setup(speed=speed, substeps=substeps, drag_area=0, camber=0,
                rolling=0, trail=0)
    explicit = build(cfg)
    scalar = build(replace(cfg, scalar=True))
    end = explicit.step(frames=100)
    reference = scalar.step(frames=100)
    assert abs(end["balance"]["work_error"]) < 1e-3
    assert end["omega"] == pytest.approx(reference["omega"], abs=1e-5)

    bodies = np.asarray(explicit.coordinates())[:-19].reshape(-1, 14)
    assert len(bodies) == 16
    p, dp = bodies[:, 6:10], bodies[:, 10:14]
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1, atol=1e-12,
                               rtol=0)
    np.testing.assert_allclose((p * dp).sum(axis=1), 0, atol=1e-11)
    np.testing.assert_allclose(2 * np.linalg.norm(dp[1]), np.linalg.norm(
        end["angular_velocity"]), atol=1e-12)
    assert min(np.linalg.norm(dp[-4:], axis=1)) > abs(speed)


def body_energy(s, cfg):
    engine = 0.5 * cfg.engine_inertia * (s["rpm"] * math.pi / 30) ** 2
    return s["kinetic"] - engine


def stop_and_launch(cfg):
    car = build(cfg)
    start = car.snapshot()
    moving = car.step(brake=1, frames=300)
    assert moving["speed"] > 0
    assert sum(t["force"][0] for t in moving["tires"]) < 0
    assert moving["brake_power"] <= 1e-7

    car.step(brake=1, frames=180)
    peak_x = -math.inf
    rebound_distance = rebound_speed = 0.0
    crossed = False
    for _ in range(100):
        s = car.step(brake=1, frames=5)
        peak_x = max(peak_x, s["position"][0])
        rebound_distance = max(rebound_distance, peak_x - s["position"][0])
        rebound_speed = max(rebound_speed, -s["speed"])
        crossed |= s["speed"] < 0
        assert s["brake_power"] <= 1e-7
    assert crossed
    assert rebound_distance < 0.05  # m, sampled every 15 ms
    assert rebound_speed < 0.25  # m/s, sampled, not eventual standing speed

    settled = car.step(brake=1, frames=400)
    standing = car.step(brake=1, frames=400)
    assert abs(standing["position"][0] - settled["position"][0]) < 0.001
    assert np.linalg.norm(standing["velocity"]) < 1e-4
    assert abs(body_energy(standing, cfg)) < 0.01
    assert max(map(abs, standing["omega"])) < 1e-6
    assert abs(sum(t["force"][0] for t in standing["tires"])) < 1.0
    assert standing["brake_power"] <= 1e-7
    assert standing["balance"]["work"]["brake"] < -1000

    released = car.step(frames=100)
    assert abs(released["position"][0] - standing["position"][0]) < 0.01
    launched = car.step(gear=1, clutch=0.8, throttle=0.5, frames=400)
    assert launched["speed"] > 1.0
    assert launched["position"][0] > released["position"][0] + 0.5
    assert max(map(abs, launched["brake_torque"])) < 0.01  # N m
    return (standing["position"][0] - start["position"][0],
            rebound_distance, rebound_speed, launched["speed"])


@pytest.mark.parametrize("abs_enabled", [False, True])
def test_hard_stop_rebound_and_relaunch(abs_enabled):
    results = []
    for scalar, substeps in ((True, 2), (False, 3)):
        cfg = Setup(speed=15, scalar=scalar, substeps=substeps,
                    abs_enabled=abs_enabled)
        results.append(stop_and_launch(cfg))
    np.testing.assert_allclose(results[0], results[1], atol=0.01, rtol=0.02)


@pytest.mark.parametrize("abs_enabled", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
def test_low_speed_braking_direction(direction, abs_enabled):
    cfg = Setup(speed=3 * direction, scalar=True, substeps=2,
                abs_enabled=abs_enabled)
    car = build(cfg)
    start = car.snapshot()
    moving = car.step(brake=1, frames=40)
    assert direction * moving["speed"] > 1
    assert direction * sum(t["force"][0] for t in moving["tires"]) < -1000
    assert moving["brake_power"] < 0
    settled = car.step(brake=1, frames=1000)
    standing = car.step(brake=1, frames=300)
    assert direction * (standing["position"][0] - start["position"][0]) > 0
    assert abs(standing["position"][0] - settled["position"][0]) < 0.001
    assert np.linalg.norm(standing["velocity"]) < 1e-4
    assert abs(body_energy(standing, cfg)) < 0.01
    assert abs(sum(t["force"][0] for t in standing["tires"])) < 1.0
    assert standing["brake_power"] <= 1e-7


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
