# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Compare quarter-car ride and modes with the linear corner model."""

import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import ride, road
from solvcon.multibody.suspension.model import CornerModel


def test_corner_engine_equals_linear_model_on_the_same_record():
    model = CornerModel.load("macpherson_front")
    mass = model.raw["vehicle"]["corner_mass"]
    speed = 60.0 / 3.6
    prof = road.RoadProfile.sine(0.002, speed / 2.0, cycles=24)
    run = ride.simulate(multibody, model, mass,
                        ride.point_road_input(prof, speed, 12.0),
                        settle=2.0)
    assert run["airborne"] == 0.0
    assert len(run["poses"]) == len(run["pose_times"])
    assert {"chassis", "upright", "road"} <= set(run["poses"][0])
    lin = ride.LinearCorner(multibody, model, mass)
    # The linear model driven by the recorded road (frequency domain).
    t, y = run["time"], run["road"]
    spec = np.fft.rfft(y - np.mean(y))
    freq = np.maximum(np.fft.rfftfreq(y.size, t[1] - t[0]), 1e-6)
    resp = lin.response(freq)
    keep = t >= 2.0
    same = {key: np.fft.irfft(spec * resp[key], y.size) for key in resp}
    assert run["body_acc_rms"] == pytest.approx(
        np.std(same["body_acc"][keep]), rel=0.03)
    assert run["tire_load_ratio"] == pytest.approx(
        np.std(same["tire_force"][keep]) / lin.static_load, rel=0.05)
    assert run["travel_std"] == pytest.approx(
        np.std(same["travel"][keep]), rel=0.03)


@pytest.mark.parametrize("stem", [
    "race_front_corner", "macpherson_front", "fsae_front_pullrod",
    "five_link_rear", "semi_trailing_rear", "virtual_kingpin_front"])
def test_linear_corner_modes_match_state_eigenvalues(stem):
    model = CornerModel.load(stem)
    mass = model.raw.get("vehicle", {}).get("corner_mass") or 200.0
    lin = ride.LinearCorner(multibody, model, mass)
    n = lin.M.shape[0]
    first = np.block([[np.zeros((n, n)), np.eye(n)],
                      [-np.linalg.solve(lin.M, lin.K),
                       -np.linalg.solve(lin.M, lin.C)]])
    lam = np.linalg.eigvals(first)
    lam = lam[lam.imag > 0.0]
    lam = lam[np.argsort(np.abs(lam))]
    modes = lin.modes()
    np.testing.assert_allclose([m[0] for m in modes],
                               np.abs(lam) / (2.0 * math.pi), rtol=1e-3)
    np.testing.assert_allclose([m[1] for m in modes],
                               -lam.real / np.abs(lam), rtol=1e-3)
    assert all(abs(abs(m[2]).max() - 1.0) < 1e-12 for m in modes)
