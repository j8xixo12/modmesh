"""Static alignment on the synthetic MX5 suspension and tire model."""

import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import kc
from tracklab import fixed, validation
from tracklab.geometry import vehicle_model
from tracklab.vehicle import ALIGNMENT_LIMITS, Setup, Suspension, build, design


@pytest.mark.parametrize("name", ALIGNMENT_LIMITS)
def test_alignment_limits(name):
    lo, hi = ALIGNMENT_LIMITS[name]
    for value in (lo, hi):
        assert getattr(Suspension(**{name: value}), name) == value
    for value in (lo - 0.01, hi + 0.01, math.nan, math.inf, True, "0"):
        with pytest.raises(ValueError, match=name):
            Suspension(**{name: value})


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
def test_zero_alignment_preserves_geometry(profile):
    baseline = vehicle_model(profile)
    adjusted = vehicle_model(profile)
    Suspension(1, 1, 1, 1, 1, 1).apply(adjusted)

    for axle in ("front", "rear"):
        original = getattr(baseline, axle)
        model = getattr(adjusted, axle)
        np.testing.assert_array_equal(model.spin_axis, original.spin_axis)
        for name, point in original.hp.items():
            np.testing.assert_array_equal(model.hp[name], point)
        assert model.spring_k == original.spring_k
        assert model.spring_c == original.spring_c
        assert model.arb["k"] == original.arb["k"]


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
def test_adjusted_alignment_and_link_geometry(profile):
    adjustment = Suspension(front_camber=1.25, rear_camber=-1.5, caster=2,
                            front_toe=0.5, rear_toe=-0.4)
    baseline, adjusted = (vehicle_model(profile) for _ in range(2))
    adjustment.apply(adjusted)

    for axle in ("front", "rear"):
        original = getattr(baseline, axle)
        model = getattr(adjusted, axle)
        np.testing.assert_array_equal(model.hp["wheel_center"],
                                      original.hp["wheel_center"])
        for link in model.links:
            _, inner, _ = model.links[link]
            np.testing.assert_array_equal(model.hp[inner], original.hp[inner])
        toe_link = "tie_rod" if axle == "front" else "toe_link"
        assert abs(model.link_length(toe_link)
                   - original.link_length(toe_link)) > 1e-5
        for point in ("spring_upright", "arb_upright"):
            assert np.linalg.norm(model.hp[point] - original.hp[point]) > 1e-5
        if axle == "front":
            for arm in ("upper", "lower"):
                np.testing.assert_array_equal(model.hp[arm + "_front_outer"],
                                              model.hp[arm + "_rear_outer"])

        travels = [-0.03, 0.0, 0.03]
        before = kc.bump_sweep(multibody, original, travels)
        channels = ("camber", "toe", "caster") if axle == "front" else (
            "camber", "toe")
        for corner in (model, model.mirrored()):
            after = kc.bump_sweep(multibody, corner, travels)
            assert after["completed"] and before["completed"]
            for channel in channels:
                field = channel if channel == "caster" else f"{axle}_{channel}"
                delta = math.radians(getattr(adjustment, field))
                assert after[channel][1] - before[channel][1] == pytest.approx(
                    delta, abs=1e-8)
            assert abs(after["motion_ratio"][-1]
                       - before["motion_ratio"][-1]) > 1e-5


def test_caster_alone_changes_the_steering_response():
    baseline, adjusted = (vehicle_model() for _ in range(2))
    Suspension(caster=2.0).apply(adjusted)
    np.testing.assert_array_equal(adjusted.front.spin_axis,
                                  baseline.front.spin_axis)
    racks = [0.0, -0.01, 0.0, 0.01]
    before = kc.steer_sweep(multibody, baseline.front, racks)
    after = kc.steer_sweep(multibody, adjusted.front, racks)
    assert before["completed"] and after["completed"]
    assert abs(after["camber"][-1] - before["camber"][-1]) > 1e-4


@pytest.mark.parametrize("substeps", [3, 24])
def test_alignment_preserves_chassis_launch_and_driveline(substeps):
    setup = fixed.demo().setup(substeps)
    adjusted = Suspension(front_camber=-0.5, rear_toe=0.05, caster=0.5)
    a, b = [build(setup, suspension=s).coordinates(
        include_twist=True).ndarray.copy() for s in (Suspension(), adjusted)]
    validation.check_launch_state(a, b, aligned=True)
    with pytest.raises(ValueError, match="initial mechanical"):
        validation.check_launch_state(a, b, aligned=False)
    for index in (14, 17, -4, -1):
        changed = b.copy()
        changed[index] += 1e-6
        with pytest.raises(ValueError, match="initial mechanical"):
            validation.check_launch_state(a, changed, aligned=True)


def test_runner_preloads_adjusted_geometry():
    setup = Setup(stations=3)
    adjustment = Suspension(front_camber=-2.0, rear_camber=1.0,
                            caster=2.0, front_toe=0.5, rear_toe=0.3)
    adjusted = vehicle_model(setup.profile)
    adjustment.apply(adjusted)
    _, loads = design(adjusted, setup)

    baseline = build(setup).snapshot()
    snapshot = build(setup, suspension=adjustment).snapshot()
    assert snapshot["fz"] == pytest.approx(np.repeat(loads, 2))
    assert np.linalg.norm(snapshot["acceleration"]) < 1e-10
    assert snapshot["fz"] != pytest.approx(baseline["fz"], abs=1e-5, rel=0)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
