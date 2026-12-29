"""Exercise calibrated drive and brake settings through the native runner."""

from dataclasses import dataclass, make_dataclass, replace
from itertools import combinations
import math

import numpy as np
import pytest

from solvcon import multibody as mb
from tracklab.vehicle import PERIOD, Setup, build


@dataclass(frozen=True)
class CalibratedSetup(Setup):
    full_load_scale: float = 1.0
    pressure_time: float = 0.08
    release_time: float = 0.08

    def __post_init__(self):
        # Let malformed settings reach the native constructor.
        pass


def test_defaults_match_uncalibrated_runner():
    # The Python module exposes the native track binding dynamically.
    native_track = getattr(mb, "track")
    assert native_track.CALIBRATED_DRIVE is True
    legacy = build(Setup(speed=15, rpm=2900, abs_enabled=False))
    calibrated = build(CalibratedSetup(speed=15, rpm=2900, abs_enabled=False))
    assert calibrated.snapshot() == legacy.snapshot()
    for command in (dict(throttle=0.7, clutch=1, gear=3),
                    dict(brake=0.6), {}):
        assert calibrated.step(**command, frames=20) == legacy.step(
            **command, frames=20)
        np.testing.assert_array_equal(
            calibrated.coordinates(include_twist=True).ndarray,
            legacy.coordinates(include_twist=True).ndarray,
        )


def test_full_load_scale_changes_powered_drive_but_not_closed_throttle():
    setup = CalibratedSetup(speed=15, rpm=2900, full_load_scale=0.5)
    low = build(setup)
    high = build(replace(setup, full_load_scale=1.5))
    assert low.step(frames=10) == high.step(frames=10)

    low_drive = low.step(throttle=1, clutch=1, gear=3, frames=40)
    high_drive = high.step(throttle=1, clutch=1, gear=3, frames=40)
    low_torque = low_drive["powertrain"]["engine_torque"]
    assert 0 < low_torque < high_drive["powertrain"]["engine_torque"]
    assert 0 < sum(low_drive["drive_torque"]) < sum(high_drive["drive_torque"])
    assert low_drive["speed"] < high_drive["speed"]


@pytest.mark.parametrize("released_pedal", [0.0, 0.1])
def test_brake_build_and_release_use_independent_time_constants(
        released_pedal):
    setup = CalibratedSetup(speed=15, abs_enabled=False,
                            pressure_time=0.04, release_time=0.02)
    fast = build(setup)
    slow_build = build(replace(setup, pressure_time=0.16))
    slow_release = build(replace(setup, release_time=0.12))

    frames = 20
    duration = PERIOD * frames
    pedal = 0.6
    fast_rise = fast.step(brake=pedal, frames=frames)
    slow_rise = slow_build.step(brake=pedal, frames=frames)
    assert fast_rise == slow_release.step(brake=pedal, frames=frames)
    assert all(fast_cap > slow_cap > 0 for fast_cap, slow_cap in zip(
        fast_rise["brake_capacity"], slow_rise["brake_capacity"], strict=True))
    rise = -math.expm1(-duration / 0.04)
    rise_ratio = rise / -math.expm1(-duration / 0.16)
    slow_pressure = np.array(slow_rise["pressure"], dtype="float64")
    np.testing.assert_allclose(fast_rise["pressure"],
                               slow_pressure * rise_ratio, rtol=1e-6)

    pressure = np.array(fast_rise["pressure"], dtype="float64")
    target = pressure * (released_pedal / pedal) / rise
    for runner, tau in ((fast, 0.02), (slow_release, 0.12)):
        released = runner.step(brake=released_pedal, frames=frames)
        expected = target + (pressure - target) * math.exp(-duration / tau)
        np.testing.assert_allclose(released["pressure"], expected, rtol=1e-6)
        assert sum(released["brake_capacity"]) < sum(
            fast_rise["brake_capacity"])


RANGES = {
    "full_load_scale": (0.5, 1.5),
    "pressure_time": (0.01, 0.5),
    "release_time": (0.01, 0.5),
}


@pytest.mark.parametrize("index", [0, 1])
def test_accepts_calibration_boundaries(index):
    build(CalibratedSetup(**{key: bounds[index]
                             for key, bounds in RANGES.items()}))


@pytest.mark.parametrize("keys", [*combinations(RANGES, 1),
                                  *combinations(RANGES, 2)])
def test_rejects_partial_calibration(keys):
    setup_type = make_dataclass(
        "PartialSetup", [(key, float) for key in keys],
        bases=(Setup,), frozen=True, kw_only=True,
        namespace={"__post_init__": CalibratedSetup.__post_init__},
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        build(setup_type(**{key: RANGES[key][0] for key in keys}))


@pytest.mark.parametrize("key,bounds", RANGES.items())
def test_rejects_invalid_calibration_values(key, bounds):
    lower, upper = bounds
    for value in (0.0, lower - 0.001, upper + 0.001, math.nan, math.inf,
                  -math.inf, "0.5", None, True):
        with pytest.raises(ValueError, match=key):
            build(replace(CalibratedSetup(), **{key: value}))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
