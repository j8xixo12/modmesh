"""Check launch isolation, command timing, and the paired suspension API."""

from dataclasses import asdict, replace
import math

import numpy as np
import pytest

from tracklab import fixed, paired, recording
from tracklab.geometry import vehicle_model
from tracklab.vehicle import Suspension, build, design


CAL = {"centre_deg": -3.0, "hand_sign": -1}


def rows():
    time = np.arange(0, 4_010_000, 3000, dtype="int64")
    data = np.zeros((len(time), 8), dtype="float64")
    data[:, 0] = time
    data[:, 1:] = [25, 4700, -23, 15, 22, 3, 0]
    return data


def test_exact_release_has_priority_over_older_row():
    data = rows()
    data[2, 3:6] = [2.0, 30.0, 0.0]
    data[3, 3:6] = [12.0, 0.0, 30.0]
    w = fixed._window(data, 0, CAL, 1)
    steps = w.commands()
    assert w.speed_m_s == 25 and w.engine_rpm == 4700
    assert len(steps) == 1332 and len(w.controls) == 666
    assert steps[0] == steps[1] == dict(
        steer=math.radians(20), throttle=0.15, brake=0.22, gear=3, clutch=1)
    assert steps[2] == steps[3] == dict(
        steer=math.radians(-5), throttle=0.3, brake=0, gear=3, clutch=1)
    data[2, 0] += 1
    shifted = fixed._window(data, 0, CAL, 1)
    assert shifted.commands()[2] == steps[0]
    assert shifted.ages_us[1] == 3000
    steps[0]["brake"] = 1
    assert w.commands()[0]["brake"] == 0.22 and steps[1]["brake"] == 0.22


def test_ignore_response_after_launch_and_signals_at_window_end():
    data = rows()
    baseline = fixed._window(data, 0, CAL, 1)
    data[1:, 1:3] = [1, 1]
    data[fixed.FRAMES:, 3:] = [40, 65, 75, 2.5, 100]
    assert fixed._window(data, 0, CAL, 1) == baseline


@pytest.mark.parametrize("col, value", [
    (3, np.nan), (4, -0.01), (5, 100.01), (6, 3.1), (6, 4), (7, 0.1),
])
def test_intervening_bad_row_cannot_hide_between_controls(col, value):
    data = rows()
    data[11, col] = value
    with pytest.raises(ValueError):
        fixed._window(data, 0, CAL, 1)


def test_no_truncation_future_fill_or_stale_driver():
    data = rows()
    with pytest.raises(ValueError, match="clock"):
        fixed._window(data[1:], 0, CAL, 1)
    with pytest.raises(ValueError, match="clock"):
        fixed._window(data[:fixed.FRAMES], 0, CAL, 1)
    with pytest.raises(ValueError, match="stale"):
        fixed._window(np.vstack([data[:1], data[24:]]), 0, CAL, 1)


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf, -math.inf, True, "1",
                                 None, 10**1000])
def test_suspension_cannot_accept_an_invalid_multiplier(bad):
    for name in paired.rate_settings(paired.BASE):
        with pytest.raises(ValueError, match=name):
            Suspension(**{name: bad})


def test_suspension_accepts_outside_old_limits_and_zero_coefficients():
    for name in paired.rate_settings(paired.BASE):
        for factor in (0.25, 2.0):
            assert getattr(Suspension(**{name: factor}), name) == factor
        if name.endswith("_spring"):
            with pytest.raises(ValueError, match=name):
                Suspension(**{name: 0})
        else:
            assert getattr(Suspension(**{name: 0}), name) == 0


def test_scaled_rate_overflow_and_impossible_preload():
    with pytest.raises(ValueError, match="front_spring"):
        Suspension(front_spring=1e308).apply(vehicle_model())
    with pytest.raises(ValueError, match="preload"):
        build(suspension=Suspension(front_spring=5e-324))
    with pytest.raises(ValueError, match="preload"):
        build(suspension=Suspension(front_spring=1e16))


def test_zero_damping_and_bar_stiffness_keep_the_hardware_at_launch():
    factors = Suspension(front_spring=0.4, rear_spring=1.6, front_damper=0,
                         rear_damper=0, front_bar=0, rear_bar=0)
    model = vehicle_model()
    factors.apply(model)
    for axle in (model.front, model.rear):
        assert axle.spring_c == axle.arb["k"] == 0

    window = fixed.demo()
    baseline = build(window.setup()).snapshot()
    runner = build(window.setup(), suspension=factors)
    launch = runner.snapshot()
    for key in ("mass", "bodies", "fz", "position", "travel"):
        np.testing.assert_array_equal(launch[key], baseline[key])
    snapshot = runner.step(**window.commands()[0], frames=10)
    assert math.isfinite(snapshot["time"])


@pytest.mark.parametrize("factor", [0.35, 1.25, 1.75])
def test_independent_axle_rates_and_spring_preload_compensation(factor):
    w = fixed.demo()
    original = vehicle_model()
    models, loads = design(original, w.setup())
    for key in paired.rate_settings(paired.BASE):
        tuned = vehicle_model()
        Suspension(**{key: factor}).apply(tuned)
        other, other_loads = design(tuned, w.setup())
        assert loads == other_loads
        for side in models:
            a, b = models[side], other[side]
            axle = side.split("_")[0]
            for part, x, y in (
                    ("spring", a.spring_k, b.spring_k),
                    ("damper", a.spring_c, b.spring_c),
                    ("bar", a.arb["k"], b.arb["k"])):
                assert y == x * (factor if f"{axle}_{part}" == key else 1.0)
            assert b.spring_k * b.spring_free_offset == pytest.approx(
                a.spring_k * a.spring_free_offset, abs=1e-8)
            assert b.tire_k == a.tire_k
            np.testing.assert_array_equal(b.spin_axis, a.spin_axis)


def test_private_command_receipt_and_frozen_selection(tmp_path):
    windows = [replace(fixed.demo(), group=i % 5 + 1) for i in range(22)]
    path = tmp_path / "commands.json"
    data = dict(format=fixed._FORMAT, windows=list(map(asdict, windows)))
    fixed.write_json(path, data)
    receipt = tmp_path / "receipt.json"
    fixed.write_json(receipt, {"commands": recording.checksum(path)})
    assert fixed.load(tmp_path) == tuple(windows)
    with pytest.raises(FileExistsError):
        fixed.write_json(path, {})
    with pytest.raises(ValueError, match="incomplete"):
        fixed._check(windows[:-1])
    path.write_text("{}")
    with pytest.raises(ValueError, match="damaged"):
        fixed.load(tmp_path)


@pytest.fixture(scope="module")
def example():
    return paired.pair(fixed.demo(), paired.REAR_BAR)


def test_matched_driver_changes_wheel_load_and_body_response(example):
    a, b = example
    left, right = a.telemetry.arrays(), b.telemetry.arrays()
    for name in ("time_s", "steer_rad", "throttle", "brake", "gear",
                 "clutch"):
        np.testing.assert_array_equal(left[name], right[name])
    assert np.max(left["drive_torque_nm"][:, 2:]) > 10
    assert np.max(abs(left["brake_torque_nm"])) > 10
    x, y = paired.measures(left), paired.measures(right)
    assert y["rear_load_rms_n"] > x["rear_load_rms_n"] + 25
    assert y["front_load_rms_n"] < x["front_load_rms_n"] - 25
    assert y["roll_rms_deg"] < x["roll_rms_deg"]
    assert paired.separation(left, right)["end_separation_m"] > 0
    left["steer_rad"][-1] += 0.01
    with pytest.raises(ValueError, match="steer_rad"):
        paired.check_inputs(a.window, left)
    with pytest.raises(ValueError, match="driver"):
        paired.check_pair(a, replace(b, window=replace(b.window, gear=4)))
    wrong = dict(b.trace.series)
    wrong["state"] = wrong["state"].copy()
    wrong["state"][0, -1] += 1e-9
    with pytest.raises(ValueError, match="initial"):
        paired.check_pair(a, replace(b, trace=replace(b.trace, series=wrong)))


def test_saved_pair_is_exclusive_and_uses_native_playback(example, tmp_path):
    target = tmp_path / "pair"
    paired.save_pair(target, *example)
    assert target.stat().st_mode & 0o077 == 0
    for name, capture in zip("AB", example, strict=True):
        path = target / f"{name}.npz"
        assert path.stat().st_mode & 0o077 == 0
        with np.load(path, allow_pickle=False) as f:
            for key, value in capture.telemetry.arrays().items():
                np.testing.assert_array_equal(f[key], value)
    with pytest.raises(FileExistsError):
        paired.save_pair(target, *example)


def test_rms_load_difference_and_transient_exclusion(example):
    data = example[0].telemetry.arrays()
    data["fz_n"][:] = [4, 5, 4, 2]
    data["fz_n"][:167] = [100, 0, 0, 100]
    data["fz_n"][-1, 3] = 8
    result = paired.measures(data)
    n = fixed.FRAMES + 1 - 167
    assert result["front_load_rms_n"] == 1
    assert result["rear_load_rms_n"] == pytest.approx(
        math.sqrt(((n - 1) * 4 + 16) / n))


def test_peak_travel_uses_launch_zero_and_only_scored_samples(example):
    data = example[0].telemetry.arrays()
    travel = data["travel_m"]
    travel[:] = [0.021, 0.012, 0.008, 0.015]
    travel[1:167] += 0.05
    travel[167, 1] -= 0.011
    travel[-1, 2] += 0.007
    result = paired.measures(data)
    assert result["front_peak_travel_mm"] == pytest.approx(11)
    assert result["rear_peak_travel_mm"] == pytest.approx(7)


def test_loaded_baseline_cannot_change_method_or_suspension(example):
    a, b = example
    for bad, n in ((b, 3), (a, 24)):
        with pytest.raises(ValueError, match="wrong baseline"):
            paired.pair(a.window, paired.REAR_BAR, n, baseline=bad)


def test_verification_compares_each_setup_only_to_itself(monkeypatch):
    def fake_pair(window, factors, level, **kwargs):
        return tuple(paired.Capture(window, s, (s, level), None)
                     for s in (paired.BASE, factors))

    def comparison(coarse, fine):
        assert coarse[0] == fine[0]
        assert coarse[1] < fine[1]
        ok = (coarse[0], coarse[1], fine[1]) != (paired.REAR_BAR, 3, 24)
        return dict(ok=ok, failures=[] if ok else ["abs_mode"])

    monkeypatch.setattr(paired, "pair", fake_pair)
    monkeypatch.setattr(paired, "compare", comparison)
    levels = []
    pair, result = paired.verified_pair(fixed.demo(), paired.REAR_BAR,
                                        progress=levels.append)
    assert levels == [3, 12, 24]
    assert pair[1].trace == (paired.REAR_BAR, 24)
    assert not result["passed"]
    assert result["failures"] == ["3_vs_24 B: abs_mode"]
    assert all(set(cars) == {"A", "B"} for cars in result["checks"].values())
    assert set(result["checks"]) == {"3_vs_12", "3_vs_24", "12_vs_24"}


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
