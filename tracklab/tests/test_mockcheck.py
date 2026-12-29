"""Check the dummy closed-loop collector without a long run."""

import gc
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tracklab import circuit, clocks, live, mockcheck, validation, vehicle


class _Clock:
    def __init__(self):
        self.wall = 10_000_000_000
        self.cpu = 0
        self.waits = []

    def monotonic_ns(self):
        return self.wall

    def thread_time_ns(self):
        return self.cpu

    def sleep(self, seconds):
        wait = round(seconds * 1_000_000_000)
        self.waits.append(wait)
        self.wall += min(wait, 1_000_000)

    def work(self, duration):
        self.wall += duration
        self.cpu += duration // 2


def _snapshot(frame, point):
    ticks = 3 * frame
    evaluations = 1 + 5 * ticks
    health = dict.fromkeys(validation.HEALTH, 0.0)
    position = (*point, 0.5)
    balance = dict(quaternion_error=health.pop("quaternion_error"),
                   work_error=-0.2 * frame, momentum_error=0.01 * frame,
                   angular_error=-0.03 * frame)
    return dict(
        ticks=ticks, controls=(frame + 1) // 2,
        brake_splits=0, surface_splits=0,
        relaxation_splits=0, max_relaxation_factor=0.0,
        slip_x=[0.0] * 4, slip_y=[0.0] * 4,
        evaluations=evaluations, time=frame * vehicle.PERIOD,
        systems=evaluations, solves=2 * evaluations,
        position=position, centers=[position] * 4, rpy=(0.0, 0.0, 0.0),
        speed=9.0, gear=1, steering_torque=1.0 + frame,
        drive_torque=(0.0,) * 4, brake_torque=(0.0,) * 4,
        pressure=(0.0,) * 4, brake_capacity=(0.0,) * 4,
        tires=[dict(active=1, material=0, fx=0.0, fy=0.0, fz=2.0,
                    capacity=1.0)] * 4, balance=balance, **health,
    )


def _install_run(monkeypatch, states, normal_gc=False, collect_gc=False):
    clock = _Clock()
    output = live._MockForce()
    enable = output.enable
    update = output.update
    submitted = []
    sinks = []
    command = circuit.command
    publications = iter(states[1:])
    previous = states[0]

    def build(setup):
        assert setup.road == "circuit" and setup.speed == 9.0
        assert (setup.stations, setup.scalar, setup.substeps) == (9, True, 3)
        return SimpleNamespace(snapshot=lambda: previous, step=step)

    def controls(snapshot):
        assert snapshot is previous and gc.isenabled() == normal_gc
        clock.work(100_000)
        return command(snapshot)

    def step(**kwargs):
        nonlocal previous
        assert kwargs == command(previous)
        clock.work(3_800_000 if previous is states[0] else 300_000)
        if collect_gc:
            gc.collect(0)
        previous = next(publications)
        previous.update(kwargs)
        return previous

    def capture_sink():
        enable()
        sinks.append(output._device)

    def submit(torque, sampled, now):
        assert torque == previous["steering_torque"]
        assert now == clock.wall / 1_000_000_000
        submitted.append((sampled, now))
        value = update(torque, sampled, now)
        clock.work(100_000)
        return value

    monkeypatch.setattr(mockcheck, "time", clock)
    monkeypatch.setattr(vehicle, "build", build)
    monkeypatch.setattr(circuit, "command", controls)
    monkeypatch.setattr(live, "_MockForce", lambda: output)
    monkeypatch.setattr(output, "enable", capture_sink)
    monkeypatch.setattr(output, "update", submit)
    return clock, output, submitted, sinks


@pytest.mark.parametrize("paced", [True, False])
def test_mockcheck_collect(monkeypatch, paced):
    states = [_snapshot(i, (i - 1, 0.5)) for i in range(4)]
    clock, output, submitted, sinks = _install_run(monkeypatch, states)
    gc_enabled = gc.isenabled()
    rows, summary = mockcheck.collect(3, paced=paced)
    third = 6_000_000 if paced else 4_500_000
    np.testing.assert_array_equal(rows, [
        [0, 4_000_000, 2_000_000],
        [4_000_000, 4_500_000, 250_000],
        [third, third + 500_000, 250_000],
    ])
    clocks._runs([rows], 3)
    assert clock.waits == ([1_500_000, 500_000] if paced else [])
    assert submitted == pytest.approx([
        (10, 10.0039), (10.004, 10.0044),
        (10 + third / 1e9, 10 + (third + 400_000) / 1e9),
    ])
    assert summary["deadline_misses"] == (1 if paced else None)
    assert summary["normal_gc"] is False and summary["substeps"] == 3
    assert summary["gc_collections"] == [0, 0, 0]
    expected_overrun = 1_000_000 if paced else None
    assert summary["worst_deadline_overrun_ns"] == expected_overrun
    assert summary["force_updates"] == 3
    assert summary["nonzero_force_updates"] == 2
    assert 0 < summary["peak_force_nm"] <= 0.02
    assert summary["laps"] == 0 and not summary["lap_complete"]
    assert summary["min_lap_time_s"] is summary["max_lap_time_s"] is None
    assert summary["max_road_offset_m"] == pytest.approx(0.5)
    assert summary["balance_peaks"]["work_error"] == pytest.approx(0.6)
    assert gc.isenabled() == gc_enabled
    assert not output.enabled and sinks[0].level == 0
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


def test_mockcheck_counts_consecutive_ordered_laps(monkeypatch):
    gates = [(112, 31), (112, 33), (41, 64), (39, 64),
             (-32, 33), (-32, 31), (-1, 0), (1, 0)]
    points = [(-1, 0), (1, 0), (41, 64), (39, 64), *gates, *gates]
    states = [_snapshot(i, point) for i, point in enumerate(points)]
    _install_run(monkeypatch, states)
    _, summary = mockcheck.collect(len(states) - 1, paced=False)
    assert summary["lap_complete"] and summary["laps"] == 2
    assert summary["min_lap_time_s"] == pytest.approx(8 * vehicle.PERIOD)
    assert summary["max_lap_time_s"] == pytest.approx(10 * vehicle.PERIOD)


@pytest.mark.parametrize(("field", "value", "error", "message"), [
    ("position", (0, -5, 0.5), RuntimeError, "left road"),
    ("controls", 0, ValueError, "publication clock"),
    ("pressure", (0, 0, 0, -1), ValueError, "hydraulic pressure"),
    ("tires", [], ValueError, "expected four tires"),
    ("rpm", float("nan"), ValueError, "nonfinite frame 2.rpm"),
    ("rod_error", validation.HEALTH["rod_error"], ValueError, "health limit"),
    ("steering_torque", float("nan"), ValueError, "nonfinite steering torque"),
])
def test_mockcheck_rejects_invalid_state(monkeypatch, field, value, error,
                                         message):
    states = [_snapshot(frame, (frame, 0)) for frame in range(3)]
    states[-1][field] = value
    _, output, _, sinks = _install_run(monkeypatch, states)
    gc_enabled = gc.isenabled()
    try:
        gc.disable()
        with pytest.raises(error, match=message):
            mockcheck.collect(2, paced=False)
        assert not gc.isenabled()
        assert not output.enabled and sinks[0].level == 0
    finally:
        if gc_enabled:
            gc.enable()


def test_mockcheck_synthetic_smoke():
    rows, summary = mockcheck.collect(4, paced=False)
    clocks._runs([rows], 4)
    assert summary["frames"] == summary["force_updates"] == 4
    assert summary["laps"] == 0 and not summary["lap_complete"]
    assert summary["max_road_offset_m"] < circuit._HALF_WIDTH
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("normal_gc", [True, False])
def test_mockcheck_gc_policy(monkeypatch, initial, normal_gc):
    states = [_snapshot(i, (i, 0)) for i in range(3)]
    _install_run(monkeypatch, states, normal_gc, collect_gc=True)
    original = gc.isenabled()
    try:
        gc.enable() if initial else gc.disable()
        _, summary = mockcheck.collect(2, paced=False, normal_gc=normal_gc)
        assert gc.isenabled() == initial
        assert summary["normal_gc"] == normal_gc
        assert summary["gc_collections"] == [2, 0, 0]
    finally:
        gc.enable() if original else gc.disable()


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("normal_gc", [True, False])
def test_mockcheck_gc_restored_on_failure(monkeypatch, initial, normal_gc):
    states = [_snapshot(i, (i, 0)) for i in range(2)]
    states[1]["controls"] = 0
    _, output, _, sinks = _install_run(monkeypatch, states, normal_gc)
    original = gc.isenabled()
    try:
        gc.enable() if initial else gc.disable()
        with pytest.raises(ValueError, match="publication clock"):
            mockcheck.collect(1, paced=False, normal_gc=normal_gc)
        assert gc.isenabled() == initial
        assert not output.enabled and sinks[0].level == 0
    finally:
        gc.enable() if original else gc.disable()


@pytest.mark.parametrize("substeps", [True, 2.0, 1, 4])
def test_mockcheck_invalid_substeps(substeps):
    with pytest.raises(ValueError, match="substeps"):
        mockcheck.collect(1, substeps=substeps)


@pytest.mark.parametrize("substeps", [2, 3])
def test_mockcheck_native_substeps(substeps):
    rows, summary = mockcheck.collect(4, paced=False, substeps=substeps,
                                      normal_gc=True)
    clocks._runs([rows], 4)
    assert summary["substeps"] == substeps and summary["normal_gc"] is True
    assert len(summary["gc_collections"]) == 3


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
