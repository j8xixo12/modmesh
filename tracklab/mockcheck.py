"""Collect a closed-loop timing diagnostic with dummy force feedback."""

from dataclasses import replace
import gc
import math
import time

from . import circuit, live, ticks, validation, vehicle
from .clocks import _PERIOD_NS, _positive_int


_SETUP = replace(circuit._ROLLING, stations=9, scalar=True)
_BALANCE_ERRORS = ("work_error", "momentum_error", "angular_error")
_NS = 1_000_000_000


def _check_state(snapshot, frame, health, balance, setup):
    ticks._check_finite(snapshot, f"frame {frame}")
    validation.check_publication(snapshot, frame, setup)
    for key in health:
        source = snapshot if key in snapshot else snapshot["balance"]
        health[key] = max(health[key], abs(source[key]))
    for key in balance:
        value = abs(snapshot["balance"][key])
        validation.require(math.isfinite(value), f"nonfinite {key}")
        balance[key] = max(balance[key], value)


def collect(frames, *, paced=True, rows=None, normal_gc=False,
            substeps=_SETUP.substeps, observe=None):
    """Return int64 timing rows (start, finish, thread CPU in ns) and summary.

    Wall times are relative to launch. Service includes feedback command
    generation, one native step, and dummy torque submission. State checks
    and accounting run between services and may affect the next start.
    A paced miss is a service finish after its absolute 3 ms deadline;
    unpaced mode has no deadline metric.

    Laps use ordered circuit gates and simulated time. ``lap_complete``
    means at least one full lap; lap time extrema are None until then.
    Invalid publications or off-road states raise rather than return rows.
    An optional ``observe(frame, snapshot)`` runs with the state checks.
    """
    frames = _positive_int(frames, "frames")
    validation.require(type(paced) is bool, "paced must be boolean")
    validation.require(type(normal_gc) is bool, "normal_gc must be boolean")
    validation.require(type(substeps) is int and substeps in (2, 3),
                       "substeps must be 2 or 3")
    setup = replace(_SETUP, substeps=substeps)
    rows = ticks.buffer(frames, rows)
    runner = vehicle.build(setup)
    snapshot = runner.snapshot()
    timer = circuit._LapTimer()
    road = dict(max_road_offset_m=0.0, max_rod_error=0.0, max_driver_error=0.0,
                active_stations=[[setup.stations, 0] for _ in range(4)],
                kerb_samples=[0] * 4)
    health = dict.fromkeys(validation.HEALTH, 0.0)
    balance = dict.fromkeys(_BALANCE_ERRORS, 0.0)
    _check_state(snapshot, 0, health, balance, setup)
    circuit._observe(snapshot, road)

    summary = dict(frames=frames, paced=paced, normal_gc=normal_gc,
                   substeps=substeps, deadline_misses=0,
                   worst_deadline_overrun_ns=0, laps=0, min_lap_time_s=None,
                   max_lap_time_s=None, force_updates=0,
                   nonzero_force_updates=0, peak_force_nm=0.0,
                   peaks=health, balance_peaks=balance)
    output = live._MockForce()
    gc_enabled = gc.isenabled()
    try:
        output.enable()
        if normal_gc:
            gc.enable()
        else:
            gc.disable()
        gc_before = gc.get_stats()
        launch = time.monotonic_ns()
        for index in range(frames):
            release = launch + index * _PERIOD_NS
            start = time.monotonic_ns()
            if paced:
                while start < release:
                    time.sleep((release - start) / _NS)
                    start = time.monotonic_ns()

            cpu_start = time.thread_time_ns()
            before = snapshot
            command = circuit.command(before)
            snapshot = runner.step(**command)
            torque = snapshot["steering_torque"]
            validation.require(math.isfinite(torque),
                               "nonfinite steering torque")
            force_nm = output.update(torque, start / _NS,
                                     time.monotonic_ns() / _NS)
            cpu = time.thread_time_ns() - cpu_start
            finish = time.monotonic_ns()
            rows[index] = start - launch, finish - launch, cpu

            if output.error is not None:
                raise output.error
            validation.require(math.isfinite(force_nm),
                               "nonfinite dummy force feedback")
            if paced:
                overrun = finish - (release + _PERIOD_NS)
                if overrun > 0:
                    summary["deadline_misses"] += 1
                    summary["worst_deadline_overrun_ns"] = max(
                        summary["worst_deadline_overrun_ns"], overrun)
            summary["force_updates"] += 1
            summary["nonzero_force_updates"] += int(force_nm != 0.0)
            summary["peak_force_nm"] = max(summary["peak_force_nm"],
                                           abs(force_nm))

            _check_state(snapshot, index + 1, health, balance, setup)
            ticks.check_receipts(snapshot, command, f"frame {index + 1}")
            circuit._observe(snapshot, road)
            if observe is not None:
                observe(index + 1, snapshot)
            lap_finish = timer.observe(before, snapshot)
            if lap_finish is not None:
                lap_time = lap_finish - timer.start_time
                for key, bound in (("min_lap_time_s", min),
                                   ("max_lap_time_s", max)):
                    previous = summary[key]
                    summary[key] = (lap_time if previous is None
                                    else bound(previous, lap_time))
                summary["laps"] += 1
                # The same forward crossing starts the next lap.
                timer = circuit._LapTimer()
                timer.observe(before, snapshot)
        gc_after = gc.get_stats()
        summary["gc_collections"] = [
            after["collections"] - before["collections"]
            for before, after in zip(gc_before, gc_after)
        ]
    finally:
        if gc_enabled:
            gc.enable()
        else:
            gc.disable()
        output.disable()

    summary.update(
        lap_complete=summary["laps"] > 0,
        max_road_offset_m=road["max_road_offset_m"],
        max_lateral_error_m=max(map(abs, road["lateral_m"])),
    )
    if not paced:
        summary.update(deadline_misses=None, worst_deadline_overrun_ns=None)
    return rows, summary


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
