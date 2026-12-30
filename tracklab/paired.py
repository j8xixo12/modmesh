"""Open-loop suspension comparisons with one frozen driver and launch."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .fixed import FRAMES, Window, write_json
from .telemetry import Telemetry
from .validation import (THERMAL_LIMIT, Trace, check_launch_state, compare,
                         require, run)
from .vehicle import ALIGNMENT_LIMITS, PERIOD, Setup, Suspension


BASE = Suspension()
REAR_BAR = Suspension(rear_bar=1.25)
FRONT_SPRING = Suspension(front_spring=1.20)
SETTINGS = {"base": BASE, "rear_bar": REAR_BAR, "front_spring": FRONT_SPRING}
FORMAT = "tracklab/fixed-pair/v2"
SCORE = slice(math.ceil(0.5 / PERIOD), None)
_COMMANDS = ("steer_rad", "throttle", "brake", "gear", "clutch")


def rate_settings(suspension):
    """Return the original six-rate study schema."""
    return {k: v for k, v in asdict(suspension).items()
            if k not in ALIGNMENT_LIMITS}


@dataclass
class Capture:
    window: Window
    suspension: Suspension
    trace: Trace
    telemetry: Telemetry
    model: Setup = Setup()


def check_inputs(w, arrays):
    time = arrays["time_s"]
    clock = np.arange(FRAMES + 1, dtype="float64") * PERIOD
    require(time.shape == clock.shape
            and np.allclose(time, clock, rtol=0, atol=1e-10),
            "incomplete or misaligned publications")
    require(abs(arrays["speed_m_s"][0] - w.speed_m_s) < 1e-10
            and abs(arrays["engine_rpm"][0] - w.engine_rpm) < 1e-9,
            "launch changed")
    controls = np.asarray(w.controls, dtype="float64")
    targets = (*np.repeat(controls, 2, axis=0).T, w.gear, 1)
    for name, target in zip(_COMMANDS, targets, strict=True):
        values = arrays[name]
        require(values.shape == time.shape and values[0] == 0
                and np.all(values[1:] == target), f"{name} changed")


def replay(window, suspension=BASE, substeps=3, *, cancel=None, model=Setup()):
    """Check every publication against the prescribed command, including B."""
    capture = Telemetry(FRAMES + 1)

    def record(snapshot):
        if cancel is not None and cancel():
            raise InterruptedError("comparison cancelled")
        capture.append(snapshot)

    setup = window.setup(substeps, model=model)
    trace = run(setup, window.commands(), full=True,
                on_snapshot=record, suspension=suspension)
    require(not trace.summary["health_failures"], "unhealthy simulation")
    arrays = capture.arrays()
    require(all(np.isfinite(x).all() for x in arrays.values()),
            "nonfinite telemetry")
    check_inputs(window, arrays)
    return Capture(window, suspension, trace, capture, model)


def check_pair(a, b):
    require(a.window == b.window and a.model == b.model
            and a.trace.summary["substeps"] == b.trace.summary["substeps"],
            "different driver, model, launch or integration")
    heat = tuple(THERMAL_LIMIT) if a.model.thermal else ()
    aligned = any(getattr(a.suspension, key) != getattr(b.suspension, key)
                  for key in ALIGNMENT_LIMITS)
    check_launch_state(a.trace.series["state"][0], b.trace.series["state"][0],
                       aligned=aligned)
    same = () if aligned else ("fz", "omega")
    for key in (*same, "pressure", "abs_mode", "lifts",
                "landings", "travel", *heat):
        require(np.array_equal(a.trace.series[key][0], b.trace.series[key][0]),
                f"initial {key} changed")


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def rms_metrics(arrays, selection=SCORE):
    loads = arrays["fz_n"][selection]
    require(len(loads) > 0, "empty scoring interval")
    rpy = arrays["rpy_rad"]
    angles = np.degrees(rpy[selection] - rpy[0])
    return dict(
        rear_load_rms_n=_rms(loads[:, 3] - loads[:, 2]),
        front_load_rms_n=_rms(loads[:, 1] - loads[:, 0]),
        roll_rms_deg=_rms(angles[:, 0]), pitch_rms_deg=_rms(angles[:, 1]),
        yaw_rms_dps=_rms(np.degrees(arrays["yaw_rate_rad_s"][selection])),
    )


def measures(arrays):
    """Score comparable responses after 0.5 s, retaining the launch in data."""
    travel = arrays["travel_m"]
    stroke = abs(travel[SCORE] - travel[0]) * 1000
    return dict(
        **rms_metrics(arrays),
        front_peak_travel_mm=float(stroke[:, :2].max()),
        rear_peak_travel_mm=float(stroke[:, 2:].max()),
        minimum_load_n=float(arrays["fz_n"][SCORE].min()),
        steering_rms_nm=_rms(arrays["steering_torque_nm"][SCORE]),
        exit_speed_m_s=float(arrays["speed_m_s"][-1]),
    )


def separation(a, b):
    """Magnitudes of paired differences, distinct from changes in RMS."""
    yaw = b["yaw_rate_rad_s"][SCORE] - a["yaw_rate_rad_s"][SCORE]
    delta = b["position_m"][-1, :2] - a["position_m"][-1, :2]
    return dict(yaw_difference_rms_dps=_rms(np.degrees(yaw)),
                end_separation_m=float(np.linalg.norm(delta)))


def pair(window, suspension, substeps=3, *, baseline=None, cancel=None,
         model=Setup()):
    a = baseline or replay(window, BASE, substeps, cancel=cancel, model=model)
    require(a.suspension == BASE and a.window == window and a.model == model
            and a.trace.summary["substeps"] == substeps,
            "wrong baseline for this comparison")
    b = replay(window, suspension, substeps, cancel=cancel, model=model)
    check_pair(a, b)
    return a, b


def verified_pair(window, suspension, *, cancel=None, progress=None,
                  model=Setup()):
    """Test each car against both dense references. Return the finest pair."""
    runs = {}
    for n in (3, 12, 24):
        if progress:
            progress(n)
        runs[n] = pair(window, suspension, n, cancel=cancel, model=model)
    checks = {f"{lo}_vs_{hi}": {
        name: compare(runs[lo][i].trace, runs[hi][i].trace)
        for i, name in enumerate("AB")}
        for lo, hi in ((3, 12), (3, 24), (12, 24))}
    failures = [f"{method} {name}: {', '.join(row['failures'])}"
                for method, cars in checks.items()
                for name, row in cars.items() if not row["ok"]]
    result = dict(passed=not failures, failures=failures, checks=checks)
    return runs[24], result


def save_pair(directory, a, b, *, verification=None):
    """Create a private two-file playback, with the applied rates recorded."""
    check_pair(a, b)
    require(a.suspension == BASE, "expected baseline A")
    left, right = a.telemetry.arrays(), b.telemetry.arrays()
    for data in (left, right):
        check_inputs(a.window, data)
    x, y = measures(left), measures(right)
    setup = a.window.setup(a.trace.summary["substeps"], model=a.model)
    directory.mkdir(mode=0o700)
    a.telemetry.save(directory / "A.npz")
    b.telemetry.save(directory / "B.npz")
    write_json(directory / "pair.json", dict(
        format=FORMAT, source="private" if a.window.group else "synthetic",
        setup=asdict(setup),
        factors=dict(A=asdict(a.suspension), B=asdict(b.suspension)),
        score_start_s=SCORE.start * PERIOD,
        A=x, B=y, B_minus_A={k: y[k] - x[k] for k in x},
        verification=verification, **separation(left, right)))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
