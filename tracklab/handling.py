"""Deterministic handling maneuvers on the synthetic flat road."""

import math

import numpy as np

from . import study, validation
from .vehicle import PERIOD, Setup


CASES = ("abs_stop", "locked_stop", "coast", "step_steer", "slalom",
         "lift_off", "trail_braking", "power_out")


def _hold(frames, **command):
    return [command.copy() for _ in range(frames)]


def _ramp(frames, *, start, end, **held):
    # Each interpolated command is held for one 6 ms control period.
    return [
        dict(held, **{key: value + (end[key] - value) * (i // 2 + 1)
                      / (frames // 2) for key, value in start.items()})
        for i in range(frames)
    ]


def _script(name):
    if name in CASES[:2]:
        setup = Setup(speed=100 / 3.6, abs_enabled=name == "abs_stop")
        return setup, {"brake": _hold(2000, brake=1.0)}
    if name == "coast":
        return Setup(speed=100 / 3.6), {"coast": _hold(1000)}
    if name == "step_steer":
        return Setup(speed=20), {
            "approach": _hold(100), "step": _hold(600, steer=0.65),
        }
    if name == "slalom":
        return Setup(speed=20), {
            f"cycle_{cycle}": [
                dict(steer=0.85 * math.sin(math.tau * (i // 2) / 250))
                for i in range(500)
            ]
            for cycle in (1, 2)
        }
    drive = dict(gear=2, clutch=1.0)
    if name == "lift_off":
        return Setup(speed=15, rpm=4050), {
            "turn_in": _ramp(120, start=dict(steer=0), end=dict(steer=0.95),
                             throttle=0.42, **drive),
            "loaded_turn": _hold(280, steer=0.95, throttle=0.42, **drive),
            "lift": _hold(400, steer=0.95, **drive),
        }
    if name == "trail_braking":
        return Setup(speed=19), {
            "brake": _hold(160, brake=0.36),
            "trail": _ramp(300, start=dict(brake=0.36, steer=0.0),
                           end=dict(brake=0.0, steer=1.10)),
            "turn": _hold(320, steer=1.10),
        }
    if name == "power_out":
        return Setup(speed=14, rpm=3750), {
            "braked_entry": _hold(160, brake=0.20, steer=0.85, **drive),
            "loaded_turn": _hold(220, throttle=0.24, steer=0.85, **drive),
            "exit": _ramp(300, start=dict(throttle=0.24, steer=0.85),
                          end=dict(throttle=0.92, steer=0.35), **drive),
            "powered_steer": _hold(220, throttle=0.92, steer=0.35, **drive),
        }
    raise ValueError(f"unknown handling scenario: {name}")


def scenario(name):
    """Return a fresh setup and one step keyword dictionary per 3 ms frame."""
    setup, phases = _script(name)
    return setup, _commands(phases)


def _commands(phases):
    return [command for phase in phases.values() for command in phase]


def _range(values, axis=None):
    return [op(values, axis=axis).tolist() for op in (np.min, np.max)]


def _phase(series, slip, start, commands):
    end = start + len(commands)
    window = slice(start, end + 1)
    s = {key: series[key][window] for key in (
        "speed", "velocity", "yaw_rate", "rpm", "drive_torque", "brake_work",
        "fz")}
    fz = s["fz"]
    axle = fz.reshape(-1, 2, 2).sum(axis=2)
    static = series["fz"][0].reshape(2, 2)
    return dict(
        start_s=start * PERIOD, end_s=end * PERIOD,
        command_range={
            key: _range([command.get(key, 0.0) for command in commands])
            for key in ("steer", "throttle", "brake")
        },
        body_forward_speed_m_s=_range(s["speed"]),
        planar_speed_m_s=_range(np.linalg.norm(s["velocity"][:, :2], axis=1)),
        yaw_rate_rad_s=_range(s["yaw_rate"]),
        engine_rad_s=_range(s["rpm"] * (math.tau / 60)),
        rear_drive_torque_nm=_range(s["drive_torque"][:, 2:].sum(axis=1)),
        axle_load_n=_range(axle, axis=0),
        axle_load_change_n=_range(axle - static.sum(axis=1), axis=0),
        axle_right_minus_left_n=_range(fz[:, 1::2] - fz[:, ::2], axis=0),
        peak_abs_slip_speed_m_s=abs(slip[window]).max(axis=0).tolist(),
        brake_work_j=float(s["brake_work"][-1] - s["brake_work"][0]),
    )


def _case(name):
    setup, phases = _script(name)
    commands = _commands(phases)
    trace = validation.run(setup, commands)
    series, summary = trace.series, trace.summary
    slip = series["slip_velocity"]
    balance = summary["balance_peaks"]
    result = dict(
        frames=len(commands), duration_s=len(commands) * PERIOD,
        abs_enabled=setup.abs_enabled, abs_dumps=summary["abs_dumps"],
        peak_brake_pressure_pa=series["pressure"].max(axis=0).tolist(),
        min_corner_load_n=summary["min_fz"],
        end_forward_speed_m_s=float(series["speed"][-1]),
        end_position_m=series["position"][-1].tolist(),
        locked_above_2m_s=np.count_nonzero(
            (abs(series["omega"]) < 1e-4)
            & (abs(series["speed"][:, None]) > 2), axis=0).tolist(),
        max_stage_caliper_power_w=summary["max_stage_caliper_power_w"],
        max_brake_step_gain_j=summary["max_brake_step_gain_j"],
        health_failures=summary["health_failures"],
        balance=dict(
            peak_work_error_j=balance["work_error"],
            peak_momentum_error_kg_m_s=balance["momentum_error"],
            peak_angular_error_kg_m2_s=balance["angular_error"],
            end_work_j=summary["end"]["balance"]["work"],
        ),
        phases={},
    )
    start = 0
    for phase, steps in phases.items():
        result["phases"][phase] = _phase(series, slip, start, steps)
        start += len(steps)
    if name in CASES[:2]:
        result["stopping"] = study.stopping(series)
        return result, trace
    return result, None


def audit(jobs=1):
    """Summarize SI samples; axles are F/R and corners are FL/FR/RL/RR.

    Ranges are [min, max]. Slip pairs are longitudinal/lateral speeds.
    The matched stop comparison is descriptive, with no pass/fail limit.
    """
    results = study.parallel(_case, CASES, jobs)
    with_abs, without_abs = (trace for _, trace in results[:2])
    delta = validation.compare(with_abs, without_abs)["errors"].copy()
    delta["yaw_rate_rad_s"] = math.radians(delta.pop("yaw_dps"))
    delta["engine_rad_s"] = delta.pop("engine_rpm") * (math.tau / 60)
    return dict(period_s=PERIOD, abs_stop_difference=delta,
                cases={name: result for name, (result, _) in
                       zip(CASES, results, strict=True)})


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
