"""Synthetic open/LSD and KPC ablations with matched driver inputs."""

from dataclasses import asdict, replace

import numpy as np

from solvcon.multibody.suspension.car import CORNERS

from .study import parallel
from .vehicle import PERIOD, Setup, build

_DRIVETRAIN = {
    "clutch": "clutch_loss",
    "shaft_damping": "shaft_damping_loss",
    "gearbox": "gearbox_loss",
    "differential": "lsd_loss",
}
_LOADED_NM = 1.0
_CAP_TOL_NM = 1e-7


def _stats(values):
    index = np.argmax(abs(values), axis=0, keepdims=True)
    peak = np.take_along_axis(values, index, axis=0)[0]
    return dict(start=values[0].tolist(), signed_peak=peak.tolist(),
                end=values[-1].tolist(),
                change=(values[-1] - values[0]).tolist())


def _column(samples, key):
    return np.array([s[key] for s in samples], dtype="float64")


def _dynamics(samples):
    out = {}
    for angle, values in zip(("roll", "pitch", "yaw"),
                             _column(samples, "rpy").T, strict=True):
        out[f"{angle}_rad"] = _stats(values)
    out["speed_m_s"] = _stats(_column(samples, "speed"))
    for name, key in (("wheel_speed_rad_s", "omega"), ("load_n", "fz"),
                      ("travel_m", "travel")):
        values = _column(samples, key)
        pairs = values.reshape(-1, 2, 2)
        axle = pairs.sum(axis=2) if key == "fz" else pairs.mean(axis=2)
        out[name] = dict(wheel=_stats(values), axle=_stats(axle),
                         left_minus_right=_stats(pairs[:, :, 0]
                                                 - pairs[:, :, 1]))
    return out


def _powertrain(samples):
    p = [s["powertrain"] for s in samples]
    shaft = _column(p, "shaft_speed")
    shaft_power = shaft * _column(p, "clutch_torque")
    drive = shaft_power >= 0
    left = _column(p, "left_torque")
    right = _column(p, "right_torque")
    axle = left + right
    transfer = _column(p, "lsd_torque")
    loss = _column(p, "lsd_loss")
    cap = np.where(drive, 0.2593, 0.3939) * abs(axle) / 2 + 9.6
    at_cap = abs(abs(transfer) - cap) <= _CAP_TOL_NM
    loaded_hit = (abs(axle) > _LOADED_NM) & at_cap
    return dict(
        gearbox_input_speed_rad_s=_stats(shaft),
        gearbox_input_power_w=_stats(shaft_power),
        rear_axle_torque_nm=_stats(axle),
        lsd_transfer_nm=_stats(transfer),
        lsd_split_error_nm=float(abs(right - left - 2 * transfer).max()),
        lsd_cap_excess_nm=float(np.maximum(abs(transfer) - cap, 0).max()),
        loaded_cap_hits=dict(drive=int((loaded_hit & drive).sum()),
                             coast=int((loaded_hit & ~drive).sum())),
        min_loss_at_loaded_hit_w=(float(loss[loaded_hit].min())
                                  if loaded_hit.any() else None),
        min_loss_w={name: min(d[key] for d in p)
                    for name, key in _DRIVETRAIN.items()},
    )


def _brakes(samples):
    pressure = _column(samples, "pressure")
    capacity = _column(samples, "brake_capacity")
    kpc = _column(samples, "kpc_torque")
    applied = _column(samples, "brake_torque")
    # Native pressure-to-capacity scale: piston area * friction * radius.
    added = capacity - pressure * (0.004 * 0.4 * 0.15)
    return dict(
        peak_pressure_pa=pressure.max(axis=0).tolist(),
        peak_kpc_nm=float(kpc.max()),
        kpc_cap_hits=int(np.count_nonzero(kpc == 30)),
        peak_added_capacity_nm=added.max(axis=0).tolist(),
        added_capacity_frames=(added > _CAP_TOL_NM).sum(axis=0).tolist(),
        added_capacity_error_nm=float(abs(added.sum(axis=1) - kpc).max()),
        peak_applied_torque_nm=abs(applied).max(axis=0).tolist(),
        min_brake_power_w=min(s["brake_power"] for s in samples),
        max_brake_power_w=max(s["brake_power"] for s in samples),
        run_max_caliper_power_w=samples[-1]["max_caliper_power"],
    )


def _phase(samples):
    start = samples[0]["balance"]["work"]
    end = samples[-1]["balance"]["work"]
    return dict(
        dynamics=_dynamics(samples),
        powertrain=_powertrain(samples[1:]),
        brakes=_brakes(samples[1:]),
        dissipated_work_j={key: start[key] - end[key]
                           for key in _DRIVETRAIN},
        signed_brake_work_j=end["brake"] - start["brake"],
    )


def _run(task):
    setup, schedule = task
    car = build(setup)
    sample = car.snapshot()
    phases = {}
    for name, frames, command in schedule:
        samples = [sample]
        samples.extend(car.step(**command) for _ in range(frames))
        phases[name] = _phase(samples)
        sample = samples[-1]
    return dict(setup=asdict(setup), phases=phases)


def audit(jobs=1):
    """Return a JSON-safe report for the unchanged test_lsd controls.

    Coast here means the throttle-off part of a continuous run; drivetrain
    drive/coast counts use signed gearbox input power, not pedal position.
    Published wheel spin is upright-relative; LSD uses chassis-relative
    rear shaft rates, while KPC uses the published rear wheel spin difference.
    No brake pedal or direct-capacity override is used. KPC adds torque
    capacity downstream of the bias-weighted hydraulic pressure targets.
    State peaks retain their signs and include the phase's starting state.
    Axle loads are sums; axle wheel speeds and travel are means. Work comes
    from the native integrals; torque-cap counts use publication samples.
    """
    base = Setup(speed=10, rpm=2750, scalar=True, stations=3)
    split = [("powered", 325, dict(gear=2, clutch=1, throttle=1))]
    schedules = {"straight_split": split}
    for name, steer in (("corner_positive", 1.8), ("corner_negative", -1.8)):
        turn = dict(gear=2, clutch=1, steer=steer)
        schedules[name] = [("powered", 325, dict(turn, throttle=1)),
                           ("lift_off", 305, dict(turn, throttle=0))]

    tasks = {}
    for case, schedule in schedules.items():
        straight = case == "straight_split"
        road = "split" if straight else "flat"
        for diff, lsd in (("open", False), ("lsd", True)):
            for kpc in (False,) if straight else (False, True):
                variant = diff + "_kpc" if kpc else diff
                tasks[case, variant] = (
                    replace(base, road=road, lsd=lsd, kpc=kpc), schedule)

    cases = {name: dict(schedule=schedule, variants={})
             for name, schedule in schedules.items()}
    for (case, variant), result in zip(tasks, parallel(
            _run, tasks.values(), jobs), strict=True):
        cases[case]["variants"][variant] = result

    return dict(
        period_s=PERIOD, wheel_order=list(CORNERS),
        axle_order=["front", "rear"], loaded_threshold_nm=_LOADED_NM,
        cases=cases,
    )


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
