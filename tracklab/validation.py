"""Compare all publications, including the initial and final snapshots.

The tolerances come from the earlier flat-road numerical screen. Applied to
a new case they are engineering checks, not measured vehicle tolerances.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from .vehicle import PERIOD, Setup, Suspension, build


LIMIT = dict(yaw_dps=0.05, speed_m_s=0.02, force_n=25.0, spin_rad_s=0.25,
             position_m=0.001)
SAME = dict(state=1e-7, force_n=1e-5)
# Numerical engineering screens only, not physical calibration.
THERMAL_LIMIT = dict(tread_c=0.05, carcass_c=0.05, gas_c=0.05,
                     tire_kpa=0.05, tire_wear=1e-5, grip_factor=1e-4)
THERMAL_SAME = dict(tread_c=1e-5, carcass_c=1e-5, gas_c=1e-5,
                    tire_kpa=1e-5, tire_wear=1e-9, grip_factor=1e-8)
_THERMAL = tuple(THERMAL_LIMIT)
DIAGNOSTICS = ("steering_nm", "engine_rpm", "travel_m", "brake_nm",
               "brake_work_j", "brake_step_work_j")
HEALTH = dict(rod_error=1e-4, driver_error=1e-4, joint_error=1e-4,
              quaternion_error=1e-10, power_error=1e-6,
              max_caliper_power=1e-7)
_DISCRETE = ("abs_mode", "lifts", "landings")
_PUBLISHED = ("position", "velocity", "yaw_rate", "speed", "omega", "fx",
              "fy", "fz", "rpm", "steering_torque", "brake_torque", "pressure",
              "travel", "kpc_torque", "drive_torque", *_DISCRETE)
KEYS = (*_PUBLISHED, "brake_work")


@dataclass
class Trace:
    series: dict
    summary: dict


def require(test, message):
    if not test:
        raise ValueError(message)


def check_launch_state(a, b, *, aligned):
    """Compare Runner coordinates including shaft twist at launch."""
    if not aligned:
        require(np.array_equal(a, b), "initial mechanical state changed")
        return

    # Alignment changes the rolling speed and axis of each wheel. Explicit
    # rotors store quaternion rates; scalar wheels store one axial speed.
    keep = np.ones(a.shape, dtype="bool")
    bodies = keep[:-20].reshape(-1, 14)
    if len(bodies) == 16:
        bodies[-4:, 10:] = False
    else:
        require(len(bodies) == 12, "unknown launch state layout")
        keep[-20:-4:4] = False
    require(np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a[keep], b[keep], atol=1e-10, rtol=0),
            "initial mechanical state changed")


def check_clock(s, frames, setup):
    """Reject missing evaluations, skipped commands and wrong clocks."""
    ticks = frames * setup.substeps
    brake, surface = s["brake_splits"], s["surface_splits"]
    relaxation = s["relaxation_splits"]
    edge = setup.resolve_edges and (setup.road == "split_step"
                                    or setup.effective_radius or setup.rim)
    finest = 1e-7 if edge or relaxation else 1e-6
    depth = math.ceil(math.log2(PERIOD / (setup.substeps * finest)))
    splits = (brake, surface, relaxation)
    require(all(type(x) is int and x >= 0 for x in splits)
            and (edge or surface == 0)
            and sum(splits) <= ticks * (2**depth - 1),
            "invalid refinement counter")
    require(0 <= s["max_relaxation_factor"] <= 0.75,
            "unresolved tire relaxation")
    require(all(type(s[k]) is int for k in (
        "ticks", "controls", "evaluations", "systems", "solves")),
        "non-integer count on publication clock")
    # A split rejects four RK stages and adds one accepted five-call step.
    expected = 1 + 5 * ticks + 9 * sum(splits)
    require(s["ticks"] == ticks and s["controls"] == (frames + 1) // 2
            and s["evaluations"] == expected
            and abs(s["time"] - frames * PERIOD) < 1e-10,
            "unexpected stage, controller or publication clock")
    systems = expected if setup.schur else s["solves"]
    require(s["systems"] == systems
            and expected <= s["solves"] <= 5 * expected,
            "unexpected number of systems or right-hand sides")


def check_contact(s, setup):
    """Check the four corner loads, stored deflections and brake limits."""
    _check_thermal(s, setup.thermal, (4,))
    require(len(s["tires"]) == 4, "expected four tires")
    for k, c in enumerate(s["tires"]):
        require(type(c["active"]) is int
                and 0 <= c["active"] <= setup.stations and c["fz"] >= 0
                and math.hypot(c["fx"], c["fy"]) <= c["capacity"] + 1e-7,
                "contact outside unilateral or friction bound")
        if not c["active"]:
            require(c["fz"] == s["slip_x"][k] == s["slip_y"][k] == 0.0,
                    "airborne tire retained load or shear memory")
        require(abs(s["slip_x"][k]) <= 2.01 and abs(s["slip_y"][k]) <= 2.01,
                "unstable normalized tire deflection")
        require(abs(s["brake_torque"][k]) <= s["brake_capacity"][k]
                + 1e-7 and s["pressure"][k] >= 0.0,
                "caliper torque or hydraulic pressure out of range")


def _check_thermal(data, enabled, shape):
    present = tuple(key in data for key in _THERMAL)
    require(all(present) if enabled else not any(present),
            "invalid or mismatched thermal fields")
    if not enabled:
        return
    for key in _THERMAL:
        try:
            values = np.asarray(data[key], dtype="float64")
        except (TypeError, ValueError):
            raise ValueError(f"invalid {key}") from None
        require(values.shape == shape and np.isfinite(values).all(),
                f"invalid {key}")
        if key in ("tire_kpa", "grip_factor"):
            require((values >= 0).all(), f"invalid {key}")
        if key == "tire_wear":
            require(((values >= 0) & (values <= 1)).all(), f"invalid {key}")


def check_publication(s, frame, setup):
    """Check one publication, including wheel contact and constraint drift."""
    check_clock(s, frame, setup)
    check_contact(s, setup)
    for key, limit in HEALTH.items():
        source = s if key in s else s["balance"]
        require(abs(source[key]) < limit,
                f"frame {frame}: {key} exceeds health limit")


def run(setup, commands, *, full=False, on_snapshot=None,
        suspension=Suspension()):
    """Drive one fresh car with held commands and collect aligned samples."""
    runner = build(setup, suspension=suspension)
    series = {k: [] for k in (*KEYS, "slip_velocity")}
    if setup.thermal:
        series.update({k: [] for k in _THERMAL})
    if full:
        series["state"] = []
    health = dict.fromkeys(HEALTH, 0.0)
    errors = dict.fromkeys(("work_error", "momentum_error", "angular_error"),
                           0.0)
    worst_power = 0.0
    s = runner.snapshot()
    for frame in range(len(commands) + 1):
        if frame:
            s = runner.step(**commands[frame - 1])
        check_clock(s, frame, setup)
        for k in _PUBLISHED:
            series[k].append(s[k])
        check_contact(s, setup)
        if setup.thermal:
            for k in _THERMAL:
                series[k].append(s[k])
        series["brake_work"].append(s["balance"]["work"]["brake"])
        series["slip_velocity"].append([(p["sx"], p["sy"])
                                        for p in s["tires"]])
        if full:
            series["state"].append(np.asarray(
                runner.coordinates(include_twist=True)))
        for k in health:
            value = s[k] if k in s else s["balance"][k]
            require(math.isfinite(value), f"nonfinite {k}")
            health[k] = max(health[k], abs(value))
        for k in errors:
            value = s["balance"][k]
            require(math.isfinite(value), f"nonfinite {k}")
            errors[k] = max(errors[k], abs(value))
        require(math.isfinite(s["brake_power"]), "nonfinite brake power")
        worst_power = max(worst_power, s["brake_power"])
        if on_snapshot is not None:
            on_snapshot(s)
    series = {k: np.asarray(v, dtype="int64" if k in _DISCRETE else "float64")
              for k, v in series.items()}
    require(all(np.isfinite(a).all() for a in series.values()),
            "nonfinite trajectory")
    summary = dict(
        frames=len(commands), substeps=setup.substeps, scalar=setup.scalar,
        schur=setup.schur, stations=setup.stations, road=setup.road,
        peaks=health, balance_peaks=errors, max_brake_injection_w=worst_power,
        max_stage_caliper_power_w=s["max_caliper_power"],
        max_brake_step_gain_j=float(np.diff(series["brake_work"]).max(
            initial=0.0)),
        health_failures=[k for k, v in health.items() if v >= HEALTH[k]],
        end={k: s[k] for k in (
            "time", "mass", "speed", "rpm", "position", "omega", "lifts",
            "landings", "systems", "solves", "evaluations", "ticks",
            "controls", "brake_splits", "surface_splits", "relaxation_splits",
            "max_relaxation_factor",
            "max_lock_projection", "balance",
            "bodies", "dof", "order", "residual",
            "solver_difference")},
        speed_range=[float(op(series["speed"])) for op in (np.min, np.max)],
        min_fz=float(series["fz"].min()),
        peak_yaw_dps=float(np.rad2deg(abs(series["yaw_rate"])).max()),
        max_travel_m=float(abs(series["travel"]).max()),
        peak_rpm=float(series["rpm"].max()),
        peak_kpc_nm=float(series["kpc_torque"].max()),
        peak_drive_nm=float(abs(series["drive_torque"]).max()),
        abs_dumps=int(np.count_nonzero((series["abs_mode"][1::2] < 0)
                                       & (series["pressure"][1::2] > 0))),
    )
    return Trace(series, summary)


def compare(test, reference, *, same=False):
    """Compare two aligned runs. Same-step tests also check all coordinates."""
    a, b = test.series, reference.series
    n = test.summary["frames"] + 1
    require(n > 1 and reference.summary["frames"] + 1 == n,
            "incomplete or misaligned reference")
    thermal = any(k in a for k in _THERMAL)
    _check_thermal(a, thermal, (n, 4))
    _check_thermal(b, thermal, (n, 4))
    for key in (*KEYS, *(("state",) if same else ())):
        require(a[key].shape == b[key].shape and len(a[key]) == n
                and np.isfinite(a[key]).all() and np.isfinite(b[key]).all(),
                f"invalid or mismatched {key}")

    def peak(key):
        return float(np.max(np.abs(a[key] - b[key])))

    metrics = dict(
        force_n=max(peak(k) for k in ("fx", "fy", "fz")),
        spin_rad_s=peak("omega"), yaw_dps=math.degrees(peak("yaw_rate")),
        speed_m_s=float(np.max(abs(
            np.linalg.norm(a["velocity"][:, :2], axis=1)
            - np.linalg.norm(b["velocity"][:, :2], axis=1)))),
        position_m=float(np.linalg.norm(a["position"] - b["position"],
                                        axis=1).max()),
        steering_nm=peak("steering_torque"), engine_rpm=peak("rpm"),
        travel_m=peak("travel"), brake_nm=peak("brake_torque"),
        brake_work_j=peak("brake_work"),
        brake_step_work_j=float(np.max(abs(np.diff(a["brake_work"])
                                           - np.diff(b["brake_work"])))),
    )
    limits = LIMIT
    if same:
        require(test.summary["substeps"] == reference.summary["substeps"]
                and test.summary["scalar"] == reference.summary["scalar"],
                "same-step check requires equivalent state definitions")
        metrics["state"] = peak("state")
        limits = SAME
    if thermal:
        metrics.update({k: peak(k) for k in _THERMAL})
        limits = {**limits, **(THERMAL_SAME if same else THERMAL_LIMIT)}
    failures = [k for k, v in limits.items() if metrics[k] >= v]
    differences = {}
    for key in _DISCRETE:
        changed = np.argwhere(a[key] != b[key])
        if changed.size:
            failures.append(key)
            differences[key] = dict(samples=len(changed),
                                    first=changed[0].tolist())
            if key == "abs_mode":
                loaded = (a["pressure"] > 0) | (b["pressure"] > 0)
                differences[key]["with_pressure"] = int(np.count_nonzero(
                    loaded & (a[key] != b[key])))
    for label, trace in (("test", test), ("reference", reference)):
        failures += [f"{label}:{x}"
                     for x in trace.summary["health_failures"]]
    return dict(ok=not failures, failures=failures, errors=metrics,
                discrete_differences=differences,
                limits=limits, diagnostic_only=list(DIAGNOSTICS))


def resolution(setup, commands, *, dense_fine=True, keep=False):
    """Check 250 us against 125 us, then both 3 ms publication candidates."""
    def drive(n, scalar=False, schur=True, full=False):
        config = replace(setup, substeps=n, scalar=scalar, schur=schur)
        return run(config, commands, full=full)

    fine = drive(24, schur=not dense_fine)
    base = drive(12, schur=not dense_fine)
    refinement = compare(base, fine)
    out = dict(refinement=refinement, reference_valid=refinement["ok"],
               reference=base.summary,
               fine=fine.summary, candidates={})
    for n in (2, 3):
        explicit = drive(n, full=True)
        for scalar in (False, True):
            test = drive(n, scalar=True, full=True) if scalar else explicit
            dense = drive(n, scalar=scalar, schur=False, full=True)
            paired = compare(test, dense, same=True)
            err = compare(test, base)
            dense_err = compare(dense, base)
            relative = compare(test, explicit)
            fine_err = compare(test, fine)
            dense_fine_err = compare(dense, fine)
            checks = (refinement, paired, err, dense_err, relative,
                      fine_err, dense_fine_err)
            name = ("scalar" if scalar else "explicit") + str(n)
            out["candidates"][name] = dict(
                admitted=all(case["ok"] for case in checks),
                resolution=err, same_solver_input=paired,
                against_fine=fine_err, dense_against_fine=dense_fine_err,
                dense_resolution=dense_err,
                explicit_comparison=relative, summary=test.summary,
            )
    if keep:
        return out, base
    return out


def capacity(total, front=0.70):
    """Distribute total axle brake capacity [Nm] with a front share."""
    return [0.5 * total * f for f in (front, front, 1 - front, 1 - front)]


def sine(index):
    """6 ms sampled dry flat-road steering and symmetric brake command."""
    phase = 2 * math.pi * ((index // 2) * 0.006) / 1.5
    return dict(steer=0.0025 * math.sin(phase) / Setup.rack_gain,
                capacity=capacity(300.0 * (1 - math.cos(phase))))


def shift(index):
    """Launch in first, release clutch, engage second, then brake to rest."""
    if index < 160:
        return dict(gear=1, throttle=0.42, clutch=0.22 * index / 160)
    if index < 850:
        return dict(gear=1, throttle=0.74,
                    clutch=min(1.0, 0.22 + (index - 160) / 360))
    if index < 900:
        return dict(gear=0)
    if index < 1520:
        angle = 0.36 * math.sin((index - 900) * 2 * math.pi / 620)
        return dict(gear=2, throttle=0.58, steer=angle,
                    clutch=min(1.0, (index - 900) / 80))
    return dict(brake=0.52)


def scenario(name):
    """Synthetic cases with exact integer publication counts."""
    if name == "sine":
        return Setup(speed=25.0), [sine(i) for i in range(1000)]
    if name == "shift":
        return Setup(stations=9), [shift(i) for i in range(3100)]
    if name == "parking":
        return Setup(slope=0.06), [dict(brake=0.70)] * 1200 + [{}] * 400
    if name == "reverse":
        return (Setup(stations=3),
                [dict(gear=-1, throttle=0.4, clutch=0.2)] * 160
                + [dict(gear=-1, throttle=0.55, clutch=0.85)] * 440
                + [dict(brake=0.6)] * 1000)
    if name in ("spin_forward", "spin_reverse"):
        gear = 1 if name == "spin_forward" else -1
        return (Setup(rpm=7000),
                [dict(gear=gear, throttle=1.0, clutch=1.0)] * 120)
    if name in ("lock", "abs", "split", "split_step"):
        return (Setup(speed=15.0, abs_enabled=name != "lock",
                      road=name if name.startswith("split") else "flat"),
                [dict(brake=1.0)] * 1600)
    if name in ("kpc", "turn"):
        return (Setup(speed=15, rpm=4000, kpc=name == "kpc", stations=9),
                [dict(steer=0.6, throttle=0.20, gear=2, clutch=1.0)] * 450)
    if name in ("bump", "kerb", "rumble", "bank", "hill", "crest", "lift"):
        speed = 30.0 if name == "crest" else 18.0
        count = {"crest": 650, "hill": 1000, "rumble": 660,
                 "lift": 700}.get(name, 420)
        return Setup(speed=speed, road=name, stations=9), [{}] * count
    raise ValueError(f"unknown scenario: {name}")


CASES = ("sine", "shift", "parking", "reverse", "lock", "abs", "split",
         "bump", "kerb", "rumble", "bank", "hill", "crest", "lift", "turn",
         "kpc")
STRESS = ("split_step", "spin_forward", "spin_reverse")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
