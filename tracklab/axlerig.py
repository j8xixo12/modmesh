"""Quasi-static axle rig and local ride estimates for synthetic profiles."""

import json
import math

from solvcon import multibody as mb
from solvcon.multibody.suspension import axle, corner, kc, model
from solvcon.multibody.suspension.vehicle import travel_stop_lengths
from solvcon.multibody.tools.arrays import result_arrays

from .geometry import vehicle_model
from .vehicle import Setup, design

_STEP_M = 0.001


def _check_sweep(result, channel, count, label):
    if not result["completed"] or len(result[channel]) != count:
        raise RuntimeError(f"{label}: incomplete sweep: {result['message']}")


def _heave(corner_model, travels, with_arb):
    system, rig = axle.kc_axle(mb, corner_model, with_arb=with_arb)
    drivers = [rig[side].travel for side in ("left", "right")]
    heights = [[rig["z0"] + travel] * 2 for travel in travels]
    result = result_arrays(system.sweep(drivers, heights, [1.0, 1.0]))
    _check_sweep(result, "values", len(travels), corner_model.name)
    joints = system.get_joints()
    columns = [joints[i] for i in result["driver_joints"]]
    left, right = (result["efforts"][:, columns.index(driver)]
                   for driver in drivers)
    force = left + right
    return {
        "wheel_travel_m": travels,
        "left_effort_n": left.tolist(),
        "right_effort_n": right.tolist(),
        "total_effort_n": force.tolist(),
        "stiffness_n_per_m": float(
            (force[-1] - force[0]) / (travels[-1] - travels[0])),
    }


def _roll(corner_model, offsets, with_arb):
    result = axle.roll_sweep(mb, corner_model, offsets, with_arb=with_arb,
                             offset=corner_model.static_travel)
    _check_sweep(result, "s", len(offsets), corner_model.name)
    return {
        "left_offset_m": result["s"].tolist(),
        "right_offset_m": (-result["s"]).tolist(),
        "angle_rad": result["roll"].tolist(),
        "effort_difference_n": result["q_s"].tolist(),
        "moment_nm": result["moment"].tolist(),
        "travel_stiffness_n_per_m": float(result["dq_ds"][1]),
        "stiffness_nm_per_rad": float(result["roll_stiffness"][1]),
    }


def _series(suspension, tire):
    return 1.0 / (1.0 / suspension + 1.0 / tire)


def _damper(corner_model):
    speeds = [0.0, 0.05, 0.10, 0.25, 0.50]
    curve = corner_model.damper_curve
    result = {"law": "linear" if curve is None else "piecewise linear"}
    for name, sign in (("compression", -1), ("rebound", 1)):
        velocity = [sign * speed for speed in speeds]
        force = ([corner_model.spring_c * value for value in velocity]
                 if curve is None
                 else model.damper_force(curve, velocity))
        result[name] = {
            "shaft_velocity_m_per_s": velocity,
            "shaft_force_n": [float(value) for value in force],
        }
    return result


def _stops(corner_model):
    bump_length, droop_length = travel_stop_lengths(mb, corner_model)
    spec = corner_model.stops
    system = mb.DynamicsSystem(1e-3)
    ground = mb.create_ground(0)
    system.Add(ground)
    z0 = float(corner_model.hp["wheel_center"][2])
    rig = corner.add_corner(
        mb, system, corner_model, ground, ground, [0.0, 0.0, 0.0], 1,
        travel_func=mb.DriveFunction.parameter(z0))
    stop = mb.create_length_stop(
        rig.body(rig.spring_body), ground, *map(list, rig.spring_points),
        min_length=bump_length, max_length=droop_length, k=spec["k"],
        k2=spec["k2"], c=spec["c"])
    system.Add(stop)
    system.init()

    def sample(travel, engaged):
        sweep = system.sweep(rig.travel, [z0 + travel])
        _check_sweep(sweep, "values", 1, corner_model.name)
        state = mb.get_length_stop_state(stop)
        expected = spec["k"] * state["penetration"]
        expected += spec["k2"] * state["penetration"]**2
        if (state["engaged"] != engaged
                or (state["penetration"] > 0) != bool(engaged)
                or not math.isclose(state["force"], expected, abs_tol=1e-9)):
            raise RuntimeError(f"{corner_model.name}: stop mismatch at "
                               f"{travel:g} m")
        return {"wheel_travel_m": travel, "length_m": state["length"],
                "engaged": state["engaged"],
                "penetration_m": state["penetration"],
                "force_n": state["force"]}

    result = {"static": sample(corner_model.static_travel, 0)}
    for name, length, direction in (("bump", bump_length, 1),
                                    ("droop", droop_length, -1)):
        onset = spec[f"{name}_travel"]
        result[name] = {
            "onset_wheel_travel_m": onset,
            "onset_length_m": length,
            "inside": sample(onset - direction * _STEP_M, 0),
            "outside": sample(onset + direction * _STEP_M, -direction),
        }
    return result


def _axle(corner_model, track, sprung_mass, load):
    offsets = [-_STEP_M, 0.0, _STEP_M]
    travels = [corner_model.static_travel + t for t in offsets]
    bump = kc.bump_sweep(mb, corner_model, travels)
    _check_sweep(bump, "travel", len(travels), corner_model.name)
    wheel_rate = float(bump["wheel_rate"][1])
    motion_ratio = float(bump["motion_ratio"][1])
    tire = corner_model.tire_k
    result = {
        "track_m": track,
        "design_wheel_load_n": float(load),
        "sprung_mass_per_corner_kg": sprung_mass,
        "motion_ratio": motion_ratio,
        "spring_only_wheel_rate_n_per_m": (
            corner_model.spring_k * motion_ratio**2),
        "kc_wheel_rate_n_per_m": wheel_rate,
        "tire_vertical_rate_n_per_m": tire,
        "damper": _damper(corner_model),
        "stops": _stops(corner_model),
    }
    for name, with_arb in (("without_arb", False), ("with_arb", True)):
        heave = _heave(corner_model, travels, with_arb)
        roll = _roll(corner_model, offsets, with_arb)
        kh, kr = heave["stiffness_n_per_m"], roll["stiffness_nm_per_rad"]
        if min(kh, kr, wheel_rate, tire, sprung_mass) <= 0:
            raise RuntimeError(f"{corner_model.name}: nonpositive rig rate "
                               "or sprung mass")
        kh_series = _series(kh, 2 * tire)
        kr_series = _series(kr, tire * track**2 / 2)
        result[name] = {
            "equal_travel": heave,
            "opposite_travel": roll,
            "series_heave_stiffness_n_per_m": kh_series,
            "series_roll_stiffness_nm_per_rad": kr_series,
            "suspension_ride_frequency_hz": (
                math.sqrt(kh / (2 * sprung_mass)) / (2 * math.pi)),
            "series_ride_frequency_hz": (
                math.sqrt(kh_series / (2 * sprung_mass)) / (2 * math.pi)),
        }
    bare, bar = result["without_arb"], result["with_arb"]
    bare_heave = bare["equal_travel"]["stiffness_n_per_m"]
    bare_roll = bare["opposite_travel"]
    result["checks"] = {
        "bare_heave_minus_twice_kc_n_per_m": bare_heave - 2 * wheel_rate,
        "bare_roll_travel_minus_heave_n_per_m": (
            bare_roll["travel_stiffness_n_per_m"] - bare_heave),
        "arb_heave_increment_n_per_m": (
            bar["equal_travel"]["stiffness_n_per_m"] - bare_heave),
        "arb_roll_increment_nm_per_rad": (
            bar["opposite_travel"]["stiffness_nm_per_rad"]
            - bare_roll["stiffness_nm_per_rad"]),
    }
    return result


def audit(profile="hybrid") -> dict:
    """Return finite, JSON-safe SI results near the preloaded design pose.

    A positive travel is bump. Equal wheel travel gives axle heave effort
    F_L + F_R; opposite travel gives moment (F_L - F_R) times half-track.
    A positive damper shaft speed means rebound and positive force is
    tension. Damper force is the velocity-dependent term alone.
    """
    vm = vehicle_model(profile)
    models, loads = design(vm, Setup(profile=profile))
    result = {
        "profile": profile,
        "basis": "Synthetic model results and estimates; no measurements.",
        "limitations": [
            "Rates are centered K&C gradients at fixed chassis and zero "
            "rack. Roll angle uses design wheel-center track.",
            "Series estimates add linear vertical tire compliance only. "
            "They omit tire geometry, load transfer and contact dynamics.",
            "Ride frequency is an undamped 1-DOF sprung-mass estimate per "
            "corner, without wheel hop or whole-vehicle modes.",
            "Profile dampers are linear and symmetric; independent "
            "compression and rebound calibration is unavailable.",
            "Stop onset is bracketed quasi-statically; engaged codes are "
            "-1 bump, 0 clear and +1 droop.",
        ],
    }
    for name, front, load in zip(("front", "rear"), (True, False), loads,
                                 strict=True):
        result[name] = _axle(models[f"{name}_left"], vm.track(front),
                             vm.corner_sprung_mass(front), load)

    distribution = {}
    for variant in ("without_arb", "with_arb"):
        shares = {}
        front, rear = (result[name][variant] for name in ("front", "rear"))
        for basis, (kf, kr) in (
            ("suspension_only",
             (end["opposite_travel"]["stiffness_nm_per_rad"]
              for end in (front, rear))),
            ("series_tire",
             (end["series_roll_stiffness_nm_per_rad"]
              for end in (front, rear))),
        ):
            total = kf + kr
            shares[basis] = {"total_nm_per_rad": total,
                             "front_fraction": kf / total,
                             "rear_fraction": kr / total}
        distribution[variant] = shares
    result["roll_distribution"] = distribution
    json.dumps(result, allow_nan=False)
    return result


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
