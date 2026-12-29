"""Short synthetic reference runs with the nonspinning demand tire.

This is not a vehicle validation or a timing benchmark.
"""

import math

import numpy as np

from solvcon import multibody as mb
from solvcon.multibody.suspension import car
from solvcon.multibody.suspension.metrics import rot

from .geometry import vehicle_model


_SPEED = 12.0
_DT = 0.003
_STEPS = 40
_DEMAND = {"coast": (0.0, 0.0), "brake": (-0.25, -0.15)}


def _run(profile, fractions):
    vm = vehicle_model(profile)
    times = [0.0, 0.03, 0.09, 1.0]
    values = [0.0, 0.0, -0.001, -0.001]
    steer = (mb.DriveFunction.table(times, values),
             mb.DriveFunction.table(times, [-v for v in values]))
    system, handles = car.build(mb, vm, speed=_SPEED, with_slip=True,
                                steer_func=steer, dt=_DT)
    system.set_integrator("rk45")
    system.set_tolerances(1e-7, 1e-10)
    tires = handles["tires"]
    for name in car.CORNERS:
        mb.set_tire_longitudinal(
            tires[name], fractions[0 if name.startswith("front") else 1])
    for _ in range(_STEPS):
        system.solve()
    velocity = np.asarray(system.get_body_velocities())[1]
    omega = np.asarray(system.get_body_angular_velocities())[1]
    quat = np.asarray(system.get_body_quaternions())[1]
    heading = rot(quat)[:, 0]
    wheels = {}
    for name in car.CORNERS:
        front = name.startswith("front")
        fraction = fractions[0 if front else 1]
        state = mb.get_tire_state(tires[name])
        load = float(state["normal_force"])
        alpha = float(state["force_slip_angle"])
        inverse = vm.tire(front).force_for_demand(load, fraction * load, alpha)
        wheels[name] = {
            "normal_force_n": load,
            "longitudinal_force_n": float(state["longitudinal_force"]),
            "force_slip_angle_rad": alpha,
            "inverse_slip_ratio": float(inverse[2]),
        }
    return {
        "time_s": float(system.get_sim_time()),
        "speed_m_s": math.hypot(velocity[0], velocity[1]),
        "forward_speed_m_s": float(velocity[0] * heading[0]
                                   + velocity[1] * heading[1]),
        "yaw_rad": math.atan2(heading[1], heading[0]),
        "yaw_rate_rad_s": float(omega[2]),
        "wheels": wheels,
    }


def compare(profile="hybrid"):
    """Return two JSON-safe, fresh MBS runs from the same initial speed."""
    return {
        "profile": profile,
        "initial_speed_m_s": _SPEED,
        "control": {
            "brake_demand_fx_over_fz": {
                "coast": list(_DEMAND["coast"]),
                "brake": list(_DEMAND["brake"]),
            },
            "axle_order": ["front", "rear"],
            "rack_time_s": [0.0, 0.03, 0.09, 1.0],
            "left_rack_m": [0.0, 0.0, -0.001, -0.001],
            "duration_s": _DT * _STEPS,
        },
        "limitations": [
            "Synthetic assumptions only; this is not measured vehicle data.",
            "Demand is tire force divided by normal load, not brake torque.",
            "The nonspinning upright includes wheel mass; no wheel spin "
            "dynamics or rotational inertia split is modeled.",
            "ARB halves have mass but car.build does not apply gravity to "
            "them or include their weight in tire preload.",
            "The inverse slip is reconstructed from the native force-demand "
            "API at the last tire evaluation, not measured wheel slip.",
            "A tracklab.vehicle pedal command specifies brake torque, not "
            "these load-scaled force fractions; controls do not match.",
            "No real vehicle accuracy, steady-state handling, stopping "
            "distance, or runtime performance can be inferred.",
        ],
        "legacy": {name: _run(profile, fractions)
                   for name, fractions in _DEMAND.items()},
    }


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
