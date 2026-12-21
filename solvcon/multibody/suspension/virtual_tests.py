# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Controlled four-corner tests. All inputs are synthetic."""

import numpy as np

from . import car, tuning

__all__ = ['CASES', 'compare', 'run', 'steps']

CASES = {
    'Step steer': '3 mm rack, half-cosine rise over 0.1 s then hold',
    'Steady circle': '100 m left radius, prescribed 2.25 m/s^2 lateral',
    'Straight braking': 'all tires Fx/Fz = -0.3, linear rise over 0.1 s',
    'Slalom': '3 mm rack sine, 1 Hz for two cycles',
    'Road disturbance': 'both tracks, 10 mm raised cosine over 3 m, '
                        'rear delayed by wheelbase / initial speed',
}
_SPEED = 15.


def _plates(mbs, vehicle, time):
    heights = []
    for distance in (0., vehicle.wheelbase):
        x = np.clip((time - .5) * _SPEED - distance, 0, 3)
        z = .005 * (1 - np.cos(2 * np.pi * x / 3))
        heights.append(mbs.DriveFunction.spline(time.tolist(), z.tolist()))
    return heights


def _dynamic(mbs, vm, case, dt, direction, result):
    duration = 3 if case == 'Slalom' else 2
    # Leave one extra knot for the final RK stage's roundoff.
    time = np.arange(duration * 100 + 2, dtype='float64') * .01
    phase = np.maximum(time - .5, 0.)
    steer = None
    if case in ('Step steer', 'Slalom'):
        if not vm.front.has_rack:
            raise ValueError("Steering test requires a front rack")
        if case == 'Step steer':
            wave = .5 * (1 - np.cos(np.pi * np.minimum(phase * 10, 1)))
        else:
            wave = np.sin(2 * np.pi * np.minimum(phase, 2))
        rack = direction * .003 * wave
        steer = tuple(mbs.DriveFunction.spline(time.tolist(), a.tolist())
                      for a in (rack, -rack))
    road = (_plates(mbs, vm, time) if case == 'Road disturbance' else
            (None, None))
    demands = None
    if case == 'Straight braking':
        demand = mbs.DriveFunction.table([0., .5, .6, duration + 1.],
                                         [0., 0., -.3, -.3])
        demands = (demand, demand)
    system, handles = car.build(mbs, vm, steer_func=steer, dt=dt,
                                speed=_SPEED, with_slip=True,
                                road_height=road, longitudinal=demands)
    system.set_integrator('rk45')
    system.set_tolerances(1e-7, 1e-10)
    tires = [handles['tires'][k] for k in car.CORNERS]
    count = round(duration / dt)
    history = np.empty((count, 8), dtype='float64')
    for i in range(count):
        system.solve()
        if abs(system.get_sim_time() - (i + 1) * dt) > 1e-7:
            raise RuntimeError("Solver stopped early")
        if vm.relaxation_length > 0:
            for tire in tires:
                mbs.commit_tire(tire)
        vx, vy, vz = np.asarray(system.get_body_velocities(), 'float64')[1]
        rates = np.asarray(system.get_body_angular_velocities(), 'float64')
        quat = np.asarray(system.get_body_quaternions(), 'float64')
        roll = car._roll_angle(quat[1])
        row = history[i]
        row[:4] = np.hypot(vx, vy), vz, rates[1, 2], roll
        row[4:] = [mbs.get_tire_state(t)['normal_force'] for t in tires]
        if not np.isfinite(row).all() or row[0] < 2:
            raise RuntimeError(f"Invalid response at {(i + 1) * dt:g} s")
        if i % 10 == 0:
            yield i / count, None

    clock = dt * np.arange(1, count + 1, dtype='float64')
    result.update(time=clock, speed=history[:, 0],
                  vertical_speed=history[:, 1], yaw_rate=history[:, 2],
                  roll=history[:, 3], loads=history[:, 4:])
    result['definition'] += (
        f"; {duration} s from design pose, input starts at 0.5 s; "
        f"RK45 output step {dt * 1000:g} ms, tolerances 1e-7/1e-10. "
        "Rack/plate splines at 10 ms; brake demand piecewise linear.")
    result['limits'] = (
        "Open loop, initial speed only, uncalibrated slip tires. "
        "Vertical plates ignore road slope. No ABS or speed control.")


def steps(mbs, vehicle, case, *, dt=.002, direction=1):
    """Yield (progress, None), then (1, result). See :func:`run`."""
    if case not in CASES or dt not in (.002, .001, .0005):
        raise ValueError("Choose a listed test and 2, 1 or 0.5 ms step")
    if direction not in (-1, 1):
        raise ValueError("Direction must be +1 or -1")
    weight = sum(car.axle_loads(vehicle))
    definition = (f"{case}: {CASES[case]}; {_SPEED:g} m/s, {weight:.3f} N, "
                  f"sprung mass {vehicle.sprung_mass:g} kg "
                  f"({vehicle.front_fraction:.2%} front), g=9.81 m/s^2, "
                  f"wheelbase {vehicle.wheelbase:g} m. "
                  "Otherwise flat, zero rack and pedals.")
    result = {'definition': definition, 'vehicle': vehicle.name,
              'front': tuning.baseline(vehicle.front),
              'rear': tuning.baseline(vehicle.rear)}
    if case == 'Steady circle':
        if direction < 0:
            result['definition'] = definition.replace('left', 'right')
        ay = direction * _SPEED ** 2 / 100
        rig = car.steady_state(mbs, vehicle, (0., ay / 9.81))
        result.update(ay=rig['a_y'] * 9.81, roll=rig['roll'],
                      loads=rig['loads'], support=rig['support'])
        result['limits'] = (
            "Static and steady equilibria only, Fy = Fz ay/g. "
            "No time step, path tracking or transient slip.")
    else:
        if case in ('Step steer', 'Slalom'):
            result['definition'] += f" Left rack multiplier {direction:+g}."
        yield from _dynamic(mbs, vehicle, case, dt, direction, result)
    if not all(np.isfinite(v).all() for v in result.values()
               if isinstance(v, np.ndarray)):
        raise RuntimeError("Non-finite solver output")
    result['limits'] += (
        " Applies only to this input with all tires in contact. "
        "Model comparison only; no grip or lap prediction.")
    if result['loads'].min() <= 0:
        result['limits'] += " WARNING: contact lost; outside validity."
    yield 1., result


def run(mbs, vehicle, case, **options):
    """Return a full MBS response with definition, limits and setup.

    :param case: one of the keys of :data:`CASES`
    :param dt: dynamic output step in seconds (default 0.002)
    :param direction: +1 or -1 to mirror the rack or circle
    :return: roll (rad), loads (N in car.CORNERS order) versus time (s)
        or ay (m/s^2). Dynamics include CG speed and vertical speed (m/s)
        and yaw rate (rad/s); equilibria include support force (N).
    """
    for _, result in steps(mbs, vehicle, case, **options):
        if result is not None:
            return result
    raise RuntimeError("Virtual test ended without a response")


def compare(mbs, vehicle, case, *, front=None, rear=None, **options):
    """Run A and B with identical inputs, applying only setup edits to B."""
    other = vehicle.with_setup(front=front, rear=rear)
    return tuple(run(mbs, vm, case, **options) for vm in (vehicle, other))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
