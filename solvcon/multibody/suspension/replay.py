# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Replay a measured acceleration history on the full vehicle: the body
motion (roll, pitch, heave, wheel travel, tire loads) that the suspension
gives for the accelerations of a log (for example a RaceChrono export,
:mod:`.racechrono`).

The vehicle rides on the rig of :func:`suspension.car.steady_state`, now
in time: in the frame of the car every body carries the D'Alembert load
-m (a_x, a_y) and its weight, and the tires carry the reaction at their
contact patches:

* the side force of each tire is M a_y F_zi / sum F_z (each tire uses the
  same share of its load, as at the fixed point of the steady rig);
* the longitudinal force is M a_x, split between the axles by the brake
  bias (braking, at the contact patch: outboard brakes) or the drive split
  (traction, at the wheel center, the shaft moment on the body).

The applied loads balance in x and y (the tire forces are M a).  The
road holds each contact patch sideways by the slip damping c_y = C_alpha /
V of the tire: the single contact point tire with the relaxation length
sigma is a spring C_alpha / sigma in series with that damper (Pacejka
2012, Ch. 7), and below V / sigma (about 7 Hz at 20 m/s) the damper
governs.  A damper carries nothing in a steady state, so the replay keeps
the loads of the steady rig.  Without it the wheels slide sideways freely
and the body rolls about the mass center of the car instead of its roll
axis (a 30 percent higher roll frequency than the roll model of the
closed form).  Soft supports at :data:`SUPPORT_HZ` stop drift in x and y.
The steady rig's yaw support keeps the chassis aligned with the recorded
acceleration axes, including when the replay starts in a turn.  It can
carry a moment under combined braking or drive and cornering.  Roll, pitch,
and heave are free, so the suspension, the bars, the dampers, the stops,
and the tires set them.  No tire slip curve enters (only the slip damping
of the patches): the replay checks the suspension and body model against
the measured body rates, independent of the tire curve.

The accelerations are taken in the road plane.  An accelerometer tilts with
the body, so a raw reading holds g sin(roll), about 0.035 g per 2 deg of
roll; whether a logger removes it is the logger's (RaceChrono documents no
such step for its calculated channels).
"""

import copy
import math

import numpy as np

from . import car, dampers
from .metrics import rot

__all__ = [
    'RIGID_TIRE',
    'TOLERANCES',
    'acceleration_replay',
    'compare',
    'patch_support',
]

#: The frequency (Hz) of the chassis on its support in x and y.
SUPPORT_HZ = 0.2
#: The factor on the radial stiffness and damping of the tires of a replay
#: with rigid tires.  The wheel center then keeps its height over the road
#: (a tire of 200 N/mm gives way 1 mm instead of 20 mm at 4 kN), so the
#: body moves on the springs, the bars, and the linkage alone.  On a 967 kg
#: car the roll gradient is within 3 percent of the one at half the factor;
#: at 50 the start equilibrium does not converge.
RIGID_TIRE = 20.0
#: The relative and absolute error tolerances of the integrator of
#: :func:`acceleration_replay`.  Against (1e-7, 1e-10) on 10 s of a lap of
#: a 967 kg car the wheel travel differs by less than 0.001 mm and the
#: wheel loads by less than 0.1 N, at a quarter of the integrator steps.
TOLERANCES = (1e-4, 1e-7)


def _smooth(time, values, window):
    """Centered moving average over ``window`` seconds (0: none)."""
    if window <= 0.0 or len(time) < 3:
        return np.asarray(values, dtype='float64')
    step = float(np.median(np.diff(time)))
    n = max(1, round(window / step))
    if n < 2:
        return np.asarray(values, dtype='float64')
    pad = n // 2
    kernel = np.full(2 * pad + 1, 1.0 / n, dtype='float64')
    if n % 2 == 0:
        kernel[[0, -1]] *= 0.5
    padded = np.pad(values, pad, mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def patch_support(vm, speed):
    """The lateral stiffness (0) and damping c_y = C_alpha / V of the
    contact patches, front and rear (see the module docstring)."""
    speed = max(abs(float(speed)), 1.0)
    return tuple((0.0, c / speed) for c in vm.cornering_stiffness)


def _tire_demand(tires, loads, fx, fy, brake_bias, drive_split):
    """Compare imposed rig forces with tire axes aligned to the rig."""
    mx = np.full(loads.shape, np.nan, dtype='float64')
    my = np.full(loads.shape, np.nan, dtype='float64')
    for i, j in zip(*np.nonzero(loads > 0)):
        mx[i, j], my[i, j] = tires[j // 2].friction(loads[i, j])
    valid = (mx > 0) & (my > 0)
    ratio = np.full(loads.shape, np.nan, dtype='float64')
    ratio[valid] = np.hypot(fx[valid] / (mx[valid] * loads[valid]),
                            fy[valid] / (my[valid] * loads[valid]))
    return dict(fx=fx, fy=fy, ratio=ratio, mu_x=mx, mu_y=my,
                brake_bias=brake_bias, drive_split=drive_split)


def acceleration_replay(mbs, vm, time, ax, ay, gravity=9.81, dt=2e-3,
                        brake_bias=0.6, drive_split=0.0, pose_dt=0.02,
                        smooth=0.0, record_dt=None, speed=20.0, rack=None,
                        rigid_tire=False):
    """The body motion of the vehicle under a measured acceleration
    history.

    :param time: sample times (s, increasing)
    :param ax: longitudinal acceleration (m/s^2, + forward) at the times
    :param ay: lateral acceleration (m/s^2, + to the left: a left turn)
    :param brake_bias: front share of the braking force
    :param drive_split: front share of the drive force
    :param smooth: centered moving average of the inputs (s), 0 for none
    :param record_dt: the record interval (s), default ``dt``
    :param speed: the speed (m/s) of the slip damping C_alpha / V of the
        contact patches (the mean speed of the log)
    :param rack: None, or the rack travel (m) at the times, with the sign
        of the linkage (:func:`car.kinematic_steer` gives the wheel angle
        of a travel): the front wheels steer as measured, so the camber, the
        caster lift, and the scrub of the steered linkage enter the travel
        and the loads.  The applied forces stay in the road axes of the
        car: the steer angle does not turn them.
    :param rigid_tire: multiply tire stiffness and damping by
        :data:`RIGID_TIRE`. Deflection and wheel unloading remain possible.
    :return: dict with ``time``, ``ax``, ``ay`` (the inputs used), ``roll``
        (rad, + right side down: the outside of a left turn), ``pitch``
        (rad, + nose down), ``heave`` (m, the CG rise from the start),
        ``roll_rate`` and ``pitch_rate`` (rad/s about the chassis x and
        y), ``travel`` (m, (n, 4) wheel travel to the body from the start,
        + bump, :data:`car.CORNERS` order), ``loads`` (N, (n, 4)),
        ``tire_demand`` with imposed ``fx`` (+ forward), ``fy`` (+ left)
        in N, load-dependent ``mu_x``, ``mu_y`` and ``ratio`` (all shaped
        like ``loads``), plus ``brake_bias`` and ``drive_split``. Forces
        use the loads entering the step. The ratio uses the resulting Fz
        and is the ellipse norm with axes mu_x Fz and mu_y Fz aligned to
        the rig even under steer. It is NaN without load. Values above 1
        do not establish grip or slip and never limit the imposed forces.
        ``dampers`` (see :func:`dampers.metrics`),
        ``support`` (horizontal support force magnitude, N), ``yaw_moment``
        (rig torque on the chassis about global z, N m, including damping),
        ``yaw_stiffness`` (N m/rad),
        ``rack`` (m, zeros without one), ``poses``, ``pose_times`` and
        ``models``. ``lift_time`` is the first wheel lift in seconds from
        the start or None.
        ``grip_warning`` reports demand above mu g without limiting it.
        ``stop_reason`` gives the cause and time of a partial replay.
        ``expected_records`` is the planned number of records, including
        the initial sample, even if the replay stops early.
    """
    time = np.asarray(time, dtype='float64')
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0.0)):
        raise ValueError("replay: time must be finite and increase")
    record_dt = dt if record_dt is None else float(record_dt)
    for name, value in (("gravity", gravity), ("dt", dt),
                        ("pose_dt", pose_dt), ("record_dt", record_dt)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"replay: {name} must be positive and finite")
    if not math.isfinite(speed) or not math.isfinite(smooth) or smooth < 0:
        raise ValueError("replay: invalid speed or smoothing window")
    if not (0 <= brake_bias <= 1 and 0 <= drive_split <= 1):
        raise ValueError("replay: brake_bias and drive_split require [0, 1]")

    def samples(name, values):
        values = np.asarray(values, dtype='float64')
        if values.shape != time.shape:
            raise ValueError(f"replay: one {name} for each time")
        if not np.isfinite(values).all():
            raise ValueError(f"replay: {name} must be finite")
        return values

    ax = _smooth(time, samples("ax", ax), smooth)
    ay = _smooth(time, samples("ay", ay), smooth)
    if rack is not None:
        rack = samples("rack travel", rack)
    models = car.corner_models(mbs, vm, gravity)
    if rigid_tire:
        models = {name: copy.copy(model) for name, model in models.items()}
        for model in models.values():
            model.tire_k *= RIGID_TIRE
            model.tire_c *= RIGID_TIRE
    mass_total = vm.sprung_mass + sum(
        2.0 * car._corner_mass(models[f"{a}_left"]) for a in ("front",
                                                              "rear"))
    inertia_z = float(vm.sprung_inertia[2])
    omega = 2.0 * math.pi * SUPPORT_HZ
    # Side forces on the loaded outer wheels can overpower a soft yaw
    # spring while the equilibrium solver updates the load distribution.
    stiffness = (mass_total * omega ** 2, car.SOFT_SUPPORT)
    damping = (2.0 * mass_total * omega,
               2.0 * math.sqrt(inertia_z * stiffness[1]))
    steer = None
    if rack is not None:
        # Repeat the last knot value for steps that look past the end.
        # The natural spline can still curve between equal values. The
        # acceleration of a table is zero, so the rack of the acceleration
        # level constraint lags its samples and overshoots them (8 percent
        # of a 1 Hz sine sampled at 100 Hz).
        rel = time - time[0]
        stamps = [float(v) for v in rel] + [float(rel[-1]) + 1.0]
        table = [float(v) for v in rack] + [float(rack[-1])]
        steer = (mbs.DriveFunction.spline(stamps, table),
                 mbs.DriveFunction.spline(stamps, [-v for v in table]))
    # CurveDamper exposes the solver state. Its end segments extrapolate,
    # so these two points give exactly c*v at every speed in both directions.
    elements = models.copy()
    for name, model in models.items():
        if model.damper_curve is None:
            elements[name] = copy.copy(model)
            elements[name].damper_curve = ([0., 1.], [0., model.spring_c])
    s, h = car.build(mbs, vm, 0.0, gravity,
                     side_forces={name: 0.0 for name in car.CORNERS},
                     steer_func=steer,
                     dt=dt, models=elements, support=stiffness,
                     support_damping=damping,
                     patch_support=patch_support(vm, speed))
    uprights = {h["corners"][name].nums["upright"]: name
                for name in car.CORNERS}
    total = sum(mass for _, mass in h["bodies"])
    fx_applied, fy_applied = np.empty((2, 4), dtype='float64')

    def loads():
        return np.array([float(mbs.get_tire_state(h["tires"][name])
                               ["normal_force"]) for name in car.CORNERS])

    def apply(a_x, a_y, fz):
        share = (brake_bias if a_x < 0.0 else drive_split)
        braking = a_x < 0.0
        weight = max(float(fz.sum()), 1e-9)
        field = np.array([-a_x, -a_y, -gravity])
        pos = np.asarray(s.get_body_positions())
        quat = np.asarray(s.get_body_quaternions())
        chassis_torque = np.zeros(3)
        applied = {}
        for num, mass in h["bodies"]:
            force = mass * field
            torque = np.zeros(3)
            if num in uprights:
                name = uprights[num]
                k = car.CORNERS.index(name)
                front = name.startswith("front")
                fy = total * a_y * fz[k] / weight
                fx = 0.5 * total * a_x * (share if front else 1.0 - share)
                fx_applied[k], fy_applied[k] = fx, fy
                spin = rot(quat[num]) @ models[name].spin_axis
                down = np.array([0.0, 0.0, -1.0]) + spin[2] * spin
                down /= np.linalg.norm(down)
                lever = pos[num][2] / -down[2]
                patch = np.array([0.0, fy, 0.0])
                drive = np.array([fx, 0.0, 0.0])
                if braking:
                    patch = patch + drive
                else:
                    # The shaft takes the moment of the drive force about
                    # the wheel center to the body.
                    force = force + drive
                    chassis_torque += np.cross(lever * down, drive)
                force = force + patch
                torque = np.cross(lever * down, patch)
            applied[num] = (force, torque)
        for num, (force, torque) in applied.items():
            if 1 == num:
                torque = torque + chassis_torque
            s.set_applied_load(num, list(force), list(torque))

    def equilibrium(scale, fz):
        apply(scale * ax[0], scale * ay[0], fz)
        return s.find_equilibrium(tol=1e-10)

    fz = np.array([(vm.corner_sprung_mass(name.startswith("front"))
                    + car._corner_mass(models[name])) * gravity
                   for name in car.CORNERS], dtype="float64")
    for iteration in range(30):
        res = equilibrium(1.0, fz)
        # Newton restores the pose on failure. With stiff tires a
        # half-load pose can seed the full solve at the same instant.
        if (iteration == 0 and not res["converged"]
                and (ax[0] != 0.0 or ay[0] != 0.0)
                and equilibrium(0.5, fz)["converged"]):
            res = equilibrium(1.0, fz)
        if not res["converged"]:
            raise RuntimeError(f"replay: no equilibrium at the start: "
                               f"{res['message']}")
        new = loads()
        done = np.max(np.abs(new - fz)) < 1e-6 * np.max(new)
        fz = new
        if done:
            break
    else:
        raise RuntimeError("replay: initial load fixed point did not converge")
    s.set_integrator("rk45")
    s.set_tolerances(*TOLERANCES)
    quat0 = np.asarray(s.get_body_quaternions())
    pos0 = np.asarray(s.get_body_positions())
    r0 = rot(quat0[1])

    def corner_offsets(pos, quat):
        r_ch = rot(quat[1])
        return np.array([float((r_ch.T @ (pos[h["corners"][name].nums[
            "upright"]] - pos[1]))[2]) for name in car.CORNERS])

    travel0 = corner_offsets(pos0, quat0)
    every = max(1, round(record_dt / dt))
    pose_every = max(1, round(pose_dt / dt))
    rec = {"time": [], "ax": [], "ay": [], "rack": [], "roll": [],
           "pitch": [], "heave": [], "roll_rate": [], "pitch_rate": [],
           "travel": [], "loads": [], "support": [], "yaw_moment": [],
           "fx": [], "fy": []}
    poses, pose_times, states = [], [], []
    last_record_pose = None
    # At 2 ms per step, 1e-8 of a step covers the rounding of a duration
    # obtained by subtracting two log timestamps up to 100000 s.
    steps = math.floor((time[-1] - time[0]) / dt + 1e-8)
    t0 = time[0]
    lift_time = None
    stop_reason = grip_warning = ""
    mu = getattr(vm, "mu", None)
    for step in range(steps + 1):
        elapsed = step * dt
        t = t0 + elapsed
        a_x = float(np.interp(t, time, ax))
        a_y = float(np.interp(t, time, ay))
        if step > 0:
            apply(a_x, a_y, fz)
            s.solve()
            fz = loads()
        if not np.isfinite(fz).all():
            stop_reason = f"nonfinite tire loads at {elapsed:.3f} s"
            break
        lifted = fz <= 0
        if lift_time is None and lifted.any():
            lift_time = elapsed
        if (lifted[0] and lifted[2]) or (lifted[1] and lifted[3]):
            side = "left" if lifted[0] and lifted[2] else "right"
            stop_reason = (f"lost support on the {side} side at "
                           f"{elapsed:.3f} s")
            break
        if (mu is not None and not grip_warning
                and math.hypot(a_x, a_y) > mu * gravity):
            grip_warning = (f"demand exceeds assumed mu = {mu:g} at "
                            f"{elapsed:.3f} s; input unchanged")
        if 0 == step % every:
            pos = np.asarray(s.get_body_positions())
            quat = np.asarray(s.get_body_quaternions())
            omega = np.asarray(s.get_body_angular_velocities())
            r_ch = rot(quat[1])
            w = r_ch.T @ omega[1]
            rec["time"].append(elapsed)
            rec["ax"].append(a_x)
            rec["ay"].append(a_y)
            rec["rack"].append(0.0 if steer is None else
                               steer[0].eval(elapsed)[0])
            rec["roll"].append(car._roll_angle(quat[1]))
            rec["pitch"].append(float(math.atan2(r_ch[0, 2], r_ch[2, 2])))
            rec["heave"].append(float(pos[1][2] - pos0[1][2]))
            rec["roll_rate"].append(float(w[0]))
            rec["pitch_rate"].append(float(w[1]))
            rec["travel"].append(corner_offsets(pos, quat) - travel0)
            rec["loads"].append(fz)
            rec["fx"].append(fx_applied.copy())
            rec["fy"].append(fy_applied.copy())
            states.append(dampers.sample(mbs, h))
            sup = mbs.get_force_element_loads(h["chassis_support"])
            rec["support"].append(float(np.linalg.norm(
                np.asarray(sup["force_j"])[:2])))
            rec["yaw_moment"].append(float(sup["torque_j"][2]))
        if step % pose_every == 0 or step % every == 0:
            pose = car.vehicle_pose(s, h, follow=True)
            if step % every == 0:
                last_record_pose = pose
            if step % pose_every == 0:
                poses.append(pose)
                pose_times.append(elapsed)
    if last_record_pose is None:
        raise RuntimeError(f"replay: {stop_reason}")
    while pose_times[-1] > rec["time"][-1]:
        poses.pop()
        pose_times.pop()
    if pose_times[-1] < rec["time"][-1]:
        poses.append(last_record_pose)
        pose_times.append(rec["time"][-1])
    out: dict = {k: np.array(v, dtype='float64') for k, v in rec.items()}
    out["tire_demand"] = _tire_demand(
        vm.tires, out["loads"], out.pop("fx"), out.pop("fy"),
        brake_bias, drive_split)
    out["dampers"] = dampers.metrics(out["time"], out["loads"], states)
    out["yaw_stiffness"] = stiffness[1]
    out["expected_records"] = steps // every + 1
    out["lift_time"] = lift_time
    out["grip_warning"] = grip_warning
    out["stop_reason"] = stop_reason
    # The start may be a turn: the angles are from the design pose (the
    # chassis starts level only at a = 0).
    out["roll0"] = car._roll_angle(quat0[1])
    out["pitch0"] = float(math.atan2(r0[0, 2], r0[2, 2]))
    out["poses"] = poses
    out["pose_times"] = np.array(pose_times)
    out["models"] = models
    out["mass"] = total
    return out


def compare(sim_time, sim, log_time, measured, max_lag=0.5):
    """Compare a simulated rate with a measured one on the log times.

    Only finite measured samples within the simulation time span enter the
    zero-lag statistics. At least two pairs are required. Lag candidates
    use their actual overlap, with at least half of these samples and two
    pairs, and ties favor zero lag.

    :return: dict with ``correlation`` (at zero lag), ``gain`` (the least
        squares factor of the simulation onto the measurement),
        ``rms_measured``, ``rms_error`` (no fitting), and ``lag`` (s, the
        delay of the simulation with the best correlation within
        ``max_lag``: + when the simulation leads the measurement)
    """
    sim_time = np.asarray(sim_time, dtype='float64')
    sim = np.asarray(sim, dtype='float64')
    if (sim_time.ndim != 1 or len(sim_time) < 2
            or not np.isfinite(sim_time).all()
            or np.any(np.diff(sim_time) <= 0)):
        raise ValueError("compare: simulation time must be finite "
                         "and increase")
    if sim.shape != sim_time.shape or not np.isfinite(sim).all():
        raise ValueError("compare: simulation values must match and be finite")
    log_time = np.asarray(log_time, dtype='float64')
    measured = np.asarray(measured, dtype='float64')
    if log_time.ndim != 1 or measured.shape != log_time.shape:
        raise ValueError("compare: measured values must match log time")
    if not math.isfinite(max_lag) or max_lag < 0:
        raise ValueError("compare: max_lag must be finite and nonnegative")
    inside = (np.isfinite(log_time) & np.isfinite(measured)
              & (log_time >= sim_time[0]) & (log_time <= sim_time[-1]))
    t, m = log_time[inside], measured[inside]
    if len(t) < 2:
        raise ValueError("compare: at least two overlapping finite pairs "
                         "required")
    y = np.interp(t, sim_time, sim)

    def centered(values):
        # Rounding the mean of a constant can leave a nonzero residual.
        if values.size and np.ptp(values) == 0.0:
            return np.zeros_like(values, dtype='float64')
        return values - values.mean()

    mc, yc = centered(m), centered(y)
    den = math.sqrt(float(mc @ mc) * float(yc @ yc))
    corr = float(mc @ yc) / den if den > 0.0 else 0.0
    gain = float(yc @ mc) / float(yc @ yc) if float(yc @ yc) > 0 else 0.0
    differences = np.diff(np.unique(t))
    step = float(np.median(differences)) if differences.size else 0.0
    best, lag = corr, 0.0
    minimum = max(2, math.ceil(len(t) / 2))
    if step > 0.0 and den > 0.0:
        for k in range(-int(max_lag / step), int(max_lag / step) + 1):
            if k == 0:
                continue
            shifted_time = t - k * step
            valid = ((shifted_time >= sim_time[0])
                     & (shifted_time <= sim_time[-1]))
            if np.count_nonzero(valid) < minimum:
                continue
            shifted = np.interp(shifted_time[valid], sim_time, sim)
            mcc = centered(m[valid])
            sc = centered(shifted)
            d = math.sqrt(float(mcc @ mcc) * float(sc @ sc))
            c = float(mcc @ sc) / d if d > 0.0 else 0.0
            if c > best + 1e-12:
                best, lag = c, k * step
    return {"correlation": corr, "gain": gain,
            "rms_measured": float(np.sqrt(np.mean(m * m))),
            "rms_error": float(np.sqrt(np.mean((y - m) ** 2))),
            "lag": lag}

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
