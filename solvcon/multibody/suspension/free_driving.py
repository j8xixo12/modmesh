# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Open-loop four-wheel dynamics on level ground.

Start at design ride height, moving straight with no yaw rate. The rack
uses a linearized steering gain. Pedals request longitudinal force per
normal load, with rear drive and four-wheel braking. There is no engine,
drag, ABS, speed controller or path correction. Mid-turn starts, sensor
offsets and uncalibrated tire and pedal models can cause large drift.
These exploratory trajectories cannot predict lap times.
"""

import math
from types import SimpleNamespace

import numpy as np

from . import car, driving
from . import racechrono as rc
from .metrics import rot

__all__ = ['MAX_DURATION', 'comparison', 'reference_lap', 'simulate',
           'steps', 'trim_record', 'window']

MAX_DURATION = 600


def reference_lap(log, ref, speed=None):
    """Select one recorded lap number and optional zero-based speed index.

    :param log: result of :func:`racechrono.read_csv`
    :return: :func:`driving.lap` with optional GPS track in log time
    """
    driver = rc.driver_channels(log)
    spans = [s for s in driver['laps'] if s[0] == ref]
    if len(spans) != 1:
        raise ValueError("Select a unique recorded reference lap number")
    if not driver['speeds']:
        raise ValueError("No usable speed channel")
    if speed is not None:
        driver = rc.select_speed(driver, speed)
    lap = driving.lap(driver, spans[0])
    lap['notes'].extend(driver['notes'])
    try:
        lap['gps'] = rc.gps_track(log)
    except ValueError as exc:
        lap['gps'] = None
        lap['notes'].append(str(exc))
    lap['steering_check'] = _steering_check(lap)
    return lap


def _steering_check(lap):
    """Screen the logged sign against changes of GPS heading on the lap."""
    gps = lap['gps']
    if gps is None or 'steering' not in lap['data']:
        return None
    time = np.arange(0., lap['time'][-1], .5, dtype='float64')
    if len(time) < 12:
        return None
    try:
        x, y = (_sample(gps['time'] - lap['start'], gps[k], time, 'GPS')
                for k in ('x', 'y'))
        wheel = _sample(lap['time'], lap['data']['steering'], time[1:-1],
                        'steering')
    except ValueError:
        return None
    dx, dy = np.diff(x), np.diff(y)
    moving = np.hypot(dx, dy) >= 3.
    turn = np.diff(np.unwrap(np.arctan2(dy, dx)))
    valid = moving[:-1] & moving[1:] & (abs(turn) < np.pi / 2)
    angle = turn[valid]
    if (len(angle) < 10 or np.count_nonzero(angle > .05) < 2
            or np.count_nonzero(angle < -.05) < 2
            or np.std(wheel[valid]) < np.radians(2)):
        return None
    return float(np.corrcoef(angle, wheel[valid])[0, 1])


def _sample(time, values, target, key):
    good = np.isfinite(values)
    t, y = time[good], values[good]
    if not len(t) or target[0] < t[0] - 1e-9 or target[-1] > t[-1] + 1e-9:
        raise ValueError(f"{key}: missing window edges")
    first = max(0, t.searchsorted(target[0] + 1e-9, 'right') - 1)
    stop = t.searchsorted(target[-1] - 1e-9) + 1
    if rc.time_gaps(t[first:stop]).any():
        raise ValueError(f"{key}: gap over {rc.MAX_GAP:g} s")
    if key.endswith('_pos') and np.any(
            (y[first:stop] < 0) | (y[first:stop] > 100)):
        raise ValueError(f"{key}: expected 0 to 100%")
    return np.interp(target, t, y)


def window(lap, start, duration, *, zero=0.0, sign=1) -> dict:
    """Sample a reference lap from ``start`` seconds into the lap.

    Linear interpolation at up to 10 ms spacing. Steering is
    ``sign * (logged - zero)`` in radians, positive left. Use accelerator
    position (otherwise throttle) and brake position, never pressure.
    Missing pedal channels mean zero demand and are flagged. GPS is
    translated to the start and rotated along the first 0.25 s chord.

    :return: ``inputs`` for :func:`simulate`, recorded ``speed`` (m/s),
        optional ``x``, ``y`` (m) on the input clock, and ``notes``
    """
    if not (0 <= start and 0 < duration <= MAX_DURATION
            and start + duration <= lap['time'][-1] + 1e-9):
        raise ValueError(f"Choose 0 < duration <= {MAX_DURATION} s "
                         "within the lap")
    if sign not in (-1, 1) or not np.isfinite(zero):
        raise ValueError("Invalid steering sign or zero")
    count = int(np.ceil(duration * 100))
    time = np.linspace(0, duration, count + 1, dtype='float64')
    target = time + start
    data = lap['data']
    notes = list(lap['notes'])
    check = lap.get('steering_check')
    if check is not None and sign * check < -.5:
        notes.insert(0, "Warning: steering sign conflicts with GPS turns "
                     f"on this lap (correlation {sign * check:.2f}).")

    def read(key):
        if key not in data:
            if key.endswith('_pos'):
                notes.append(f"Missing {key}: assuming zero")
                return np.zeros_like(time, dtype='float64')
            raise ValueError(f"Missing {key} channel")
        return _sample(lap['time'], data[key], target, key)

    pedal = 'accelerator_pos'
    if pedal not in data and 'throttle_pos' in data:
        pedal = 'throttle_pos'
        notes.append("Using throttle position as drive")
    speed = read('speed')
    inputs = {'time': time, 'speed': speed[0],
              'steering': sign * (read('steering') - zero),
              'drive': read(pedal) / 100, 'brake': read('brake_pos') / 100}
    out = {'inputs': inputs, 'speed': speed, 'notes': notes}
    gps = lap['gps']
    if gps is not None:
        try:
            # A held fix can straddle the lap boundary.
            stamps = np.column_stack((gps['time'], gps['last_time']))
            stamps = stamps.ravel() - lap['start']
            keep = ((stamps >= 0) & (stamps <= lap['time'][-1])
                    & np.r_[True, np.diff(stamps) > 0])
            xy = np.column_stack([
                _sample(stamps[keep], np.repeat(gps[k], 2)[keep],
                        target, 'GPS') for k in ('x', 'y')])
            xy -= xy[0]
            chord = xy[min(25, len(time) - 1)]
            length = np.linalg.norm(chord)
            if length < 1:
                raise ValueError("GPS: initial chord shorter than 1 m")
            c, s = chord / length
            out['x'], out['y'] = (xy @ [[c, -s], [s, c]]).T
        except ValueError as exc:
            notes.append(str(exc))
    if gps is not None and 'x' in out:
        source = lap['sources'].get('accuracy')
        if source and source.lower() == gps['source'].lower():
            try:
                accuracy = read('accuracy')
                if accuracy.min() > 0:
                    out['gps_accuracy'] = accuracy
            except ValueError as exc:
                notes.append(str(exc))
        if 'gps_accuracy' in out:
            worst = out['gps_accuracy'].max()
            notes.append(f"Reported GPS accuracy up to {worst:.2f} m. "
                         "Heading and alignment uncertainty unknown.")
        else:
            notes.append("GPS uncertainty unknown for this window.")
    return out


def trim_record(record, end):
    """Keep window samples through run-relative ``end`` (s), interpolating
    only the final sample if it falls between recorded times.
    """
    inputs = record['inputs']
    time = np.asarray(inputs['time'], dtype='float64')
    if (time.ndim != 1 or len(time) < 2 or time[0] != 0
            or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
            or not 0 < end <= time[-1]):
        raise ValueError("Need a positive end within an increasing window")
    target = np.append(time[:time.searchsorted(end)], end)

    def trim(values):
        values = np.asarray(values, dtype='float64')
        if values.shape != time.shape or not np.isfinite(values).all():
            raise ValueError("Need matching finite recorded histories")
        return np.interp(target, time, values)

    out: dict = dict(record, inputs=dict(inputs, time=target))
    for key in ('steering', 'drive', 'brake'):
        out['inputs'][key] = trim(inputs[key])
    for key in ('speed', 'x', 'y', 'gps_accuracy'):
        if key in record:
            out[key] = trim(record[key])
    if 'notes' in record:
        out['notes'] = list(record['notes'])
    return out


def comparison(record, result):
    """Compare one complete open-loop run on the recorded input clock.

    RMS errors include initial alignment and speed initialization. Repeated
    GPS fixes and resampled values are not independent measurements.
    """
    time = record['inputs']['time']
    clock = result['time']
    if clock[0] != time[0] or clock[-1] != time[-1]:
        raise ValueError("Model and recording must cover the same window")

    def error(key):
        return np.interp(time, clock, result[key]) - record[key]

    speed = error('speed')
    out = {'speed_error': speed, 'speed_rms': np.sqrt(np.mean(speed**2))}
    if 'x' in record:
        distance = np.hypot(error('x'), error('y'))
        out.update(separation=distance,
                   position_rms=np.sqrt(np.mean(distance**2)))
    return out


def simulate(mbs, vehicle, time, steering, drive, brake, speed, **options):
    """Run :func:`steps` to completion and return its trajectory."""
    for progress, result in steps(mbs, vehicle, time, steering, drive,
                                  brake, speed, **options):
        if result is not None:
            return result
    raise RuntimeError("Simulation ended without a trajectory")


class _Poses:
    """Keep only body transforms and indices, without the live solver."""

    def __init__(self, count, nbody, handles):
        self.positions = np.empty((count, nbody, 3), dtype='float64')
        self.quaternions = np.empty((count, nbody, 4), dtype='float64')
        corners = {key: SimpleNamespace(nums=c.nums.copy())
                   for key, c in handles['corners'].items()}
        self.handles = dict(corners=corners, cg=handles['cg'],
                            arb_nums=handles.get('arb_nums', {}))

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        pos, quat = self.positions[index], self.quaternions[index]
        frame = SimpleNamespace(get_body_positions=lambda: pos,
                                get_body_quaternions=lambda: quat)
        return car.vehicle_pose(frame, self.handles, follow=True)


def _valid_tire(state):
    values = (state['normal_force'], state['longitudinal_force'],
              state['lateral_force'], state['slip_angle'],
              state['force_slip_angle'], state['longitudinal_demand'])
    return state['normal_force'] >= 0 and all(map(math.isfinite, values))


def _event(state):
    load = state['normal_force']
    if not state['in_contact'] or not load:
        return 'lift'
    demand = state['longitudinal_demand']
    # On the rising branch the inverse matches demand to roundoff.
    if demand and not math.isclose(state['longitudinal_force'],
                                   demand * load, rel_tol=1e-12):
        return 'lock' if demand < 0 else 'spin'
    return None


def _tire_sample(model, state):
    load = state['normal_force']
    unavailable = np.nan, False, np.nan, np.nan, np.nan
    if not state['in_contact'] or not 0 < load < math.inf:
        return unavailable
    mx, my = model.friction(load)
    lx, ly = mx * load, my * load
    if not (0 < lx < math.inf and 0 < ly < math.inf):
        return unavailable
    usage = math.hypot(state['longitudinal_force'] / lx,
                       state['lateral_force'] / ly)
    alpha = state['force_slip_angle']
    demand = state['longitudinal_demand']
    if not all(map(math.isfinite, (usage, alpha, demand))):
        return np.nan, False, np.nan, lx, ly
    _, _, kappa = model.force_for_demand(load, demand * load, alpha)
    if not math.isfinite(kappa):
        return usage, False, np.nan, lx, ly
    if abs(kappa) >= 1:
        return usage, True, kappa, lx, ly
    # Only the projected lateral component uses the lateral curve.
    lat = model.lateral
    tangent = math.tan(alpha)
    sigma = math.hypot(kappa, tangent) / (1 + kappa)
    x = lat['stiffness'] * sigma
    phase = lat['shape'] * math.atan(x - lat['curvature'] * (x - math.atan(x)))
    return usage, tangent != 0 and phase >= math.pi / 2, kappa, lx, ly


def _patch_angle(heading, velocity, omega, arm):
    """Travel relative to the wheel heading, retaining backward motion."""
    vx, vy = (velocity + np.cross(omega, arm))[:2]
    if math.hypot(vx, vy) <= 1e-6:
        return np.nan
    return math.remainder(math.atan2(vy, vx) - heading, 2 * math.pi)


def _record_motion(out, row, pos, quat, velocities, rates, handles, vehicle,
                   states):
    vx, vy = velocities[1, :2]
    r = rot(quat[1])
    yaw = math.atan2(r[1, 0], r[0, 0])
    out['yaw'][row] = yaw
    out['roll'][row] = math.atan2(r[2, 1], r[2, 2])
    out['pitch'][row] = math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0]))
    out['sideslip'][row] = math.remainder(math.atan2(vy, vx) - yaw,
                                          2 * math.pi)
    for j, key in enumerate(car.CORNERS):
        num = handles['corners'][key].nums['upright']
        spin = rot(quat[num]) @ handles['models'][key].spin_axis
        # The wheel plane is periodic in pi, including on a return straight.
        angle = math.atan2(-spin[0], spin[1]) - yaw
        out['wheel_angle'][row, j] = math.remainder(angle, math.pi)
        # Mirrored spin axes reverse the solver's lateral direction.
        side = 1 if math.cos(angle) >= 0 else -1
        state = states[j]
        out['contact'][row, j] = state['in_contact']
        out['patch_angle'][row, j] = _patch_angle(
            yaw + out['wheel_angle'][row, j], velocities[num], rates[num],
            state['contact'] - pos[num]) if state['in_contact'] else np.nan
        out['loads'][row, j] = state['normal_force']
        out['fx'][row, j] = state['longitudinal_force']
        out['fy'][row, j] = side * state['lateral_force']
        out['slip_angle'][row, j] = side * state['slip_angle']
        out['force_slip_angle'][row, j] = side * state['force_slip_angle']
        usage, saturated, kappa, lx, ly = _tire_sample(
            vehicle.tire(j < 2), state)
        out['fx_limit'][row, j] = lx
        out['fy_limit'][row, j] = ly
        out['slip_ratio'][row, j] = kappa
        out['utilization'][row, j] = usage
        out['saturation'][row, j] = saturated


def _check_rack(drive, time):
    """Reject excursions of the cubic rack drive between steering samples."""
    limit = .06
    message = "Rack request exceeds 60 mm; check ratio and zero"
    rack, rate, curvature = np.array(
        [drive.eval(t) for t in time], dtype='float64').T
    if (not np.isfinite((rack, rate, curvature)).all()
            or np.max(abs(rack)) > limit):
        raise ValueError(message)

    # A cubic stays within the convex hull of its Bezier control points.
    # Only a segment with a control point beyond the limit needs its extrema.
    h = np.diff(time)
    left = rack[:-1] + h * rate[:-1] / 3
    right = rack[1:] - h * rate[1:] / 3
    for i in np.flatnonzero((abs(left) > limit) | (abs(right) > limit)):
        slope = (curvature[i + 1] - curvature[i]) / (2 * h[i])
        for root in np.roots([slope, curvature[i], rate[i]]):
            if np.isreal(root) and 0 < root.real < h[i]:
                if abs(drive.eval(time[i] + root.real)[0]) > limit:
                    raise ValueError(message)


def steps(mbs, vehicle, time, steering, drive, brake, speed, *,
          ratio=None, drive_gain=0.5, brake_gain=0.8, dt=0.001,
          keep_partial=False):
    """Yield (fraction, None) during integration, then (1, trajectory).

    :param time: increasing seconds from zero
    :param steering: steering wheel radians (+left), spline rack drive
    :param drive: linear drive history, 0 to 1
    :param brake: linear brake history, 0 to 1
    :param speed: initial m/s only
    :param ratio: steering ratio, defaults to vehicle value
    :param drive_gain: full drive Fx/Fz per rear tire
    :param brake_gain: full brake -Fx/Fz per tire, subtracted from drive
    :param dt: maximum step in seconds
    :param keep_partial: on integration failure, retain at least two valid
        motion samples through the last saved pose. Only partial results
        include ``stop_reason`` with the failure time.
    :return: final yield includes time (s), chassis CG x/y from start
        in fixed world axes (forward/left, m), speed (m/s), yaw_rate
        (rad/s) and minimum normal force per corner (N, car.CORNERS).
        ``motion`` samples the trajectory near 50 Hz with unwrapped yaw,
        roll, pitch (nose down positive), sideslip (velocity minus yaw),
        prescribed rack (m), relative wheel_angle, kinematic slip_angle and
        possibly relaxed force_slip_angle (rad, raw angles even when
        unloaded), patch_angle (contact velocity direction from wheel
        heading, rad, NaN without load or motion), model
        slip_ratio (+ drive, - braking, NaN without load), loads, tire
        fx/fy (N), contact, utilization and saturation. Positive fx drives;
        fy and slip_angle are positive left on both sides. Utilization is the
        force ellipse norm using fx_limit and fy_limit (mu * load, N;
        limits and norm are NaN without loaded contact). Saturation flags
        modeled lock, spin or lateral curve peak passage with lateral slip.
        Neither measures real grip reserve. ``poses[i]`` gives a
        follow-camera vehicle_pose at
        the same motion sample, with corner geometry in ``models``.
        Both include up to two extra transitions per motion interval for
        lift or unmet longitudinal demand (relative tolerance 1e-12).
        Exact lock/spin and lateral peak flags are evaluated at samples.
    """
    time, steering, drive, brake = arrays = [
        np.asarray(a, dtype='float64') for a in (time, steering, drive, brake)]
    if (time.ndim != 1 or len(time) < 2 or time[0] != 0
            or np.any(np.diff(time) <= 0)
            or any(a.shape != time.shape or not np.isfinite(a).all()
                   for a in arrays)):
        raise ValueError("Need matching finite histories from t=0, "
                         "strictly increasing time")
    ratio = vehicle.steer_ratio if ratio is None else ratio
    if ratio is None or not 0 < ratio < np.inf:
        raise ValueError("Specify a positive steering ratio")
    if not (2 <= speed <= 120 and 0.0001 <= dt <= 0.002
            and 0 <= drive_gain <= 2 and 0 <= brake_gain <= 2
            and time[-1] <= MAX_DURATION):
        raise ValueError("Check speed (2-120 m/s), gains (0-2), "
                         f"step (0.1-2 ms) and duration (<={MAX_DURATION} s)")
    if any(np.any((a < 0) | (a > 1)) for a in (drive, brake)):
        raise ValueError("Pedal fractions must be in [0, 1]")
    if not vehicle.front.has_rack:
        raise ValueError("Front suspension needs a steering rack")
    gain = car.kinematic_steer(mbs, vehicle, 0.01) / 0.01
    if not np.isfinite(gain) or abs(gain) < 1e-6:
        raise ValueError("Invalid rack gain")
    rack = steering / ratio / gain
    stamps = np.r_[time, time[-1] + 1].tolist()
    travel = np.r_[rack, rack[-1]]
    steer = tuple(mbs.DriveFunction.spline(stamps, a.tolist())
                  for a in (travel, -travel))
    _check_rack(steer[0], time)
    count = int(np.ceil(time[-1] / dt))
    clock = np.linspace(0, time[-1], count + 1, dtype='float64')
    front = -brake_gain * brake
    rear = front + drive_gain * drive
    demands = tuple(mbs.DriveFunction.table(stamps, [*d, d[-1]])
                    for d in (front, rear))
    system, handles = car.build(mbs, vehicle, steer_func=steer,
                                dt=clock[1], speed=speed, with_slip=True,
                                longitudinal=demands)
    system.set_integrator("rk45")
    system.set_tolerances(1e-7, 1e-10)
    tires = [handles['tires'][key] for key in car.CORNERS]
    history = np.empty((count + 1, 4), dtype='float64')
    stride = round(.02 / clock[1]) if count > 1 else 1
    intervals = (count + stride - 1) // stride
    n = 1 + 3 * intervals
    samples = np.empty(n, dtype='intp')
    motion: dict[str, np.ndarray] = {
        k: np.empty(n, dtype='float64')
        for k in ('yaw', 'roll', 'pitch', 'sideslip')}
    for key in ('wheel_angle', 'slip_angle', 'slip_ratio', 'patch_angle',
                'loads', 'fx', 'fy', 'force_slip_angle', 'fx_limit',
                'fy_limit', 'utilization', 'contact', 'saturation'):
        dtype = 'bool' if key in ('contact', 'saturation') else 'float64'
        motion[key] = np.empty((n, 4), dtype=dtype)
    nbody = np.asarray(system.get_body_positions(), dtype='float64').shape[0]
    poses = _Poses(n, nbody, handles)
    states = [mbs.get_tire_state(tire) for tire in tires]
    minimum = np.array([s['normal_force'] for s in states], dtype='float64')
    saved_minimum = minimum.copy()
    stop_reason = None
    row = extra = 0
    previous = None
    for i in range(count + 1):
        if i:
            try:
                system.solve()
            except RuntimeError as exc:
                if not keep_partial or row < 2:
                    raise
                stop_reason = f"Solver failed at {clock[i]:.6f} s: {exc}"
                break
            for j, tire in enumerate(tires):
                if vehicle.relaxation_length > 0:
                    mbs.commit_tire(tire)
                states[j] = mbs.get_tire_state(tire)
                load = states[j]['normal_force']
                minimum[j] = np.minimum(minimum[j], load)
        pos = np.asarray(system.get_body_positions(), 'float64')
        x, y = pos[1, :2]
        velocities = np.asarray(system.get_body_velocities(), 'float64')
        vx, vy = velocities[1, :2]
        rates = np.asarray(system.get_body_angular_velocities(), 'float64')
        yaw = rates[1, 2]
        history[i] = x, y, np.hypot(vx, vy), yaw
        reason = None
        offset = abs(system.get_sim_time() - clock[i])
        if not keep_partial:
            if (not np.isfinite(history[i]).all() or history[i, 2] < 1
                    or offset > 1e-7):
                raise RuntimeError(f"Solver failed or speed below 1 m/s "
                                   f"at {clock[i]:.3f} s")
            if any(not 0 <= s['normal_force'] < math.inf for s in states):
                raise RuntimeError("Invalid tire load")
        elif not offset <= 1e-7:
            reason = "Solver failed"
        elif (not np.isfinite(history[i]).all() or not np.isfinite(pos).all()
              or not np.isfinite(velocities).all()
              or not np.isfinite(rates).all()
              or not all(map(_valid_tire, states))):
            reason = "Invalid state"
        elif history[i, 2] < 1:
            reason = "Lost speed below 1 m/s"
        if reason:
            stop_reason = f"{reason} at {clock[i]:.6f} s"
            break
        events = tuple(map(_event, states))
        regular = i % stride == 0 or i == count
        if regular:
            extra = 0
        change = events != previous and extra < 2
        previous = events
        if regular or change:
            if not regular:
                extra += 1
            samples[row] = i
            quat = np.asarray(system.get_body_quaternions(), 'float64')
            if keep_partial and not np.isfinite(quat).all():
                stop_reason = f"Invalid state at {clock[i]:.6f} s"
                break
            _record_motion(motion, row, pos, quat, velocities, rates,
                           handles, vehicle, states)
            poses.positions[row] = pos
            poses.quaternions[row] = quat
            saved_minimum[:] = minimum
            row += 1
        if i % 5 == 0 and i < count:
            yield i / count, None
    samples = samples[:row]
    if stop_reason:
        if not keep_partial or row < 2:
            raise RuntimeError(stop_reason)
        end = samples[-1] + 1
        clock = clock[:end].copy()
        history = history[:end].copy()
        minimum = saved_minimum
    for key in motion:
        motion[key].resize((row,) + motion[key].shape[1:])
    poses.positions.resize((row, nbody, 3))
    poses.quaternions.resize((row, nbody, 4))
    history[:, :2] -= history[0, :2].copy()
    x, y, speed, yaw = history.T
    motion.update(time=clock[samples], x=x[samples], y=y[samples],
                  speed=speed[samples], yaw_rate=yaw[samples],
                  yaw=np.unwrap(motion['yaw']))
    motion['rack'] = np.array([steer[0].eval(t)[0] for t in motion['time']],
                              dtype='float64')
    result = {'time': clock, 'x': x, 'y': y, 'speed': speed,
              'yaw_rate': yaw, 'minimum_load': minimum, 'motion': motion,
              'poses': poses, 'pose_times': motion['time'],
              'models': handles['models']}
    if stop_reason:
        result['stop_reason'] = stop_reason
    yield 1, result


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
