"""Closed-loop driver for the synthetic stadium in track/Asphalt.hpp."""

import math

from .vehicle import PERIOD, Setup, build

_STRAIGHT = 80.0
_RADIUS = 32.0
_HALF_TURN = math.pi * _RADIUS
_OPPOSITE = _STRAIGHT + _HALF_TURN
_LENGTH = 2 * _OPPOSITE
# Asphalt has no hard edge. Use the full-bank band as the road corridor.
_HALF_WIDTH = 4.0
_ROLLING = Setup(road="circuit", speed=9.0, rpm=4100.0)


def _project(x, y):
    """Return centerline station and signed inward lateral error in meters."""
    if x > _STRAIGHT:
        angle = math.atan2(x - _STRAIGHT, _RADIUS - y)
        station = _STRAIGHT + _RADIUS * angle
    elif x < 0.0:
        angle = math.atan2(-x, y - _RADIUS)
        station = _OPPOSITE + _STRAIGHT + _RADIUS * angle
    elif y > _RADIUS:
        station = _OPPOSITE + _STRAIGHT - x
    else:
        station = x
    radius = math.hypot(x - min(_STRAIGHT, max(0.0, x)), y - _RADIUS)
    return station % _LENGTH, _RADIUS - radius


def _center(station):
    station %= _LENGTH
    if station < _STRAIGHT:
        return station, 0.0
    if station < _OPPOSITE:
        angle = (station - _STRAIGHT) / _RADIUS
        return (_STRAIGHT + _RADIUS * math.sin(angle),
                _RADIUS * (1.0 - math.cos(angle)))
    if station < _OPPOSITE + _STRAIGHT:
        return _OPPOSITE + _STRAIGHT - station, 2.0 * _RADIUS
    angle = (station - _OPPOSITE - _STRAIGHT) / _RADIUS
    return -_RADIUS * math.sin(angle), _RADIUS * (1.0 + math.cos(angle))


def _speed_target(station):
    corner_speed = 9.0
    straight_speed = 14.0
    remaining = _STRAIGHT - station % _OPPOSITE
    # Brake before turn-in, leaving feedback margin for the lower target.
    return min(straight_speed,
               math.sqrt(corner_speed**2 + 2.4 * max(0.0, remaining - 4)))


def command(snapshot):
    """Map the latest native snapshot to keyword arguments for ``step``.

    Steering is in steering-wheel radians. The preview uses only the current
    pose and the fixed course. Gear hysteresis uses the last applied gear.
    """
    x, y = snapshot["position"][:2]
    yaw = snapshot["rpy"][2]
    speed = snapshot["speed"]
    station, _ = _project(x, y)
    tx, ty = _center(station + max(5.0, 0.65 * speed))
    dx, dy = tx - x, ty - y
    left = -math.sin(yaw) * dx + math.cos(yaw) * dy
    curvature = 2.0 * left / (dx * dx + dy * dy)
    steer = 15.5 * math.atan(2.31 * curvature)

    speed_error = _speed_target(station) - speed
    throttle = max(0.0, min(0.65, 0.14 + 0.24 * speed_error))
    brake = max(0.0, min(0.45, -0.12 * (speed_error + 0.7)))
    shift_speed = 11.2 if snapshot["gear"] == 2 else 12.8
    gear = 2 if speed >= shift_speed else 1
    return dict(steer=max(-5.0, min(5.0, steer)), throttle=throttle,
                brake=brake, gear=gear, clutch=1.0)


class _LapTimer:
    # Axis, direction, line coordinate, and center across the gate.
    _start = (0, 1, 0.0, 0.0)
    _gates = (_start, (1, 1, _RADIUS, _STRAIGHT + _RADIUS),
              (0, -1, _STRAIGHT / 2, 2 * _RADIUS),
              (1, -1, _RADIUS, -_RADIUS), _start)

    def __init__(self):
        self.next_gate = 0
        self.start_time = None

    def observe(self, before, after):
        """Return the finish timestamp only after all ordered crossings."""
        axis, direction, line, center = self._gates[self.next_gate]
        p, q = before["position"], after["position"]
        a = direction * (p[axis] - line)
        b = direction * (q[axis] - line)
        if not a < 0.0 <= b:
            return None
        fraction = -a / (b - a)
        across = p[1 - axis] + fraction * (q[1 - axis] - p[1 - axis])
        if abs(across - center) > _HALF_WIDTH:
            return None

        stamp = before["time"] + fraction * (after["time"] - before["time"])
        self.next_gate += 1
        if self.next_gate == 1:
            self.start_time = stamp
        if self.next_gate == len(self._gates):
            return stamp
        return None


def _observe(snapshot, summary):
    position = snapshot["position"]
    values = [*snapshot["rpy"], snapshot["time"], snapshot["speed"],
              snapshot["rod_error"], snapshot["driver_error"],
              *snapshot["drive_torque"], *snapshot["brake_torque"]]
    if not all(map(math.isfinite, values)):
        raise RuntimeError("nonfinite circuit state")
    for point in (position, *snapshot["centers"]):
        if not all(map(math.isfinite, point)):
            raise RuntimeError("nonfinite circuit position")
        offset = abs(_project(*point[:2])[1])
        if offset > _HALF_WIDTH:
            raise RuntimeError(
                f"left road at {snapshot['time']:.3f} s: "
                f"point {point}, offset {offset:.3f} m"
            )
        peak_offset = summary["max_road_offset_m"]
        summary["max_road_offset_m"] = max(peak_offset, offset)

    lateral = _project(*position[:2])[1]
    for name, value in (("lateral_m", lateral),
                        ("speed_m_s", snapshot["speed"])):
        limits = summary.setdefault(name, [value, value])
        limits[0] = min(limits[0], value)
        limits[1] = max(limits[1], value)
    for name in ("rod_error", "driver_error"):
        peak = f"max_{name}"
        summary[peak] = max(summary[peak], abs(snapshot[name]))
    for k, tire in enumerate(snapshot["tires"]):
        limits = summary["active_stations"][k]
        limits[0] = min(limits[0], tire["active"])
        limits[1] = max(limits[1], tire["active"])
        summary["kerb_samples"][k] += int(tire["material"] == 1)


def lap(setup=_ROLLING, *, max_time=60.0, on_command=None, on_snapshot=None,
        suspension=None):
    """Simulate a lap and return a JSON-safe summary.

    ``setup`` must use the circuit road. The timer excludes the run-up to
    the start line; extrema and contact counts include it and the finish
    sample. Station ranges and loaded kerb sample counts follow native
    wheel order (front left, front right, rear left, rear right).
    ``on_command``, if supplied, receives a copy of each command after the
    runner accepts it, including the command for the finish sample.
    ``on_snapshot`` receives the initial and every subsequent publication.
    ``suspension``, when supplied, configures the vehicle before the run.
    Raise ``RuntimeError`` for off-road or incomplete runs.
    """
    if setup.road != "circuit":
        raise ValueError("lap requires Setup(road='circuit')")
    if not math.isfinite(max_time) or max_time < PERIOD:
        raise ValueError("max_time must be finite and at least one period")

    runner = (build(setup) if suspension is None
              else build(setup, suspension=suspension))
    snapshot = runner.snapshot()
    timer = _LapTimer()
    summary = dict(
        scalar=setup.scalar, stations=setup.stations, max_road_offset_m=0.0,
        max_rod_error=0.0, max_driver_error=0.0, max_xy_step_m=0.0,
        max_drive_torque_nm=0.0, max_brake_torque_nm=0.0,
        active_stations=[[setup.stations, 0] for _ in range(4)],
        kerb_samples=[0] * 4,
    )
    gears = set()
    _observe(snapshot, summary)
    if on_snapshot is not None:
        on_snapshot(snapshot)
    for step in range(1, math.floor(max_time / PERIOD) + 1):
        before = snapshot
        controls = command(before)
        snapshot = runner.step(**controls)
        if on_command is not None:
            on_command(controls.copy())
        _observe(snapshot, summary)
        if on_snapshot is not None:
            on_snapshot(snapshot)
        gears.add(snapshot["gear"])
        distance = math.dist(before["position"][:2], snapshot["position"][:2])
        summary["max_xy_step_m"] = max(summary["max_xy_step_m"], distance)
        for key in ("drive_torque", "brake_torque"):
            peak = f"max_{key}_nm"
            summary[peak] = max(summary[peak], *map(abs, snapshot[key]))
        finish = timer.observe(before, snapshot)
        if finish is not None:
            peak_lateral = max(map(abs, summary["lateral_m"]))
            return dict(summary, steps=step, gears=sorted(gears),
                        start_time_s=timer.start_time, finish_time_s=finish,
                        lap_time_s=finish - timer.start_time,
                        max_lateral_error_m=peak_lateral)
    raise RuntimeError(
        f"incomplete circuit lap after {snapshot['time']:.3f} s "
        f"({timer.next_gate}/{len(timer._gates)} gates)"
    )


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
