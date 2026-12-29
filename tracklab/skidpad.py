"""Synthetic constant-radius tracking and moderate-load handling diagnostic.

The driver tracks a flat 40 m circle from a rolling, tangent start. The
reported steering gradient is a two-point closed-loop diagnostic: path
offset, speed control and the tire and steering models all affect it. It is
not a measured understeer gradient, a grip limit, or a comparison at the
limit. Steering effort is the native feedback model's output.
"""

from concurrent.futures import ThreadPoolExecutor
import math
from statistics import fmean

from .validation import check_clock, check_contact, require
from .vehicle import PERIOD, Setup, build

RADIUS_M = 40.0
SPEEDS_M_S = (7.0, 11.0)
PROFILES = ("street", "hybrid", "cup")
CORNERS = ("front_left", "front_right", "rear_left", "rear_right")
_DIRECTIONS = {"left": 1, "right": -1}
_FRAMES = 2
_CONTROL_S = _FRAMES * PERIOD
_WARMUP = 1000
_SAMPLES = 500


def _geometry(snapshot, center):
    x, y = snapshot["position"][:2]
    dx, dy = x - center[0], y - center[1]
    return math.atan2(dy, dx), math.hypot(dx, dy) - RADIUS_M


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _command(snapshot, center, turn, speed_error, integral):
    azimuth, _ = _geometry(snapshot, center)
    # Project onto the circle and preview 5 m along the prescribed direction.
    ahead = azimuth + turn * 5.0 / RADIUS_M
    x, y = snapshot["position"][:2]
    dx = center[0] + RADIUS_M * math.cos(ahead) - x
    dy = center[1] + RADIUS_M * math.sin(ahead) - y
    yaw = snapshot["rpy"][2]
    left = -math.sin(yaw) * dx + math.cos(yaw) * dy
    curvature = 2.0 * left / (dx * dx + dy * dy)
    steer = _clamp(15.5 * math.atan(2.31 * curvature), -3.0, 3.0)

    pedal = 0.16 + 0.24 * speed_error + integral
    return dict(steer=steer, throttle=_clamp(pedal, 0.0, 0.65),
                brake=_clamp(-pedal * 0.25, 0.0, 0.35), clutch=1.0, gear=2)


def _speed(snapshot):
    return math.hypot(*snapshot["velocity"][:2])


def _sample(snapshot, path_error, speed_error, turn, rack_gain):
    roll, _, yaw = snapshot["rpy"]
    vx, vy = snapshot["velocity"][:2]
    ax, ay = snapshot["acceleration"][:2]
    c, s = math.cos(yaw), math.sin(yaw)
    loads = snapshot["fz"]
    fl, fr, rl, rr = loads
    return dict(
        path_error_m=path_error, speed_error_m_s=speed_error,
        handwheel_rad=snapshot["rack"] / rack_gain,
        yaw_rate_rad_s=snapshot["yaw_rate"],
        lateral_accel_m_s2=c * ay - s * ax,
        sideslip_rad=math.atan2(c * vy - s * vx, c * vx + s * vy),
        roll_rad=roll, steering_effort_nm=snapshot["steering_torque"],
        **{f"{k}_load_n": v for k, v in zip(CORNERS, loads, strict=True)},
        front_transfer_n=turn * (fr - fl), rear_transfer_n=turn * (rr - rl),
        **{f"{k}_travel_m": v
           for k, v in zip(CORNERS, snapshot["travel"], strict=True)},
    )


def _rms(values):
    return math.sqrt(fmean(x * x for x in values))


def _summarize(samples, turn, target):
    series = {name: [s[name] for s in samples] for name in samples[0]}
    require(all(math.isfinite(v) for a in series.values() for v in a),
            "nonfinite skidpad sample")
    mean = {name: fmean(values) for name, values in series.items()}
    rms = {name: _rms(series[name]) for name in (
        "path_error_m", "speed_error_m_s", "steering_effort_nm")}
    peak = {name: max(map(abs, values)) for name, values in series.items()}
    mid = len(samples) // 2
    drift = {name: fmean(series[name][mid:]) - fmean(series[name][:mid])
             for name in ("yaw_rate_rad_s", "speed_error_m_s", "path_error_m")}
    # Control-window checks, in SI, rather than vehicle acceptance criteria.
    settled = (
        peak["path_error_m"] < 1.0 and peak["speed_error_m_s"] < 0.5
        and abs(drift["path_error_m"]) < 0.15
        and abs(drift["speed_error_m_s"]) < 0.15
        and abs(drift["yaw_rate_rad_s"]) < 0.02
        and abs(turn * mean["yaw_rate_rad_s"] - target / RADIUS_M) < 0.04)
    return dict(mean=mean, rms=rms, peak_abs=peak, half_window_drift=drift,
                settled=settled,
                min_load_n={k: min(series[f"{k}_load_n"]) for k in CORNERS})


def run(profile, direction, target_speed):
    """Drive one case and summarize the final 3 s after a 6 s run-up.

    Path error is radius minus target radius; speed error is actual minus
    target horizontal speed. Positive yaw, steering and horizontal lateral
    acceleration point left. Yaw rate is about the chassis z axis and
    handwheel angle is inferred from actual rack displacement. Sideslip is
    velocity heading minus body yaw. Roll follows native RPY. Load transfer
    is outer minus inner load, per axle. Travel uses the native convention.
    """
    require(profile in PROFILES, "unknown skidpad profile")
    require(direction in _DIRECTIONS, "choose left or right")
    require(target_speed in SPEEDS_M_S, "choose a skidpad target speed")
    turn = _DIRECTIONS[direction]
    # Approximate synchronous crank speed in second gear at the rolling start.
    setup = Setup(profile=profile, road="flat", speed=target_speed,
                  rpm=275.0 * target_speed)
    runner = build(setup)
    snapshot = runner.snapshot()
    x, y = snapshot["position"][:2]
    yaw = snapshot["rpy"][2]
    center = (x - turn * RADIUS_M * math.sin(yaw),
              y + turn * RADIUS_M * math.cos(yaw))

    integral = 0.0
    samples = []
    check_clock(snapshot, 0, setup)
    check_contact(snapshot, setup)
    for i in range(_WARMUP + _SAMPLES):
        error = target_speed - _speed(snapshot)
        integral = _clamp(integral + 0.32 * error * _CONTROL_S, -0.35, 0.45)
        command = _command(snapshot, center, turn, error, integral)
        snapshot = runner.step(**command, frames=_FRAMES)
        check_clock(snapshot, (i + 1) * _FRAMES, setup)
        check_contact(snapshot, setup)
        if i >= _WARMUP:
            _, path_error = _geometry(snapshot, center)
            samples.append(_sample(snapshot, path_error,
                                   _speed(snapshot) - target_speed,
                                   turn, setup.rack_gain))

    return dict(profile=profile, direction=direction,
                target_speed_m_s=float(target_speed), radius_m=RADIUS_M,
                target_lateral_accel_m_s2=target_speed**2 / RADIUS_M,
                first_sample_s=(_WARMUP + 1) * _CONTROL_S,
                last_sample_s=(_WARMUP + _SAMPLES) * _CONTROL_S,
                samples=len(samples),
                **_summarize(samples, turn, target_speed))


def _pair(task):
    profile, direction = task
    turn = _DIRECTIONS[direction]
    low, high = cases = [run(profile, direction, v) for v in SPEEDS_M_S]
    a0, a1 = (turn * c["mean"]["lateral_accel_m_s2"] for c in cases)
    gradient = None
    if low["settled"] and high["settled"] and a1 > a0 > 0:
        steer0, steer1 = (c["mean"]["handwheel_rad"] for c in cases)
        steer_delta = steer1 - steer0
        gradient = turn * steer_delta / (a1 - a0)
    return dict(profile=profile, direction=direction, cases=cases,
                handwheel_gradient_rad_per_m_s2=gradient)


def audit(jobs=1):
    """Return both loads and directions for each profile in a stable order.

    The gradient uses turn-positive mean handwheel and lateral acceleration;
    it is null if the two runs do not give an ordered, settled comparison.
    """
    require(type(jobs) is int and 1 <= jobs <= 16,
            "jobs must be an integer in [1,16]")
    tasks = [(p, d) for p in PROFILES for d in _DIRECTIONS]
    if jobs == 1:
        pairs = list(map(_pair, tasks))
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            pairs = list(pool.map(_pair, tasks))
    return dict(ok=all(p["handwheel_gradient_rad_per_m_s2"] is not None
                       for p in pairs), pairs=pairs)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
