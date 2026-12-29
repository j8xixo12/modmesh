"""Synthetic single-wheel tire bench, using the native contact model.

Axes are forward x, left y and up z; positive spin is about the left axle.
For forward travel, positive kappa drives and positive slip angle means
velocity toward the left, producing force toward the right. Camber is the
axle's upward angle. Inputs and outputs are SI except dimensionless slips.

The contact API's ``slip`` is a dimensionless carcass state, not metres.
Above 2.5 m/s its derivative is (-s - V * state) / L for each axis,
where s is contact-material slip velocity, L is the relaxation length and
V = max(abs(vx), 0.5 * hypot(sx, sy)). At steady state it is -s / V;
the usual kappa and tan(alpha) coincide only when V equals forward speed.
Below 2.5 m/s the native model blends transport and length with its
low-speed bristle law, and may unload an over-yield state. MF uses the
same states and relaxation, with its force law blended in above rest.
The bench uses forward speeds above that blend and one contact station.
"""

import math

from .vehicle import Setup, probe, tire_spec


def _height(spec, camber, load):
    height = spec["radius"] * math.cos(camber)
    if not spec.get("thermal") and not spec.get("rim"):
        return height - load / spec["stiffness"]
    depth = min(0.01, spec["radius"] * 0.1)
    axis = (0.0, math.cos(camber), math.sin(camber))
    sample = probe(spec, center=(0.0, 0.0, height - depth), axis=axis)
    stiffness = sample["fz"] / depth
    compression = load / stiffness
    threshold = 0.25 * spec["radius"]
    if spec.get("rim") and compression > threshold:
        compression = (load + 400000.0 * threshold) / (stiffness + 400000.0)
    return height - compression


def _point(spec, speed=10.0, kappa=0.0, angle=0.0, camber=0.0,
           load=2050.0, height=None):
    axis = (0.0, math.cos(camber), math.sin(camber))
    if height is None:
        height = _height(spec, camber, load)
    center = (0.0, 0.0, height)
    velocity = (speed, speed * math.tan(angle), 0.0)
    initial = probe(spec, center=center, velocity=velocity, axis=axis)
    omega = speed * (1 + kappa) / initial["radius"]
    motion = dict(center=center, velocity=velocity, axis=axis, omega=omega)
    state = (0.0, 0.0)
    for _ in range(100):
        initial = probe(spec, slip=state, **motion)
        transport = max(abs(initial["vx"]),
                        0.5 * math.hypot(initial["sx"], initial["sy"]))
        next_state = (-initial["sx"] / transport, -initial["sy"] / transport)
        if max(abs(a - b) for a, b in zip(state, next_state)) < 1e-14:
            state = next_state
            break
        state = next_state
    else:
        raise RuntimeError("steady tire state did not converge")
    out = probe(spec, slip=state, **motion)
    result = dict(speed_m_s=speed, kappa=kappa, angle_rad=angle,
                  camber_rad=camber, load_target_n=load, omega_rad_s=omega,
                  state=list(state), sx_m_s=out["sx"], sy_m_s=out["sy"],
                  fx_n=out["fx"], fy_n=out["fy"], fz_n=out["fz"],
                  capacity_n=out["capacity"], rate_s=list(out["rate"]),
                  rolling_radius_m=out["radius"])
    if spec.get("thermal"):
        result.update(tire_kpa=out["tire_kpa"],
                      grip_factor=out["grip_factor"])
    return result


def _transient(spec):
    speed, depth, dt, steps = 10.0, 0.01, 0.0001, 1000
    height = spec["radius"] - depth
    omega = 1.02 * speed / height
    motion = dict(center=(0, 0, height), velocity=(speed, 0, 0), omega=omega)
    state = [0.0, 0.0]
    curve = []
    for i in range(steps + 1):
        out = probe(spec, slip=state, **motion)
        if i % 100 == 0:
            exact = 0.02 * (1 - math.exp(
                -speed * i * dt / spec["length_x"]))
            curve.append(dict(time_s=i * dt, state=state[:], exact_x=exact,
                              fx_n=out["fx"], fy_n=out["fy"]))
        if i < steps:
            state = [s + dt * rate for s, rate in zip(state, out["rate"])]
    return dict(dt_s=dt, points=curve,
                max_error=max(abs(p["state"][0] - p["exact_x"])
                              for p in curve))


def audit():
    """Return reproducible synthetic curves and summaries as JSON-safe data."""
    laws = {}
    for name, magic in (("brush", False), ("mf", True)):
        spec = tire_spec(Setup(magic_formula=magic))
        longitudinal = [_point(spec, kappa=x)
                        for x in (-1, -0.5, -0.2, -0.1, -0.05, 0, 0.05,
                                  0.1, 0.2, 0.5, 1)]
        lateral = [_point(spec, angle=x)
                   for x in (-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2)]
        combined_brake = [_point(spec, angle=0.08, kappa=x)
                          for x in (0, -0.05, -0.1, -0.2, -0.5, -1)]
        combined_steer = [_point(spec, kappa=-0.1, angle=x)
                          for x in (0, 0.025, 0.05, 0.1, 0.2)]
        camber = [_point(spec, camber=x)
                  for x in (-0.08, -0.04, 0, 0.04, 0.08)]
        load = [_point(spec, kappa=0.1, load=x)
                for x in (1000, 2050, 3500, 5000)]
        speed = [_point(spec, kappa=0.1, angle=0.05, speed=x)
                 for x in (5, 10, 20, 40)]
        transient = _transient(spec)
        laws[name] = dict(
            longitudinal=longitudinal, lateral=lateral,
            combined_brake=combined_brake, combined_steer=combined_steer,
            camber=camber, load=load, speed=speed,
            locked=longitudinal[0], transient=transient,
            summary=dict(peak_drive_n=max(p["fx_n"] for p in longitudinal),
                         peak_brake_n=min(p["fx_n"] for p in longitudinal),
                         peak_lateral_n=max(abs(p["fy_n"]) for p in lateral),
                         transient_max_error=transient["max_error"]))
    return dict(source="original synthetic hybrid front tire", laws=laws)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
