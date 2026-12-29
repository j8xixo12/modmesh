# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Synthetic prescribed-height station experiment, in SI units.

This algebraic test is not the whole-car contact law or a game model.
"""

import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class Parameters:
    radius: float
    stiffness: float
    damping: float
    rim_radius: float
    rim_stiffness: float = 400000.0
    velocity_scale: float = 20.0
    mode2_load: float = None
    mode2_shape: float = None
    mode2_speed: float = None
    mode2_reduction: float = None

    def __post_init__(self):
        values = (self.radius, self.stiffness, self.damping, self.rim_radius,
                  self.rim_stiffness, self.velocity_scale)
        if not all(math.isfinite(x) for x in values):
            raise ValueError('parameters must be finite')
        if (self.radius <= self.rim_radius or self.rim_radius < 0
                or self.stiffness <= 0 or self.damping < 0
                or self.rim_stiffness < 0 or self.velocity_scale <= 0):
            raise ValueError('invalid tire parameters')


def stations(deflections, previous, dt, p, radii=None, mode=0):
    """Evaluate three stations, including the strict raw-sum threshold."""
    if len(deflections) != 3 or len(previous) != 3:
        raise ValueError('three stations required')
    radii = (p.radius,) * 3 if radii is None else radii
    if len(radii) != 3 or dt <= 0 or not math.isfinite(dt):
        raise ValueError('invalid radii or timestep')
    if not all(math.isfinite(x) for x in (*deflections, *previous, *radii)):
        raise ValueError('station inputs must be finite')
    if mode not in (0, 2):
        raise ValueError('supported damping modes are 0 and 2')
    if mode == 2:
        inputs = (p.mode2_load, p.mode2_shape, p.mode2_speed,
                  p.mode2_reduction)
        if (any(x is None or not math.isfinite(x) for x in inputs)
                or p.mode2_load <= 0 or p.mode2_speed <= 0):
            raise ValueError('mode 2 requires finite inputs and positive '
                             'load and speed')
    ds = [min(max(d, 0.0), p.radius - p.rim_radius)
          for d in deflections]
    previous = [min(max(d, 0.0), p.radius - p.rim_radius)
                for d in previous]
    forces, rims = [], []
    x = p.damping * dt / p.velocity_scale
    factor = p.damping * (1 + x) / (1 + x + x * x)
    for i, (d, old, radius) in enumerate(zip(ds, previous, radii)):
        rim = p.rim_stiffness * max(0.0, p.rim_radius - radius + d)
        spring = p.stiffness * d + rim
        velocity = (d - old) / dt
        damp = factor * velocity
        if mode == 2:
            damp = 0.0
            if i == 1:
                a = p.mode2_load / p.stiffness
                z = min(max(d, 0.0), 5 * a) / a
                reduction = 1.0
                if abs(velocity) > p.mode2_speed:
                    u = (p.mode2_reduction
                         * (abs(velocity) - p.mode2_speed) / p.mode2_speed)
                    reduction = max(0.1, 1 - min(max(u, 0.0), 1.0))
                c = p.damping * (0.5 + p.mode2_shape * z * z) * reduction
                x = c * dt / p.velocity_scale
                damp = 3 * c * velocity * (1 + x) / (1 + x + x * x)
        force = max(0.0, spring + damp)
        if not math.isfinite(force) or not math.isfinite(damp):
            raise ValueError('station force is not finite')
        forces.append(force)
        rims.append(rim / spring * force if spring > 0 else 0.0)
    total = sum(forces)
    divisor = 3 if total > 10.0 else 1
    load, rim_load = total / divisor, sum(rims) / divisor
    compression = max(0.0, (load - rim_load) / p.stiffness)
    if compression == 0:
        load = 0.0
    return dict(deflections=ds, forces=forces, total=total, load=load,
                rim_load=rim_load, compression=compression,
                radius_loaded=p.radius - compression,
                reff=p.radius - min(compression, 0.00436 + 0.09 * compression),
                weighted_compression=sum(d * f for d, f in zip(ds, forces))
                / total if total > 10 else None)


def single(deflection, previous, dt, p):
    """One point with the same spring and damping, without averaging."""
    result = stations([deflection] * 3, [previous] * 3, dt, p)
    force = result['forces'][0]
    d = result['deflections'][0]
    rim = p.rim_stiffness * max(0.0, p.rim_radius - p.radius + d)
    spring = p.stiffness * d + rim
    rim_load = rim / spring * force if spring > 0 else 0.0
    compression = max(0.0, (force - rim_load) / p.stiffness)
    return dict(load=force if compression > 0 else 0.0, deflection=d,
                rim_load=rim_load, compression=compression,
                radius_loaded=p.radius - compression,
                reff=p.radius - min(compression, 0.00436 + 0.09 * compression))


def history(p, height, speed, dt, outer=False, mode=0,
            outer_radius_reduction=0.0):
    """Cross a synthetic 1.2 m raised cosine at constant prescribed height."""
    if not all(math.isfinite(x) for x in
               (height, speed, dt, outer_radius_reduction)):
        raise ValueError('inputs must be finite')
    if height < 0 or speed <= 0 or dt <= 0:
        raise ValueError('invalid height, speed or timestep')
    if not 0 <= outer_radius_reduction <= p.radius - p.rim_radius:
        raise ValueError('invalid outer station radius reduction')
    radii = (p.radius - outer_radius_reduction, p.radius, p.radius)
    duration = 1.2 / speed
    count = math.ceil(1.5 * duration / dt)
    if count > 20000:
        raise ValueError('timestep too small for this speed')
    baseline = min(0.012, p.radius - p.rim_radius)
    old = 0.0
    records = []
    for i in range(count + 1):
        time = i * dt
        phase = (time - 0.25 * duration) / duration
        bump = height * (1 - math.cos(2 * math.pi * phase)) / 2 \
            if 0 < phase < 1 else 0.0
        ds = [baseline + bump, baseline, baseline] if outer \
            else [baseline + bump] * 3
        previous = [baseline + old, baseline, baseline] if outer \
            else [baseline + old] * 3
        records.append((time, stations(ds, previous, dt, p, radii=radii,
                                       mode=mode),
                        single(baseline + bump, baseline + old, dt, p)))
        old = bump
    return records


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
