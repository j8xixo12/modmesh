"""Frozen-motion single-wheel relaxation audit, not a chassis simulation."""

import math

from .vehicle import Setup, probe, tire_spec


def _motion(spec, vx, vy, spin_ratio):
    z = spec["radius"] - 2050.0 / spec["stiffness"]
    base = dict(center=(0, 0, z), velocity=(vx, vy, 0), road="flat")
    radius = probe(spec, **base)["radius"]
    return dict(base, omega=spin_ratio / radius)


def _rk4(spec, motion, state, dt):
    factors = []

    def rate(s):
        out = probe(spec, slip=s, **motion)
        factors.append(dt * out["relaxation_rate"])
        return out["rate"]

    def plus(s, k, scale):
        return tuple(a + scale * b for a, b in zip(s, k))

    k1 = rate(state)
    k2 = rate(plus(state, k1, dt / 2))
    k3 = rate(plus(state, k2, dt / 2))
    k4 = rate(plus(state, k3, dt))
    end = tuple(a + dt * (b + 2 * c + 2 * d + e) / 6
                for a, b, c, d, e in zip(state, k1, k2, k3, k4))
    return end, max(factors)


def _refined(spec, motion, state, dt, steps):
    accepted = 0
    rejected = 0
    maximum = 0.0
    for _ in range(steps):
        pending = [dt]
        while pending:
            h = pending.pop()
            end, factor = _rk4(spec, motion, state, h)
            if factor > 0.75:
                rejected += 1
                pending.extend((h / 2, h / 2))
            else:
                state = end
                accepted += 1
                maximum = max(maximum, factor)
    return dict(state=list(state), accepted_steps=accepted,
                rejected_steps=rejected, max_accepted_factor=maximum)


def _amplification(factor):
    return (1 - factor + factor**2 / 2 - factor**3 / 6
            + factor**4 / 24)


def _case(spec, name, vx, vy, spin_speed, high_speed):
    motion = _motion(spec, vx, vy, spin_speed)
    state = (0.0, 0.0)
    out = probe(spec, slip=state, **motion)
    steps = []
    for dt in (0.001, 0.0015, 0.003):
        factor = out["relaxation_rate"] * dt
        row = dict(dt_s=dt, frozen_factor=factor,
                   frozen_rk4_amplification=_amplification(factor))
        if high_speed:
            transport = max(abs(out["vx"]), 0.5 * math.hypot(
                out["sx"], out["sy"]))
            exact = [-s / transport * (1 - math.exp(-transport * dt / length))
                     for s, length in zip(
                         (out["sx"], out["sy"]),
                         (spec["length_x"], spec["length_y"]))]
            numerical, _ = _rk4(spec, motion, state, dt)
            row.update(exact_state=exact, rk4_state=list(numerical))
        steps.append(row)
    return dict(name=name, vx_m_s=out["vx"], sx_m_s=out["sx"],
                sy_m_s=out["sy"], omega_rad_s=motion["omega"],
                fz_n=out["fz"], active_stations=out["active"],
                initial_state=list(state),
                initial_rate_per_s=list(out["rate"]),
                frozen_relaxation_rate_per_s=out["relaxation_rate"],
                steps=steps)


def audit():
    """Return finite, SI-labeled native-probe and analytical comparisons."""
    laws = {}
    for name, magic in (("brush", False), ("mf", True)):
        stations = {}
        for count in (1, 9):
            spec = tire_spec(Setup(magic_formula=magic, stations=count,
                                   camber=0, trail=0))
            cases = []
            for speed in (100, 160, 200):
                v = speed / 3.6
                motions = (("locked_braking", 0, 0),
                           ("combined", 0.1 * v, 0.7 * v),
                           ("rolling", 0, v))
                for label, vy, spin in motions:
                    case = _case(spec, label, v, vy, spin, True)
                    case["speed_km_h"] = speed
                    cases.append(case)
            cases.append(_case(spec, "low_vx_sideslip", 0.2, 10, 0, False))
            cases.append(_case(spec, "standstill_spin", 0, 0, 20, False))
            v = 200 / 3.6
            motion = _motion(spec, v, 0, 600)
            dt, steps = 0.003, 20
            initial = (0.0, 0.0)
            out = probe(spec, slip=initial, **motion)
            factor = out["relaxation_rate"] * dt
            amp = _amplification(factor)
            transport = max(abs(out["vx"]), 0.5 * math.hypot(
                out["sx"], out["sy"]))
            reference = -out["sx"] / transport * (1 - math.exp(
                -transport * dt * steps / spec["length_x"]))
            stress = _refined(spec, motion, initial, dt, steps)
            stress.update(dt_s=dt, duration_s=dt * steps,
                          spin_surface_speed_m_s=600,
                          exact_x=reference, old_rk4_amplification=amp,
                          old_error_growth_factor=amp**steps)
            stations[str(count)] = dict(cases=cases, stress=stress)
        laws[name] = stations
    return dict(
        scope="Frozen single-wheel equations with native probe; not chassis.",
        assumptions=("Flat road, fixed wheel motion, zero camber and trail; "
                     "high-speed exact solution assumes constant transport."),
        laws=laws)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
