# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Tuning: the setup of a corner, the parts a race engineer changes at the
track, and the numbers that say what a change does.

A setup is a dict in the units of a setup sheet:

* ``spring_rate`` (N/mm): the coil spring.
* ``ride_height`` (mm, + raises the corner): the body length of a
  full-length adjustable coilover.  The spring then holds the corner at
  the static wheel travel -ride_height, so the geometry at ride height
  (camber, roll center, motion ratio) moves along the K&C curves; the
  damper moves with it, so the stroke to the droop stop stays.
* ``bump_stop_gap`` (mm): the travel from static to the bump stop.
* ``damper_bump`` and ``damper_rebound`` (N.s/mm at the damper shaft, the
  low-speed slopes of the force-velocity curve): each scales its side of
  the curve.  A damper with a measured click map (``click_map``) takes
  ``bump_clicks`` and ``rebound_clicks`` instead: clicks are defined only
  by the dyno curves of that damper.
* ``arb_rate`` (N m/deg): the anti-roll bar torsion rate, when the corner
  has a bar.
* ``tire_rate`` (N/mm): the assumed vertical stiffness of the tire.

:func:`readouts` gives the engineering numbers at the static travel: the
motion ratio, the wheel rate, the ride rate (the wheel rate in series with
the tire), the ride frequency of Milliken & Milliken (RCVD, 1995, Ch. 16),
f = sqrt(K_ride / m_s) / (2 pi), the damped ride and wheel hop modes of
the linear corner, the bump and rebound damping ratios
c MR^2 / (2 sqrt(K_ride m_s)), the static
alignment and roll center, and the travel left to the stops.
"""

import copy
import json
import math

import numpy as np

from . import axle
from . import kc
from . import model as model_mod
from . import ride

__all__ = [  # noqa: F822
    'FIELDS',
    'apply',
    'baseline',
    'click_range',
    'load',
    'readouts',
    'save',
]

#: The setup fields: key, label, unit.
FIELDS = (
    ('spring_rate', "spring rate", "N/mm"),
    ('ride_height', "ride height", "mm"),
    ('bump_stop_gap', "bump stop gap", "mm"),
    ('bump_clicks', "damper bump", "clicks"),
    ('rebound_clicks', "damper rebound", "clicks"),
    ('damper_bump', "damper bump", "N.s/mm"),
    ('damper_rebound', "damper rebound", "N.s/mm"),
    ('arb_rate', "anti-roll bar", "N m/deg"),
    ('tire_rate', "tire rate", "N/mm"),
)


def _adjustable(model):
    spec = model.damper_spec
    return spec is not None and "click_map" == spec.get("kind")


def baseline(model):
    """The setup a corner model is written with.

    :return: setup dict; only the fields the model has
    """
    out = {'spring_rate': model.spring_k * 1e-3,
           'ride_height': -model.static_travel / model_mod.MM,
           'tire_rate': model.tire_k * 1e-3}
    if model.stops is not None:
        out['bump_stop_gap'] = (model.stops["bump_travel"]
                                - model.static_travel) / model_mod.MM
    clicks = click_range(model)
    if clicks is not None:
        for key in ('bump_clicks', 'rebound_clicks'):
            out[key] = float(model.damper_spec.get(key, clicks[0]))
    elif model.damper_curve is not None:
        bump, rebound = model_mod.low_speed_slopes(model.damper_curve)
        out['damper_bump'] = bump * 1e-3
        out['damper_rebound'] = rebound * 1e-3
    else:
        out['damper_bump'] = out['damper_rebound'] = model.spring_c * 1e-3
    if model.arb is not None:
        out['arb_rate'] = model.arb["k"] * math.pi / 180.0
    return out


def click_range(model):
    """The measured clicks ``(first, last)`` of a click map damper, or
    None without clicks."""
    if not _adjustable(model):
        return None
    clicks = sorted(int(k) for k in model.damper_spec["curves"])
    return clicks[0], clicks[-1]


def _damper_scale(old, new, side):
    if new == old:
        return 1.0
    if old == 0.0:
        raise ValueError(f"cannot scale a zero low-speed {side} slope")
    return new / old


def apply(model, setup):
    """A copy of ``model`` with ``setup`` applied.

    :param setup: setup dict; missing fields keep the model values
    :raises ValueError: for a field the model does not have or a value out
        of range
    """
    base = baseline(model)
    unknown = set(setup) - set(base)
    if unknown:
        raise ValueError(f"model '{model.name}' has no setup field "
                         f"{', '.join(sorted(unknown))}")
    v = dict(base, **setup)
    for key, value in v.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{key} must be finite")
    m = copy.deepcopy(model)
    if v['spring_rate'] <= 0.0 or v['tire_rate'] <= 0.0:
        raise ValueError("the spring and tire rates must be positive")
    m.spring_k = float(v['spring_rate']) * 1e3
    m.tire_k = float(v['tire_rate']) * 1e3
    m.static_travel = -float(v['ride_height']) * model_mod.MM
    if m.stops is not None:
        # A full-length adjustable coilover: the ride height moves the
        # damper with the corner, so the stroke to the droop stop stays;
        # the bump stop gap is its own setting.
        gap = float(v['bump_stop_gap']) * model_mod.MM
        if gap <= 0.0:
            raise ValueError("the bump stop gap must be positive")
        shift = m.static_travel - model.static_travel
        m.stops = dict(m.stops, bump_travel=m.static_travel + gap,
                       droop_travel=m.stops["droop_travel"] + shift)
    if _adjustable(m):
        spec = dict(m.damper_spec, bump_clicks=v['bump_clicks'],
                    rebound_clicks=v['rebound_clicks'])
        m.damper_spec = spec
        m.damper_curve = model_mod.damper_table(spec)
    else:
        bump, rebound = float(v['damper_bump']), float(v['damper_rebound'])
        if bump < 0.0 or rebound < 0.0:
            raise ValueError("the damper slopes must not be negative")
        if m.damper_curve is None:
            if bump == rebound:
                m.spring_c = bump * 1e3
            else:
                m.damper_curve = model_mod.damper_table(
                    {"kind": "asymmetric", "bump": bump, "rebound": rebound})
        else:
            sb = _damper_scale(base['damper_bump'], bump, 'bump')
            sr = _damper_scale(base['damper_rebound'], rebound, 'rebound')
            vel, force = m.damper_curve
            if sb != sr:
                vel, force = model_mod.damper_with_origin(m.damper_curve)
            force = [f * (sb if x < 0.0 else sr)
                     for x, f in zip(vel, force)]
            m.damper_curve = (vel, force)
    if m.damper_curve is not None:
        m.spring_c = 0.5 * sum(model_mod.low_speed_slopes(m.damper_curve))
    if 'arb_rate' in v:
        if v['arb_rate'] < 0.0:
            raise ValueError("the bar rate must not be negative")
        m.arb = dict(m.arb, k=float(v['arb_rate']) * 180.0 / math.pi)
    return m


def _modes(lam):
    """The frequency (Hz) and the damping ratio of each mode of a damped
    linear system from its eigenvalues, in ascending frequency.

    A complex pair is a mode with the frequency abs(lambda) and the ratio
    -Re(lambda) / abs(lambda).  An overdamped mode has two real eigenvalues
    l1, l2 instead: its frequency is sqrt(l1 l2) and its ratio -(l1 + l2) /
    (2 sqrt(l1 l2)), 1 or more.  The real eigenvalues are paired in the
    order of their size; this is the mode of a system with one overdamped
    mode, and an assumption for more.
    """
    lam = np.asarray(lam, dtype='complex128')
    tol = 1e-9 * float(np.max(np.abs(lam)))
    pairs = [(abs(v), -v.real / abs(v)) for v in lam if v.imag > tol]
    real = sorted(-v.real for v in lam if abs(v.imag) <= tol)
    for l1, l2 in zip(real[0::2], real[1::2]):
        omega = math.sqrt(l1 * l2)
        pairs.append((omega, 0.5 * (l1 + l2) / omega))
    pairs.sort()
    return (np.array([p[0] for p in pairs]) / (2.0 * math.pi),
            np.array([p[1] for p in pairs]))


def readouts(mbs, model, sprung_mass, gravity=9.81, axle_roll=True):
    """The engineering numbers of a corner at its static travel.

    :param model: the corner model with its setup applied
    :param sprung_mass: the sprung mass the corner carries (kg)
    :param axle_roll: also the roll stiffness of the axle of two such
        corners, the springs alone and with the bar (N m/deg)
    :return: dict of floats in setup sheet units (mm, N/mm, Hz, deg)
    """
    lin = ride.LinearCorner(mbs, model, sprung_mass, gravity)
    s0 = float(model.static_travel)
    k_w = lin.wheel_rate
    k_t = model.tire_k
    k_ride = k_w * k_t / (k_w + k_t)
    n = lin.M.shape[0]
    first = np.block([[np.zeros((n, n)), np.eye(n)],
                      [-np.linalg.solve(lin.M, lin.K),
                       -np.linalg.solve(lin.M, lin.C)]])
    freq, zeta = _modes(np.linalg.eigvals(first))
    mr = lin.motion_ratio
    curve = model.damper_curve
    if curve is None:
        c_b = c_r = model.spring_c
    else:
        c_b, c_r = model_mod.low_speed_slopes(curve)
    crit = 2.0 * math.sqrt(k_ride * sprung_mass)
    sweep = kc.bump_sweep(mbs, model, [s0])
    deg = 180.0 / math.pi
    out = {
        'static_travel': s0 / model_mod.MM,
        'motion_ratio': mr,
        'wheel_rate': k_w * 1e-3,
        'ride_rate': k_ride * 1e-3,
        'ride_frequency': math.sqrt(k_ride / sprung_mass) / (2 * math.pi),
        'ride_mode': float(freq[0]), 'ride_mode_damping': float(zeta[0]),
        'hop_mode': float(freq[1]), 'hop_mode_damping': float(zeta[1]),
        'damping_ratio_bump': c_b * mr * mr / crit,
        'damping_ratio_rebound': c_r * mr * mr / crit,
        'camber': float(sweep['camber'][0]) * deg,
        'toe': float(sweep['toe'][0]) * deg,
        'roll_center': float(sweep['roll_center'][0]) / model_mod.MM,
        'static_load': lin.static_load,
    }
    if not math.isnan(float(sweep['caster'][0])):
        out['caster'] = float(sweep['caster'][0]) * deg
        out['kpi'] = float(sweep['kpi'][0]) * deg
    if model.stops is not None:
        stops = model.stops
        out['bump_travel_left'] = (stops["bump_travel"] - s0) / model_mod.MM
        out['droop_travel_left'] = (s0 - stops["droop_travel"]) / model_mod.MM
    if axle_roll:
        travels = [-2e-3, 0.0, 2e-3]
        springs = axle.roll_sweep(mbs, model, travels, False, offset=s0)
        out['roll_stiffness_springs'] = \
            float(springs['roll_stiffness'][1]) * math.pi / 180.0
        if model.arb is not None:
            both = axle.roll_sweep(mbs, model, travels, True, offset=s0)
            out['roll_stiffness'] = \
                float(both['roll_stiffness'][1]) * math.pi / 180.0
        else:
            out['roll_stiffness'] = out['roll_stiffness_springs']
    return out


#: The readouts in the order of a setup sheet: key, label, unit, format.
READOUTS = (
    ('ride_frequency', "ride frequency (K_ride, m_s)", "Hz", ".2f"),
    ('ride_mode', "ride mode (damped, engine)", "Hz", ".2f"),
    ('ride_mode_damping', "ride mode damping", "", ".2f"),
    ('damping_ratio_bump', "damping ratio, bump", "", ".2f"),
    ('damping_ratio_rebound', "damping ratio, rebound", "", ".2f"),
    ('hop_mode', "wheel hop mode", "Hz", ".1f"),
    ('hop_mode_damping', "wheel hop damping", "", ".2f"),
    ('motion_ratio', "motion ratio (spring / wheel)", "", ".3f"),
    ('wheel_rate', "wheel rate", "N/mm", ".1f"),
    ('ride_rate', "ride rate (with the tire)", "N/mm", ".1f"),
    ('static_travel', "static travel from design (+ bump)", "mm", ".1f"),
    ('camber', "static camber", "deg", "+.3f"),
    ('toe', "static toe (+ in)", "deg", "+.3f"),
    ('caster', "static caster", "deg", ".2f"),
    ('kpi', "static KPI", "deg", ".2f"),
    ('roll_center', "roll center height", "mm", ".1f"),
    ('roll_stiffness_springs', "axle roll stiffness, springs", "N m/deg",
     ".0f"),
    ('roll_stiffness', "axle roll stiffness, springs and bar", "N m/deg",
     ".0f"),
    ('bump_travel_left', "travel to the bump stop", "mm", ".1f"),
    ('droop_travel_left', "travel to the droop stop", "mm", ".1f"),
)


def save(path, setups, note=""):
    """Write ``{name: setup}`` (for example ``{"corner": ...}`` or
    ``{"front": ..., "rear": ...}``) as a setup sheet file."""
    with open(path, 'w') as fobj:
        json.dump({"setup_sheet": 1, "note": note, "setups": setups}, fobj,
                  indent=2)
        fobj.write("\n")


def load(path):
    """Read a setup sheet file written by :func:`save`.

    :return: ``{name: setup}``
    :raises ValueError: when the file is not a setup sheet
    """
    with open(path) as fobj:
        data = json.load(fobj)
    if not isinstance(data, dict) or "setups" not in data:
        raise ValueError(f"{path}: not a setup sheet")
    return data["setups"]

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
