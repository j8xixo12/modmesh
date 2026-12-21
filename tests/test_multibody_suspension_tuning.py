# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The setup of a corner (``suspension.tuning``), the coilover library
models, the anti-roll bar on a direct-acting corner, and the handling
diagram of the full vehicle.

* The damped ride and wheel hop readouts match the linear corner modes.
  The static travel of the quarter car matches the ride height setting.
* The coilover models keep the validated geometry of their parents
  (``macpherson_front``: Yang 2019 against ADAMS; ``five_link_rear``:
  Grzyb & Kowalski 2001).
* A click damper is its measured curves: a measured click gives its dyno
  curve, a click between two interpolates them, a click outside the map
  is an error; the old soft/firm interpolation is refused.
* The bar roll stiffness of the axle rig equals k (d theta / d phi)^2 by
  virtual work, theta the bar twist and phi the roll.
"""

import copy
import math

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import axle, kc, ride, tuning, vehicle
from solvcon.multibody.suspension import metrics as mt
from solvcon.multibody.suspension import model as model_mod

DEG = 180.0 / math.pi
COILOVERS = {"macpherson_coilover": "macpherson_front",
             "five_link_coilover": "five_link_rear"}


def _mass(model):
    return model.raw.get("vehicle", {}).get("corner_mass") or 200.0


def test_baseline_and_bad_setups():
    model = model_mod.CornerModel.load("macpherson_coilover")
    base = tuning.baseline(model)
    assert base == {"spring_rate": 60.0, "ride_height": 0.0,
                    "tire_rate": 230.0, "bump_stop_gap": 50.0,
                    "damper_bump": pytest.approx(2.25),
                    "damper_rebound": pytest.approx(5.7),
                    "arb_rate": pytest.approx(1100.0 / DEG)}
    same = tuning.apply(model, base)
    assert same.spring_k == model.spring_k
    assert same.damper_curve == model.damper_curve
    for bad in ({"camber_plate": 1.0}, {"bump_clicks": 33},
                {"spring_rate": 0.0}, {"bump_stop_gap": -5.0},
                {"damper_rebound": np.nan}, {"tire_rate": np.inf},
                {"ride_height": -np.inf}):
        with pytest.raises(ValueError):
            tuning.apply(model, bad)
    # A model without clicks takes the damper slopes.
    plain = model_mod.CornerModel.load("macpherson_front")
    assert "bump_clicks" not in tuning.baseline(plain)
    asym = tuning.apply(plain, {"damper_bump": 2.0, "damper_rebound": 5.0})
    assert asym.spring_c == pytest.approx(3.5e3)


CLICK_MAP = {
    "kind": "click_map",
    "velocity": [-200.0, -100.0, 0.0, 100.0, 200.0],
    "curves": {"0": [-200.0, -120.0, 0.0, 240.0, 330.0],
               "10": [-300.0, -200.0, 0.0, 500.0, 680.0],
               "20": [-420.0, -300.0, 0.0, 800.0, 1050.0]},
    "bump_clicks": 10, "rebound_clicks": 10,
}


def _with_damper(spec):
    raw = copy.deepcopy(model_mod.CornerModel.load("macpherson_coilover").raw)
    raw["spring"]["damper"] = spec
    return model_mod.CornerModel(raw)


@pytest.mark.parametrize('spec', [
    {'kind': 'table', 'velocity': [-200, -100, 0, 100, np.inf],
     'force': [-150, -100, 0, 100, 150]},
    {'kind': 'table', 'velocity': [-200, -100, 0, 100, 200],
     'force': [-150, -100, 0, 100, np.nan]},
    {'kind': 'click_map', 'velocity': [-100, 0, np.nan],
     'curves': {'1': [-100, 0, 100]}},
    {'kind': 'click_map', 'velocity': [-100, 0, 100],
     'curves': {'1': [-100, 0, 100], '2': [-200, 0, np.inf]}},
    {'kind': 'asymmetric', 'bump': [1, np.inf], 'rebound': 1},
])
def test_damper_rejects_nonfinite_curve_data(spec):
    with pytest.raises(ValueError, match='finite'):
        model_mod.damper_table(spec)


def test_click_damper_is_its_measured_curves():
    model = _with_damper(CLICK_MAP)
    base = tuning.baseline(model)
    assert (base["bump_clicks"], base["rebound_clicks"]) == (10, 10)
    assert "damper_bump" not in base
    assert tuning.click_range(model) == (0, 20)
    spec = dict(CLICK_MAP, bump_clicks=20, rebound_clicks=0)
    _, forces = model_mod.damper_table(spec)
    assert forces == [-420.0, -300.0, 0.0, 240.0, 330.0]
    # Between two measured clicks: their interpolation.
    firm = tuning.apply(model, {"rebound_clicks": 15})
    assert firm.damper_curve[1][3] == pytest.approx(0.5 * (500 + 800))
    with pytest.raises(ValueError):
        tuning.apply(model, {"rebound_clicks": 21})
    ratios = [tuning.readouts(multibody, tuning.apply(
        model, {"rebound_clicks": c}), 400.0,
        axle_roll=False)["damping_ratio_rebound"] for c in (0, 10, 20)]
    assert all(b > a for a, b in zip(ratios[:-1], ratios[1:]))
    # The assumed soft/firm interpolation is gone.
    with pytest.raises(ValueError, match="click_map"):
        model_mod.damper_table({"kind": "adjustable", "clicks": 32})


def test_unspecified_clicks_start_at_the_first_measured_curve():
    curves = CLICK_MAP['curves']
    spec = {'kind': 'click_map', 'velocity': CLICK_MAP['velocity'],
            'curves': {k: curves[k] for k in ('10', '20')}}
    model = _with_damper(spec)
    setup = tuning.baseline(model)
    assert (setup['bump_clicks'], setup['rebound_clicks']) == (10, 10)
    assert tuning.apply(model, setup).damper_curve == model.damper_curve


def test_tire_change_preserves_damping_above_a_flat_low_speed_region():
    model = _with_damper({'kind': 'asymmetric', 'bump': [0., 3.],
                          'rebound': [1., 2.]})
    changed = tuning.apply(model, {'tire_rate': 210.})
    assert changed.tire_k == 210.e3
    assert changed.damper_curve == model.damper_curve
    with pytest.raises(ValueError, match="zero.*bump"):
        tuning.apply(model, {'damper_bump': 1.2})


def test_independent_slopes_on_an_initially_undamped_linear_spring():
    model = model_mod.CornerModel.load("macpherson_front")
    model.spring_c = 0.
    changed = tuning.apply(model, {'damper_bump': 1.2, 'damper_rebound': 2.})
    setup = tuning.baseline(changed)
    assert setup['damper_bump'] == pytest.approx(1.2)
    assert setup['damper_rebound'] == pytest.approx(2.)


def test_rebound_change_keeps_bump_and_rest_force_without_a_zero_sample():
    model = _with_damper({'kind': 'table', 'velocity': [-100., 100.],
                          'force': [-200., 200.]})
    changed = tuning.apply(model, {'damper_rebound': 4.})
    setup = tuning.baseline(changed)
    assert setup['damper_bump'] == pytest.approx(2.)
    assert setup['damper_rebound'] == pytest.approx(4.)
    force = model_mod.damper_force(changed.damper_curve, [-.05, 0., .05])
    np.testing.assert_allclose(force, [-100., 0., 200.])
    assert tuning.apply(model, setup).damper_curve == changed.damper_curve
    assert model.damper_curve == ([-.1, .1], [-200., 200.])


def test_mixed_clicks_keep_zero_force_between_measured_speeds():
    model = _with_damper({'kind': 'click_map', 'velocity': [-100., 100.],
                          'curves': {'1': [-200., 200.], '3': [-400., 400.]}})
    changed = tuning.apply(model, {'bump_clicks': 2.5})
    force = model_mod.damper_force(changed.damper_curve, [-.05, 0., .05])
    np.testing.assert_allclose(force, [-175., 0., 100.])


def test_mixed_clicks_need_a_common_rest_force():
    model = _with_damper({'kind': 'click_map', 'velocity': [-100., 100.],
                          'curves': {'1': [-200., 200.], '3': [-400., 500.]}})
    for key in ('bump_clicks', 'rebound_clicks'):
        with pytest.raises(ValueError, match='zero force at rest'):
            tuning.apply(model, {key: 3.})


@pytest.mark.parametrize('click, forces', [
    (1., [-200., 50., 200.]),
    (2., [-300., 35., 300.]),
])
def test_equal_clicks_keep_measured_rest_force(click, forces):
    model = _with_damper({'kind': 'click_map', 'velocity': [-100., 0., 100.],
                          'curves': {'1': [-200., 50., 200.],
                                     '3': [-400., 20., 400.]},
                          'bump_clicks': click, 'rebound_clicks': click})
    assert model.damper_curve == ([-.1, 0., .1], forces)
    changed = tuning.apply(model, {'tire_rate': 200.})
    assert changed.damper_curve == model.damper_curve
    with pytest.raises(ValueError, match='zero force at rest'):
        tuning.apply(model, {'bump_clicks': 3.})


@pytest.mark.parametrize('velocity, force', [
    ([-100., 100.], [-200., 400.]),
    ([-100., 0., 100.], [-150., 50., 250.]),
    ([0., 100.], [0., 200.]),
])
def test_unsupported_damper_split_still_allows_tire_changes(velocity, force):
    model = _with_damper({'kind': 'table', 'velocity': velocity,
                          'force': force})
    changed = tuning.apply(model, {'tire_rate': 200.})
    assert changed.damper_curve == model.damper_curve
    with pytest.raises(ValueError, match="independent"):
        tuning.apply(model, {'damper_rebound': 4.})


def test_fractional_clicks_reproduce_the_vehicle_curve():
    model = _with_damper(dict(CLICK_MAP, bump_clicks=2.5, rebound_clicks=9.5))
    setup = tuning.baseline(model)
    assert (setup['bump_clicks'], setup['rebound_clicks']) == (2.5, 9.5)
    assert tuning.apply(model, setup).damper_curve == model.damper_curve


@pytest.mark.parametrize("stem, setup", [
    ("macpherson_coilover", {}),
    ("macpherson_coilover", {"ride_height": -20.0, "spring_rate": 80.0}),
    ("macpherson_coilover", {"ride_height": 15.0, "damper_bump": 4.0,
                             "damper_rebound": 2.0}),
    ("five_link_coilover", {"ride_height": -25.0, "damper_rebound": 7.25}),
])
def test_readouts_equal_the_engine_at_ride_height(stem, setup):
    model = tuning.apply(model_mod.CornerModel.load(stem), setup)
    mass = _mass(model)
    out = tuning.readouts(multibody, model, mass, axle_roll=False)
    s, h = vehicle.quarter_car(multibody, model, mass)
    assert s.find_equilibrium(tol=1e-10)["converged"]
    pos = np.asarray(s.get_body_positions())
    travel = pos[h["corner"].nums["upright"]][2] - pos[vehicle.CHASSIS][2] \
        - model.hp["wheel_center"][2]
    assert travel * 1e3 == pytest.approx(-setup.get("ride_height", 0.0),
                                         abs=1e-6)
    modes = ride.LinearCorner(multibody, model, mass).modes()
    np.testing.assert_allclose([out["ride_mode"], out["hop_mode"]],
                               [m[0] for m in modes], rtol=1e-3)
    np.testing.assert_allclose(
        [out["ride_mode_damping"], out["hop_mode_damping"]],
        [m[1] for m in modes], rtol=1e-3)
    # The static alignment is the K&C curve at the static travel.
    sweep = kc.bump_sweep(multibody, model, [travel])
    assert out["camber"] == pytest.approx(sweep["camber"][0] * DEG,
                                          abs=1e-9)
    # Milliken's ride frequency (undamped, the corner bodies left out) is
    # near the linear corner ride mode.
    assert out["ride_frequency"] == pytest.approx(out["ride_mode"],
                                                  rel=0.06)


def test_modes_of_an_overdamped_system():
    # One mass on a spring and a damper: m x'' + c x' + k x = 0 with the
    # natural frequency 2 Hz.  The frequency and the damping ratio come
    # back for a ratio below and above 1, where the eigenvalues are real.
    omega = 2.0 * math.pi * 2.0
    for ratio in (0.3, 1.5, 4.0):
        lam = np.roots([1.0, 2.0 * ratio * omega, omega ** 2])
        freq, zeta = tuning._modes(lam)
        assert freq == pytest.approx([2.0], rel=1e-9), ratio
        assert zeta == pytest.approx([ratio], rel=1e-9), ratio
    # Two modes, the fast one overdamped: both are there, in ascending
    # frequency.
    lam = np.concatenate([np.roots([1.0, 2.0 * 0.3 * omega, omega ** 2]),
                          np.roots([1.0, 2.0 * 1.5 * 5.0 * omega,
                                    (5.0 * omega) ** 2])])
    freq, zeta = tuning._modes(lam)
    assert freq == pytest.approx([2.0, 10.0], rel=1e-9)
    assert zeta == pytest.approx([0.3, 1.5], rel=1e-9)


def test_lowering_moves_the_geometry():
    # Lowering a MacPherson corner drops its roll center fast and adds
    # negative camber, the known side effect of lowering springs.
    model = model_mod.CornerModel.load("macpherson_coilover")
    base = tuning.readouts(multibody, model, 400.0, axle_roll=False)
    low = tuning.readouts(multibody, tuning.apply(
        model, {"ride_height": -30.0}), 400.0, axle_roll=False)
    assert low["roll_center"] < base["roll_center"] - 30.0
    assert low["camber"] < base["camber"]
    assert low["static_travel"] == pytest.approx(30.0)


@pytest.mark.parametrize("stem", sorted(COILOVERS))
def test_coilover_models_keep_the_validated_geometry(stem):
    travels = list(np.linspace(-0.06, 0.06, 13))
    got = kc.bump_sweep(multibody, model_mod.CornerModel.load(stem), travels)
    other = model_mod.CornerModel.load(COILOVERS[stem])
    ref = kc.bump_sweep(multibody, other, travels)
    for key in ("camber", "toe", "roll_center", "motion_ratio"):
        np.testing.assert_allclose(got[key], ref[key], atol=1e-12)


@pytest.mark.parametrize("stem", sorted(COILOVERS))
def test_bar_roll_stiffness_by_virtual_work(stem):
    model = model_mod.CornerModel.load(stem)
    h = 2e-3
    with_bar = axle.roll_sweep(multibody, model, [-h, 0.0, h], True)
    bare = axle.roll_sweep(multibody, model, [-h, 0.0, h], False)
    raw = with_bar["raw"]
    nums = with_bar["axle"]["arb_nums"]
    axis = model.arb["axis"] / np.linalg.norm(model.arb["axis"])

    def twist(k):
        # The relative rotation of the two half-bars about the bar axis.
        r = mt.rot(raw["quaternions"][k, nums[0]]).T \
            @ mt.rot(raw["quaternions"][k, nums[1]])
        vec = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0],
                              r[1, 0] - r[0, 1]])
        return float(vec @ axis)

    rate = (twist(2) - twist(0)) / (with_bar["roll"][2]
                                    - with_bar["roll"][0])
    expect = model.arb["k"] * rate * rate
    got = with_bar["roll_stiffness"][1] - bare["roll_stiffness"][1]
    assert got == pytest.approx(expect, rel=1e-3)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
