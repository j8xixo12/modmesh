# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Prescribed rig forces and the assumed ellipse at the resulting load."""

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import car, replay

pytestmark = pytest.mark.skipif(not multibody.HAS_MULTIBODY,
                                reason="requires multibody")


def test_recorded_forces():
    vm = car.VehicleModel.load('road_car')
    run = replay.acceleration_replay(
        multibody, vm, [0., .1], [-3., 3.], [2., -1.],
        brake_bias=.7, drive_split=.2)
    d = run['tire_demand']
    loads = run['loads']
    assert loads.shape == (len(run['time']), 4)
    for key in ('fx', 'fy', 'ratio'):
        assert d[key].shape == loads.shape
    ax = run['ax'][:, None]
    shares = np.where(ax < 0, [.7, .7, .3, .3], [.2, .2, .8, .8])
    np.testing.assert_allclose(d['fx'], run['mass'] * ax * shares / 2)
    np.testing.assert_allclose(d['fy'].sum(axis=1), run['mass'] * run['ay'])
    entering = loads[:-1]
    np.testing.assert_allclose(
        d['fy'][1:], run['mass'] * run['ay'][1:, None] * entering
        / entering.sum(axis=1, keepdims=True))
    for j in range(4):
        fz = loads[-1, j]
        mx, my = vm.tires[j // 2].friction(fz)
        expected = np.hypot(d['fx'][-1, j] / mx, d['fy'][-1, j] / my) / fz
        assert d['ratio'][-1, j] == pytest.approx(expected)


def test_load_dependence_and_lift():
    tires = car.tire_models(dict(mu=[1., .5], mu_x=[.5, 1.],
                                 load_exponent=.5), [1000., 1000.])
    loads = np.array([[1000., 4000., 1000., 0.]], dtype='float64')
    fx = np.full_like(loads, 600., dtype='float64')
    fy = np.full_like(loads, 800., dtype='float64')
    d = replay._tire_demand(tires, loads, fx, fy, .7, .2)
    front = np.hypot(1.2, .8)
    np.testing.assert_allclose(d['ratio'], [
        [front, front / 2, np.hypot(.6, 1.6), np.nan]])
    assert d['fx'][0, 3] == 600.


def test_partial_replay_stops_at_last_valid_load():
    vm = car.VehicleModel.load('road_car')
    run = replay.acceleration_replay(
        multibody, vm, [12., 13.], [0., 0.], [0., 3 * 9.81],
        record_dt=.006, pose_dt=.02)
    assert run['stop_reason']
    ratio = run['tire_demand']['ratio']
    assert ratio.shape == (len(run['time']), 4)
    assert np.nanmax(ratio) > 1.
    assert np.isnan(ratio).any()
    np.testing.assert_array_equal(np.isnan(ratio), run['loads'] <= 0)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
