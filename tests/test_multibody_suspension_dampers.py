# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Observe the actual damper and stop elements on a four-post rig."""

import numpy as np
import pytest

from solvcon import multibody
from solvcon.multibody.suspension import car, dampers, racechrono, replay


def _rig(monkeypatch, stem, posts):
    if not multibody.HAS_MULTIBODY:
        pytest.skip("requires multibody")
    vm = car.VehicleModel.load(stem)
    vm.front.stops['bump_travel'] = .004
    vm.rear.stops = None
    create = getattr(multibody, 'create_tire')
    drive = getattr(multibody, 'DriveFunction')
    corners = iter(car.CORNERS)

    def tire(*args, **kwargs):
        # Leave the separate quarter-car preload solves on level ground.
        if 'road_z' in kwargs and next(corners) in posts:
            kwargs['road_height'] = drive.spline(
                [0., .05, .10, .15, .20, .45], [0., 0., .02, 0., 0., 0.])
        return create(*args, **kwargs)

    monkeypatch.setattr(multibody, 'create_tire', tire)
    return replay.acceleration_replay(
        multibody, vm, [0., .4], [0., 0.], [0., 0.])


def test_static(monkeypatch):
    run = _rig(monkeypatch, 'road_car', ())
    d = run['dampers']
    np.testing.assert_allclose(d['travel'], 0., atol=1e-8)
    np.testing.assert_allclose(d['force'], 0., atol=1e-4)
    assert not d['engaged'].any()
    assert not d['unloaded'].any()
    assert np.isnan(d['droop_remaining'][:, 2:]).all()
    assert np.all(d['histogram'][:, 10] == len(run['time']))
    assert run['models']['front_left'].damper_curve is None


def test_symmetric_bump(monkeypatch):
    run = _rig(monkeypatch, 'road_car', car.CORNERS[:2])
    d = run['dampers']
    np.testing.assert_allclose(d['travel'][:, 0], d['travel'][:, 1],
                               atol=1e-7)
    np.testing.assert_allclose(d['transfer'], 0., atol=.1)
    assert .003 < d['travel'][:, 0].max() < .025
    assert np.max(abs(d['travel'] - run['travel'])) > .001
    np.testing.assert_allclose(d['force'][:, 0], 3000 * d['velocity'][:, 0])
    assert d['compression'].min() < -100
    assert d['rebound'].max() > 100
    assert np.all(d['power'] >= 0.)
    # Independent work integral over extension, not over time.
    force = d['force'][:, 0]
    work = np.diff(d['length'][:, 0]) @ ((force[1:] + force[:-1]) / 2)
    assert work > 1.
    assert d['energy'][0] == pytest.approx(work, rel=.02)


def test_single_bump(monkeypatch):
    run = _rig(monkeypatch, 'coilover_car', ['front_left'])
    d = run['dampers']
    assert d['transfer'][:, 0].min() < -100.
    assert d['unloading'][:, 0].max() > 100.
    assert d['energy'][0] > d['energy'][1]
    assert np.all(d['histogram'].sum(axis=1) == len(run['time']))
    assert np.all(d['power'] >= -1e-10)
    assert d['engaged'][:, 0].min() == -1
    assert d['stop_force'][:, 0].max() > 0.
    np.testing.assert_allclose(d['penetration'][:, 0],
                               np.maximum(-d['bump_remaining'][:, 0], 0.))
    v = d['velocity'][:, 0]
    inside = abs(v) < .2
    curve = run['models']['front_left'].damper_curve
    np.testing.assert_allclose(d['force'][inside, 0],
                               np.interp(v[inside], *curve))


def test_travel_channels(tmp_path):
    path = tmp_path / 'travel.csv'
    path.write_text('time (s),shaft_travel_fl (mm),wheel_travel_fl (m),'
                    'wheel_travel_fr (V)\n'
                    '2,,.024,1\n0,0,0,1\n1,10,.02,1\n3,12,.028,1\n')
    measured = dampers.measured_travel(
        racechrono.read_csv(path), slice(1, None), 3)
    assert set(measured) == {('front_left', 'wheel'), ('front_left', 'shaft')}
    run = dict(time=[0, 2], log_time=[0, 1, 2], measured_travel=measured,
               travel=np.array([[0.], [.008]], dtype='float64'),
               dampers=dict(travel=np.array([[0.], [.002]], dtype='float64')))
    for kind in ('wheel', 'shaft'):
        comparison = dampers.travel_comparison(run, 0, kind)
        assert comparison is not None
        aligned, error = comparison
        assert error == pytest.approx(0.)
        assert np.isnan(aligned[1]) == (kind == 'shaft')

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
