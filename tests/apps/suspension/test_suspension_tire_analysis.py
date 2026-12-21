# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Tire diagnostics on synthetic logs and matched replay loads."""

import numpy as np
import pytest

from solvcon.apps.suspension import ResultStore
from solvcon.multibody.suspension import racechrono, tire_analysis as tires


@pytest.fixture
def driver(tmp_path):
    path = tmp_path / 'turn.csv'
    path.write_text(
        'time (s),wheel_speed_fl (km/h),wheel_speed_fr (km/h),'
        'yaw_rate (rad/s),longitudinal_acc (g),lateral_acc (g)\n'
        '0,36,39.6,-.5,-.3,.4\n'
        '1,36,36,,,.4\n'
        '2,36,,.5,.2,.3\n')
    return racechrono.driver_channels(racechrono.read_csv(path))


def test_turn_direction_units_and_missing_samples(driver):
    raw = tires.recorded(driver)
    np.testing.assert_allclose(raw['front']['difference'], [1, 0, np.nan])
    assert np.isnan(raw['front']['residual']).all()
    assert np.isnan(raw['rear']['difference']).all()
    assert raw['demand'][0] == pytest.approx(.5)
    assert np.isnan(raw['demand'][1])
    corrected = tires.recorded(driver, front_track=2., yaw_sign=-1)
    np.testing.assert_allclose(corrected['front']['residual'],
                               [0., np.nan, np.nan], atol=1e-12)
    with pytest.raises(ValueError, match="track"):
        tires.recorded(driver, front_track=-1.)


def _run(front, rear) -> dict:
    time = np.array([0., 1.], dtype='float64')
    loads = np.array([[front, front, rear, rear]] * 2, dtype='float64')
    setups = {'front': {'tire_rate': 200.}, 'rear': {'tire_rate': 250.}}
    return dict(completed=True, path='saved.csv', start=0., time=time,
                ax=time, ay=time, loads=loads,
                replay_input=dict(time=time, ax=time, ay=time, speed=10.),
                inputs=dict(setups=setups, tire_factor=20.))


def test_static_equivalent_and_variation():
    run = _run(4000., 5000.)
    run['loads'][1, 0] = 0.
    result = tires.metrics(run)
    np.testing.assert_equal(result['deflection'][0], [1., 1., 1., 1.])
    assert result['std'][0] == result['mean'][0] == 2000.
    assert result['unloaded'][0] == 1
    assert tires.metrics(run, 2.)['deflection'][0, 0] == .5
    run['loads'][0, 0] = np.nan
    with pytest.raises(ValueError, match="loads"):
        tires.metrics(run)


@pytest.fixture
def store():
    store = ResultStore()
    for slot, load in [('A', 3000.), ('B', 5000.)]:
        store.put('car', _run(load, 8000. - load))
        store.pin('car', slot)
    return store


def test_reversal_ties_and_different_logs(store):
    result = tires.sensitivity(store, 'car', exponents=[.9])
    assert result['reversal']
    assert [r['winner'] for r in result['rows']] == ['A', 'tie', 'B']
    assert not tires.sensitivity(store, 'car', front_factors=[1.])['reversal']
    other = _run(4000., 4000.)
    other['path'] = 'other.csv'
    store.put('car', other)
    store.pin('car', 'B')
    with pytest.raises(ValueError, match="path"):
        tires.sensitivity(store, 'car')


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
