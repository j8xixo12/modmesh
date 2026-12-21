# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Controlled full-car response checks with the bundled road car."""

import numpy as np
import pytest

from solvcon import multibody as mbs
from solvcon.multibody.suspension import car, virtual_tests

pytestmark = pytest.mark.skipif(not mbs.HAS_MULTIBODY, reason="requires MBS")


@pytest.fixture
def vehicle():
    return car.VehicleModel.load('road_car')


def test_circle_equilibrium_and_fixed_inputs(vehicle):
    a, b = virtual_tests.compare(mbs, vehicle, 'Steady circle',
                                 front={'spring_rate': 70})
    assert a['definition'] == b['definition']
    assert a['front'] != b['front']
    assert b['front']['spring_rate'] == 70
    assert a['rear'] == b['rear']
    assert abs(a['roll'][1] - b['roll'][1]) > 1e-4
    for r in (a, b):
        assert 'equilibria' in r['limits']
        np.testing.assert_allclose(r['ay'], [0., 2.25])
        np.testing.assert_allclose(r['loads'].sum(axis=1),
                                   sum(car.axle_loads(vehicle)), atol=1.)
        assert abs(r['roll'][0]) < 1e-6
        assert r['loads'][1, 1] > r['loads'][1, 0]
        assert r['support'].max() < 5.


def test_mirror_step(vehicle):
    a = virtual_tests.run(mbs, vehicle, 'Step steer')
    b = virtual_tests.run(mbs, vehicle, 'Step steer', direction=-1)
    assert abs(a['yaw_rate'][-1]) > .01
    np.testing.assert_allclose(a['yaw_rate'], -b['yaw_rate'], atol=1e-5)
    np.testing.assert_allclose(a['loads'], b['loads'][:, [1, 0, 3, 2]],
                               atol=.1)


def test_brake_convergence(vehicle):
    runs = [virtual_tests.run(mbs, vehicle, 'Straight braking', dt=dt)
            for dt in (.002, .001, .0005)]
    assert 10 < runs[0]['speed'][-1] < 11
    # Final speeds can already agree to roundoff. Include the braking ramp.
    for step, run in zip((4, 2), runs[:2]):
        for key, tolerance in (('speed', 1e-7), ('loads', .001)):
            fine = runs[-1][key][step - 1::step]
            np.testing.assert_allclose(run[key], fine, rtol=0, atol=tolerance)
    assert runs[0]['loads'][-1, 0] > runs[0]['loads'][0, 0]
    assert abs(runs[0]['yaw_rate']).max() < 1e-6


def test_repeat_slalom(vehicle):
    a, b = virtual_tests.compare(mbs, vehicle, 'Slalom')
    assert a['yaw_rate'].min() < -.01 < .01 < a['yaw_rate'].max()
    for key in ('time', 'yaw_rate', 'roll', 'loads'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-9)


def test_road_axle_delay(vehicle):
    r = virtual_tests.run(mbs, vehicle, 'Road disturbance')
    assert r['vertical_speed'].max() > .01
    np.testing.assert_allclose(r['loads'][:, ::2], r['loads'][:, 1::2],
                               atol=.1)
    peaks = r['time'][r['loads'].argmax(axis=0)]
    assert .5 < peaks[0] < .65
    assert .68 < peaks[2] < .83


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
