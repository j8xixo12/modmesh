# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Free chassis motion from driver histories and synthetic lap windows."""

import numpy as np
import pytest

from solvcon.multibody.suspension import free_driving, racechrono


def test_lap_window(tmp_path):
    path = tmp_path / 'drive.csv'
    path.write_text(
        'time,lap_number,speed,speed,steering,throttle_pos,brake_pos,'
        'latitude,longitude\n'
        's,,m/s,km/h,deg,%,%,deg,deg\n'
        ',,CAN,GPS,CAN,CAN,CAN,GPS,GPS\n'
        '0,5,0,0,0,0,0,0,0\n'
        '1,7,10,72,5,10,0,0,0\n'
        '1.5,7,11,90,15,30,0,.0001,0\n'
        '2,7,12,108,25,0,50,.0002,-.0001\n')
    log = racechrono.read_csv(path)
    lap = free_driving.reference_lap(log, 7, 1)
    record = free_driving.window(lap, .25, .75, sign=-1, zero=np.radians(5))
    inputs = record['inputs']
    assert inputs['speed'] == pytest.approx(22.5)
    assert record['speed'][-1] == pytest.approx(30)
    assert inputs['steering'][0] == pytest.approx(np.radians(-5))
    assert inputs['drive'][0] == pytest.approx(.2)
    assert inputs['brake'][-1] == pytest.approx(.5)
    assert record['x'][-1] > 15
    assert record['y'][-1] > 10
    assert 'gps_accuracy' not in record
    lap['sources']['accuracy'] = 'GPS'
    lap['data']['accuracy'] = np.full_like(lap['time'], 2., dtype='float64')
    measured = free_driving.window(lap, .25, .75)
    np.testing.assert_equal(measured['gps_accuracy'], 2.)
    lap['sources']['accuracy'] = 'Other'
    assert 'gps_accuracy' not in free_driving.window(lap, .25, .75)
    with pytest.raises(ValueError, match="within the lap"):
        free_driving.window(lap, .5, .6)
    with pytest.raises(ValueError, match="reference lap"):
        free_driving.reference_lap(log, 1)


def test_gaps_and_missing_pedals(tmp_path):
    path = tmp_path / 'drive.csv'
    path.write_text('time (s),lap_number,speed (m/s),steering (deg)\n'
                    '0,3,15,0\n1,3,15,0\n2,3,15,\n3,3,15,10\n')
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    record = free_driving.window(lap, 0, 1)
    assert 'x' not in record
    assert sum('assuming zero' in n for n in record['notes']) == 2
    with pytest.raises(ValueError, match="steering: gap"):
        free_driving.window(lap, 1.5, .5)


def test_gps_sign_warning_keeps_the_drivers_choice(tmp_path):
    path = tmp_path / 'turns.csv'
    heading = np.array([0., .1, .2, .3, .4, .3, .2, .1, 0., -.1,
                        -.2, -.3, -.4, -.3, -.2, -.1], dtype='float64')
    x = np.r_[0., np.cumsum(np.cos(heading))] * .0001
    y = np.r_[0., np.cumsum(np.sin(heading))] * .0001
    steering = np.r_[0., -np.degrees(np.diff(heading)), 0.]
    path.write_text('time (s),lap_number,speed (m/s),steering (deg),'
                    'latitude (deg),longitude (deg)\n'
                    + ''.join(f'{i / 2},3,22,{a},{y[i]},{x[i]}\n'
                              for i, a in enumerate(steering)))
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    left = free_driving.window(lap, 0, 4)
    right = free_driving.window(lap, 0, 4, sign=-1)
    assert 'conflicts with GPS' in left['notes'][0]
    assert not any('conflicts with GPS' in n for n in right['notes'])
    assert left['inputs']['steering'][50] == pytest.approx(-.1)
    assert right['inputs']['steering'][50] == pytest.approx(.1)


def test_full_lap_comparison(tmp_path):
    path = tmp_path / 'lap.csv'
    path.write_text('time (s),lap_number,speed (m/s),steering (deg)\n'
                    + ''.join(f'{i},3,15,0\n' for i in range(121)))
    lap = free_driving.reference_lap(racechrono.read_csv(path), 3)
    record = free_driving.window(lap, 0, 120)
    time = record['inputs']['time']
    record.update(x=time * 15, y=time * 0)
    result = dict(time=[0, 120], x=[3, 1803], y=[4, 4], speed=[14, 14])
    errors = free_driving.comparison(record, result)
    assert errors['speed_rms'] == pytest.approx(1.)
    assert errors['position_rms'] == pytest.approx(5.)
    with pytest.raises(ValueError, match="same window"):
        free_driving.comparison(record, dict(result, time=[0, 119]))


def test_trim_record():
    time = np.array([0., .009, .019, .028], dtype='float64')
    inputs = dict(time=time, steering=time, drive=time, brake=time, speed=5.)
    record = dict(inputs=inputs, speed=5 + time, x=5 * time, y=-time,
                  gps_accuracy=1 + time, notes=['GPS'], label='lap')
    for end in (.003, .019, .024, .028):
        out = free_driving.trim_record(record, end)
        target = np.r_[time[time < end], end]
        for key in ('time', 'steering', 'drive', 'brake'):
            np.testing.assert_allclose(out['inputs'][key], target)
        assert out['inputs']['speed'] == 5
        assert out['notes'] == ['GPS'] and out['label'] == 'lap'
        np.testing.assert_allclose(out['gps_accuracy'], 1 + target)
        result = dict(time=target, speed=5 + target, x=5 * target, y=-target)
        errors = free_driving.comparison(out, result)
        assert errors['position_rms'] == pytest.approx(0.)
        assert errors['speed_rms'] == pytest.approx(0.)
    assert record['inputs'] is inputs and inputs['time'] is time
    np.testing.assert_equal(record['speed'], 5 + time)
    for end in (0., -.1, np.nan, .03):
        with pytest.raises(ValueError):
            free_driving.trim_record(record, end)
    with pytest.raises(ValueError):
        free_driving.trim_record(dict(record, speed=[np.nan] * 4), .02)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
