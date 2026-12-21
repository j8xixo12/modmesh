# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The reader of RaceChrono CSV exports (``suspension.racechrono``) on the
synthetic logs of tests/data/multibody/racechrono_synthetic (a slalom at
20 m/s: r = 0.3 sin(pi t) rad/s, a_y = V r).

* CSV v3: the metadata lines, the keys, units, and sources rows; G and
  deg/s to SI; the missing gyro samples filled.
* The older single header with the units in parentheses.
* The signs: a_y follows V r of the GPS bearing (the file has it + to the
  right), a_x follows dV/dt, the gyro yaw rate is checked against the GPS.
* The layout of a real export (RaceChrono Pro 10.2, phone GPS and CAN bus):
  a bearing that updates once a second and is repeated in between, and
  accelerations from ``calc`` and from the car sensors with opposite signs.
"""

import csv
import decimal
import math
import os
import re
import tempfile

import numpy as np
import pytest

from solvcon.multibody.suspension import racechrono as rc

DATA = os.path.join(os.path.dirname(__file__), 'data', 'multibody',
                    'racechrono_synthetic')


def _slalom(t):
    v = 20.0 + 0.3 * t
    return v, 0.3 * np.sin(math.pi * t)


@pytest.mark.parametrize('column, reader', [
    ('time (kg),lateral_acc (G)', rc.vehicle_motion),
    ('time (s),lateral_acc (deg)', rc.vehicle_motion),
    ('time (ms),latitude (m),longitude (deg)', rc.gps_track),
    ('time (s),latitude,longitude,altitude (ft)', rc.gps_track),
])
def test_selected_units_match_channel(tmp_path, column, reader):
    path = tmp_path / 'units.csv'
    path.write_text(column + '\n1,2,3,4\n2,3,4,5\n')
    with pytest.raises(ValueError, match='unit'):
        reader(rc.read_csv(path))


def test_missing_edges_keep_log_clock_and_unused_units(tmp_path):
    path = tmp_path / 'edges.csv'
    path.write_text('timestamp,lateral_acc,lateral_acc,gyro_x,other\n'
                    'unix time,bad,m/s\xb2,\xb0/s,rpm\n'
                    ',calc,canbus,gyro,\n'
                    '100,1,,,5\n100.1,1,2,90,5\n100.2,1,4,90,5\n'
                    '100.3,1,,,5\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    source = next(n for n in motion['notes'] if 'using canbus' in n)
    assert source.level == 'info'
    np.testing.assert_allclose(motion['time'], [0, .1, .2, .3])
    np.testing.assert_equal(motion['ay'], [np.nan, 2, 4, np.nan])
    np.testing.assert_allclose(motion['roll_rate'],
                               [np.nan, np.pi / 2, np.pi / 2, np.nan])


@pytest.mark.parametrize('unit, stamps', [
    ('unix time', ('1700000093.3', '1700000000', '1700000093.3000001')),
    ('ms', ('1700000093300', '1700000000000', '1700000093300.0001')),
])
def test_elapsed_time_keeps_the_exported_precision(tmp_path, unit, stamps):
    path = tmp_path / 'clock.csv'
    path.write_text(
        'timestamp,lap_number,latitude,longitude,lateral_acc\n'
        f'{unit},,deg,deg,G\n'
        f'{stamps[0]},2,24.1,120,0\n'
        'nan,1,24,120,0\n'
        f'{stamps[1]},1,24,120,0\n'
        f'{stamps[2]},2,24.2,120,0.5\n')
    with decimal.localcontext() as context:
        context.prec = 6
        log = rc.read_csv(path)
    assert log['data'][0][2] == 1700000000.
    for read in (rc.driver_channels, rc.vehicle_motion, rc.gps_track):
        np.testing.assert_equal(read(log)['time'], [0., 93.3, 93.3000001])
    assert rc.driver_channels(log)['laps'] == [(2, 93.3, 93.3000001)]


def test_one_second_interpolation_keeps_real_gaps(tmp_path):
    path = tmp_path / 'sparse.csv'
    path.write_text('time (s),lateral_acc (m/s^2)\n'
                    '0,0\n1.22,1\n1.72,\n2.22,3\n2.72,\n3.2200001,5\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(motion['ay'], [0., 1., 2., 3., np.nan, 5.])


@pytest.mark.parametrize('sign', [1, -1])
def test_longitudinal_sign_uses_absolute_agreement(tmp_path, sign):
    path = tmp_path / 'acc.csv'
    path.write_text('time (s),speed (m/s),longitudinal_acc (m/s^2),'
                    'lateral_acc (m/s^2)\n'
                    + ''.join(f'{t},{v},{sign * a},0\n' for t, v, a in
                              zip(range(3), [1, 4.5, 7], [1, 2, 3])))
    log = rc.read_csv(path)
    np.testing.assert_allclose(rc.vehicle_motion(log)['ax'], [1, 2, 3])
    np.testing.assert_allclose(
        rc.driver_channels(log)['data']['longitudinal_acc'],
        sign * np.array([1, 2, 3], dtype='float64'))


@pytest.mark.parametrize('lateral_sign', [1, -1])
@pytest.mark.parametrize('steering_sign', [1, -1])
def test_one_direction_lateral_and_steering(tmp_path, lateral_sign,
                                            steering_sign):
    path = tmp_path / 'turn.csv'
    path.write_text(
        'time (s),speed (m/s),bearing (deg),lateral_acc (m/s^2),'
        'steering_angle (deg)\n'
        + ''.join(f'{t},10,{bearing},{lateral_sign * ay},'
                  f'{steering_sign * wheel}\n'
                  for t, bearing, ay, wheel in zip(
                      range(3), [30, 10, 0], [1, 2, 3], [30, 20, 10])))
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(np.degrees(motion['gps_yaw_rate']),
                               [20, 15, 10])
    np.testing.assert_allclose(motion['ay'], [1, 2, 3])
    np.testing.assert_allclose(np.degrees(motion['steering_wheel']),
                               [30, 20, 10])


@pytest.mark.parametrize('sign', [1, -1])
def test_steady_turn_is_not_a_steering_zero(tmp_path, sign):
    path = tmp_path / 'turn.csv'
    path.write_text('time (s),speed (m/s),lateral_acc (m/s^2),'
                    'steering_angle (deg)\n'
                    + ''.join(f'{k / 50},21,{sign * 2.5},12.25\n'
                              for k in range(150)))
    log = rc.read_csv(path)
    motion = rc.vehicle_motion(log)
    np.testing.assert_allclose(np.degrees(motion['steering_wheel']),
                               sign * 12.25)
    np.testing.assert_allclose(
        np.degrees(rc.driver_channels(log)['data']['steering']), 12.25)
    assert any("both turn directions" in note for note in motion['notes'])


@pytest.mark.parametrize('sign', [1, -1])
def test_one_direction_braking(tmp_path, sign):
    path = tmp_path / 'braking.csv'
    path.write_text(
        'time (s),speed (m/s),longitudinal_acc (m/s^2),'
        'lateral_acc (m/s^2)\n'
        + ''.join(f'{t},{v},{sign * a},0\n' for t, v, a in
                  zip(range(3), [10, 6.5, 4], [-1, -2, -3])))
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(motion['ax'], [-1, -2, -3])


@pytest.mark.parametrize('rows, expected', [
    ('0,0\n1,5\n4,100\n5,95\n', [-5, -5, 5, 5]),
    ('0,0\n1,5\n2,\n3,\n4,100\n5,95\n',
     [-5, -5, np.nan, np.nan, 5, 5]),
    ('0,0\n2,5\n4,100\n', [np.nan, np.nan, np.nan]),
])
def test_gps_yaw_does_not_cross_missing_or_gaps(tmp_path, rows, expected):
    path = tmp_path / 'bearing.csv'
    path.write_text('time (s),bearing (deg),speed (m/s),'
                    'lateral_acc (m/s^2)\n'
                    + ''.join(line + ',10,0\n'
                              for line in rows.strip().splitlines()))
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(np.degrees(motion['gps_yaw_rate']), expected,
                               atol=1e-12)


def test_gps_signs_with_faster_can_rows_between_fixes(tmp_path):
    path = tmp_path / 'interleaved.csv'
    path.write_text('time (s),bearing (deg),speed (m/s),'
                    'longitudinal_acc (m/s^2),lateral_acc (m/s^2)\n'
                    '0,,,-1,-2\n0.1,1,20,-1,-2\n0.2,,,-1,-2\n'
                    '0.6,358,20.5,-1,-2\n0.8,,,-1,-2\n1.6,352,21.5,-1,-2\n'
                    '2,,,-1,-2\n2.6000001,30,5,-1,-2\n2.7,,,-1,-2\n')
    log = rc.read_csv(path)
    motion = rc.vehicle_motion(log)
    np.testing.assert_allclose(np.degrees(motion['gps_yaw_rate']),
                               [np.nan, 6, 6, 6, 6, 6, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(motion['ax'], 1.)
    np.testing.assert_allclose(motion['ay'], 2.)
    driver = rc.driver_channels(log)['data']
    np.testing.assert_equal(driver['lateral_acc'], -2.)
    np.testing.assert_equal(driver['longitudinal_acc'], -1.)
    expected = [np.nan, 20., np.nan, 20.5, np.nan, 21.5, np.nan, 5., np.nan]
    np.testing.assert_equal(driver['speed'], expected)


def test_equal_bearings_at_separate_gps_updates(tmp_path):
    path = tmp_path / 'stationary.csv'
    path.write_text('time (s),bearing (deg),speed (m/s),lateral_acc (m/s^2)\n'
                    '0,10,20,0\n0.25,,20,0\n0.5,10,20,1\n0.75,,20,2\n'
                    '1,5,20,3\n1.25,,20,3\n1.5,0,20,3\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(np.degrees(motion['gps_yaw_rate']),
                               [0., 2.5, 5., 7.5, 10., 10., 10.], atol=1e-12)
    np.testing.assert_equal(motion['ay'], [0., 0., 1., 2., 3., 3., 3.])


@pytest.mark.parametrize('first', ['', '0,19,15,,\n0.25,19,15,,\n'],
                         ids=['two fixes', 'three fixes'])
def test_held_tail_cannot_set_acceleration_signs(tmp_path, first):
    path = tmp_path / 'held.csv'
    path.write_text('time (s),speed (m/s),bearing (deg),'
                    'longitudinal_acc (m/s^2),lateral_acc (m/s^2)\n'
                    + first + '0.5,20,10,,\n0.75,20,10,,\n1,21,5,,\n'
                    '1.25,21,5,-1,-2\n1.5,21,5,-1,-2\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    yaw = np.degrees(motion['gps_yaw_rate'])
    np.testing.assert_allclose(yaw[:-2], 10.)
    np.testing.assert_equal(yaw[-2:], np.nan)
    np.testing.assert_equal(motion['ax'][-2:], -1.)
    np.testing.assert_equal(motion['ay'][-2:], -2.)
    assert sum('insufficient overlap' in n for n in motion['notes']) == 2


def test_held_gap_cannot_set_acceleration_signs(tmp_path):
    path = tmp_path / 'held_gap.csv'
    path.write_text('time (s),speed (m/s),bearing (deg),'
                    'longitudinal_acc (m/s^2),lateral_acc (m/s^2)\n'
                    + ''.join(f'{t},20,45,-1,-2\n'
                              for t in (0, 0.5, 1, 1.5, 2))
                    + '2.25,21,40,-1,-2\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_equal(motion['gps_yaw_rate'], np.nan)
    np.testing.assert_equal(motion['ax'], -1.)
    np.testing.assert_equal(motion['ay'], -2.)


def test_held_gap_preserves_neighboring_one_second_slopes(tmp_path):
    path = tmp_path / 'held_gap_neighbors.csv'
    path.write_text('time (s),speed (m/s),bearing (deg),'
                    'longitudinal_acc (m/s^2),lateral_acc (m/s^2)\n'
                    '0,22,40,-1,-2\n0.5,22,40,-1,-2\n'
                    '1,21,45,-1,-2\n1.5,21,45,-1,-2\n'
                    '2,21,45,-1,-2\n2.5,21,45,-1,-2\n'
                    '3,21,45,-1,-2\n3.25,20,55,-1,-2\n'
                    '3.75,20,55,-1,-2\n4.25,19,65,-1,-2\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_allclose(
        np.degrees(motion['gps_yaw_rate']),
        [-5, -5, -5, np.nan, np.nan, np.nan, np.nan, -10, -10, -10],
        atol=1e-12)
    np.testing.assert_equal(motion['ax'], -1.)
    np.testing.assert_equal(motion['ay'], -2.)


def test_constant_reference_cannot_set_signs_on_irregular_clock(tmp_path):
    path = tmp_path / 'steady.csv'
    path.write_text('time (s),speed (m/s),bearing (deg),yaw_rate (deg/s),'
                    'longitudinal_acc (m/s^2),lateral_acc (m/s^2)\n'
                    '0,20,45,-2,1,-1\n0.01,20,45,-2,1,-1\n1,20,45,-2,1,-1\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_equal(motion['gps_yaw_rate'], 0.)
    np.testing.assert_equal(motion['ax'], 1.)
    np.testing.assert_equal(motion['ay'], -1.)
    for key in ('a_x', 'a_y', 'gyro yaw rate'):
        assert any(note.startswith(key) and 'weak' in note
                   for note in motion['notes'])


def test_sign_check_requires_contiguous_overlap(tmp_path):
    path = tmp_path / 'overlap.csv'
    path.write_text('time (s),bearing (deg),speed (m/s),'
                    'lateral_acc (m/s^2)\n'
                    '0,0,10,1\n1,5,10,\n'
                    '3,100,10,\n4,95,10,-1\n')
    motion = rc.vehicle_motion(rc.read_csv(path))
    np.testing.assert_equal(motion['ay'], [1, np.nan, np.nan, -1])
    assert any('a_y: insufficient overlap' in n for n in motion['notes'])


def test_reads_csv_v3():
    log = rc.read_csv(os.path.join(DATA, 'session_v3.csv'))
    assert 3 == log['format']
    assert 'Synthetic slalom' == log['meta']['Session title']
    keys = [key for key, _, _ in log['columns']]
    assert 'timestamp' == keys[0]
    j = keys.index('lateral_acc')
    assert ('G', 'calc') == log['columns'][j][1:]
    m = rc.vehicle_motion(log)
    t = m['time']
    assert t[0] == 0.0 and t[-1] == pytest.approx(10.0)
    v, r = _slalom(t)
    np.testing.assert_allclose(m['ay'], v * r, atol=1e-3)
    np.testing.assert_allclose(m['ax'], 0.3, atol=1e-3)
    np.testing.assert_allclose(m['speed'], v, atol=1e-3)
    # The gyro misses every fourth sample: filled by interpolation.
    assert np.all(np.isfinite(m['yaw_rate']))
    np.testing.assert_allclose(m['yaw_rate'], r, atol=5e-3)
    # The bearing wraps from 0 to 360 deg: the GPS yaw rate stays smooth.
    np.testing.assert_allclose(m['gps_yaw_rate'][1:-1], r[1:-1], atol=5e-3)
    notes = " ".join(m['notes'])
    assert "a_y sign from V r" in notes and "flipped" in notes
    assert "gyro yaw rate matches" in notes


def test_reads_the_single_header_export():
    log = rc.read_csv(os.path.join(DATA, 'session_v2.csv'))
    assert 2 == log['format']
    m = rc.vehicle_motion(log)
    v, r = _slalom(m['time'])
    np.testing.assert_allclose(m['speed'], v, atol=1e-3)
    np.testing.assert_allclose(m['ay'], v * r, atol=1e-3)
    assert 'roll_rate' not in m


def test_gyro_mount_and_a_wrong_yaw_sign():
    log = rc.read_csv(os.path.join(DATA, 'session_v3.csv'))
    # The device z axis down: the yaw rate opposes the GPS one.
    m = rc.vehicle_motion(log, gyro_signs=(1, 1, -1))
    assert any("opposes the GPS" in n for n in m['notes'])
    flat = rc.vehicle_motion(log, gyro_axes=('y', 'x', 'z'),
                             gyro_signs=(1, -1, 1))
    full = rc.vehicle_motion(log)
    np.testing.assert_allclose(flat['pitch_rate'], -full['roll_rate'])


def _write_phone_and_can_log(path):
    """120 s of a slow slalom at 50 Hz rows: the GPS bearing holds its value
    for 1 s to 3 s between fixes; lateral_acc from ``calc`` (+ right) and
    from ``200: canbus`` (+ left), both with vibration noise; the CAN bus
    yaw rate."""
    rng = np.random.default_rng(3)
    t = np.arange(0.0, 120.0, 0.02)
    v = 25.0 + 0.0 * t
    r = 0.25 * np.sin(2.0 * math.pi * t / 12.0)
    bearing = (40.0 - np.degrees(np.cumsum(r) * 0.02)) % 360.0
    fixes = np.cumsum(rng.integers(1, 4, t.size))
    fixes = np.concatenate([[0.0], fixes[fixes < t[-1]]])
    last = np.searchsorted(fixes, t, side='right') - 1
    held = bearing[np.round(fixes[last] / 0.02).astype(int)]
    ay = v * r + rng.normal(0.0, 6.0, t.size)
    calc = -ay / rc.STANDARD_GRAVITY
    rows = [['Format', '3'], [],
            ['timestamp', 'elapsed_time', 'bearing', 'speed',
             'lateral_acc', 'lateral_acc', 'longitudinal_acc', 'yaw_rate'],
            ['unix time', 's', 'deg', 'm/s', 'G', 'G', 'G', 'deg/s'],
            ['', '', '100: gps', '100: gps', 'calc', '200: canbus',
             '200: canbus', '200: canbus']]
    for k in range(t.size):
        rows.append([f'{1.7e9 + t[k]:.2f}', f'{t[k]:.2f}', f'{held[k]:.3f}',
                     f'{v[k]:.3f}', f'{calc[k]:.4f}',
                     f'{ay[k] / rc.STANDARD_GRAVITY:.5f}', '0.0',
                     f'{math.degrees(r[k]):.4f}'])
    with open(path, 'w', newline='') as fobj:
        csv.writer(fobj).writerows(rows)
    return t, ay


def test_a_held_bearing_and_two_sources():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'phone_can.csv')
        t, ay = _write_phone_and_can_log(path)
        m = rc.vehicle_motion(rc.read_csv(path))
    notes = " | ".join(m['notes'])
    # The car sensor wins over the GPS-derived channel, as logged (+ left).
    assert "lateral_acc: 2 columns (calc, 200: canbus); using 200: canbus" \
        in notes
    np.testing.assert_allclose(m['ay'], ay, atol=1e-4)
    # One-second fixes must cover both turn directions despite the gaps.
    yaw = m['gps_yaw_rate']
    assert np.nanmin(yaw) < 0.0 < np.nanmax(yaw)
    assert (np.diff(np.flatnonzero(np.isfinite(yaw))) > 1).any()
    found = re.search(r"a_y sign from V r of the GPS bearing \(agreement "
                      r"([0-9.]+)\)", notes)
    assert found and float(found.group(1)) > 0.9, notes
    found = re.search(r"gyro yaw rate matches the GPS one \(correlation "
                      r"([0-9.]+)\)", notes)
    assert found and float(found.group(1)) > 0.9, notes


def test_steering_wheel_sign_and_zero():
    # A steering angle logged + to the right with a sensor zero of 2.5 deg:
    # the motion has it + to the left, about the straight-ahead.
    t = np.arange(0.0, 60.0, 0.02)
    v = 25.0
    r = 0.25 * np.sin(2.0 * math.pi * t / 12.0)
    wheel = np.degrees(15.0 * 2.5 * r / v)
    rows = [['timestamp', 'speed', 'lateral_acc', 'steering_angle'],
            ['unix time', 'm/s', 'G', 'deg'],
            ['', '100: gps', '200: canbus', '200: canbus']]
    for k in range(t.size):
        rows.append([f'{1.7e9 + t[k]:.2f}', f'{v:.3f}',
                     f'{v * r[k] / rc.STANDARD_GRAVITY:.6f}',
                     f'{2.5 - wheel[k]:.5f}'])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'steer.csv')
        with open(path, 'w', newline='') as fobj:
            csv.writer(fobj).writerows(rows)
        m = rc.vehicle_motion(rc.read_csv(path))
    notes = " | ".join(m['notes'])
    assert "steering angle sign from a_y" in notes
    assert "the logged sign is flipped" in notes
    assert "steering angle: zero offset -2.50 deg removed" in notes
    offset = next(n for n in m['notes'] if 'zero offset' in n)
    assert offset.level == 'info'
    np.testing.assert_allclose(np.degrees(m['steering_wheel']), wheel,
                               atol=0.01)
    # Without a speed the zero stays as logged.
    for row in rows:
        del row[1]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'steer.csv')
        with open(path, 'w', newline='') as fobj:
            csv.writer(fobj).writerows(rows)
        m = rc.vehicle_motion(rc.read_csv(path))
    assert "no speed, the logged zero is kept" in " | ".join(m['notes'])
    np.testing.assert_allclose(np.degrees(m['steering_wheel']),
                               wheel - 2.5, atol=0.01)


def _circle(center, radius, count):
    """Latitude and longitude (deg) of points on a circle about ``center``
    (deg): the destination of a great circle course of the length
    ``radius`` (m) on the sphere, at the bearings 0 (north), then clockwise.

    This is the exact sphere, not the flat map of ``gps_track``.
    """
    lat0, lon0 = (math.radians(v) for v in center)
    arc = radius / rc.EARTH_RADIUS
    out = []
    for k in range(count):
        bearing = 2.0 * math.pi * k / count
        lat = math.asin(math.sin(lat0) * math.cos(arc)
                        + math.cos(lat0) * math.sin(arc) * math.cos(bearing))
        lon = lon0 + math.atan2(
            math.sin(bearing) * math.sin(arc) * math.cos(lat0),
            math.cos(arc) - math.sin(lat0) * math.sin(lat))
        out.append((math.degrees(lat), math.degrees(lon)))
    return out


def _write_gps_log(path, positions, repeat=1, units=True):
    """A CSV v3 log (or a single header one without units) with each
    position on ``repeat`` rows, 0.1 s apart."""
    with open(path, 'w') as fobj:
        if units:
            fobj.write("timestamp,latitude,longitude,lateral_acc\n"
                       "unix time,deg,deg,G\n,100: gps,100: gps,calc\n")
        else:
            fobj.write("Time (s),Latitude,Longitude,Lateral acceleration "
                       "(G)\n")
        k = 0
        for lat, lon in positions:
            for _ in range(repeat):
                fobj.write(f"{1.7e9 + 0.1 * k:.1f},{lat:.9f},{lon:.9f},"
                           "0.0\n")
                k += 1


def test_gps_track_laps_use_log_samples_before_gps_filtering(tmp_path):
    path = tmp_path / 'laps.csv'
    path.write_text("elapsed_time,latitude,longitude,lap_number\n"
                    "0.05,24,121,\n"
                    "53.30516,24,121,1\n"
                    "54.31,24.1,121,1\n"
                    "54.32,24.2,121,2\n"
                    "54.48,,,2\n")
    laps = rc.gps_track(rc.read_csv(path))['laps']
    np.testing.assert_allclose(laps, [(1, 53.25516, 54.26),
                                      (2, 54.27, 54.43)])


def test_gps_track_is_the_path_in_metres(tmp_path):
    # LihPao: 24.1 N, 120.9 E.  A circle of 300 m, 72 points.
    positions = _circle((24.1, 120.9), 300.0, 72)
    path = str(tmp_path / 'circle.csv')
    _write_gps_log(path, positions)
    track = rc.gps_track(rc.read_csv(path))
    assert track['laps'] == []
    assert 72 == len(track['time'])
    np.testing.assert_allclose(track['time'], 0.1 * np.arange(72),
                               atol=1e-6)
    # The mean of the points is the center: every point is 300 m from it.
    np.testing.assert_allclose(np.hypot(track['x'], track['y']), 300.0,
                               atol=0.01)
    # x is east and y is north: the first point is north of the center,
    # the point a quarter of the circle later is east of it.
    assert track['y'][0] == pytest.approx(300.0, abs=0.01)
    assert abs(track['x'][0]) < 0.01
    assert track['x'][18] == pytest.approx(300.0, abs=0.01)
    assert abs(track['y'][18]) < 0.01


def test_gps_track_reads_the_altitude_above_the_lowest_point(tmp_path):
    positions = _circle((24.1, 120.9), 300.0, 8)
    heights = [233.0, 231.5, 230.0, 232.0, 236.0, 240.0, 238.0, 235.0]
    path = str(tmp_path / 'altitude.csv')
    with open(path, 'w') as fobj:
        fobj.write("timestamp,latitude,longitude,altitude,lateral_acc\n"
                   "unix time,deg,deg,m,G\n"
                   ",100: gps,100: gps,100: gps,calc\n")
        for k, ((lat, lon), height) in enumerate(zip(positions, heights)):
            # Each position on two rows: the repeat goes with its height.
            for half in range(2):
                fobj.write(f"{1.7e9 + 0.1 * k + 0.05 * half:.2f},{lat:.9f},"
                           f"{lon:.9f},{height + 5.0 * half:.1f},0.0\n")
    track = rc.gps_track(rc.read_csv(path))
    assert 8 == len(track['time'])
    np.testing.assert_allclose(track['z'], np.array(heights) - 230.0,
                               atol=1e-9)
    # A log without the channel has no height.
    bare = str(tmp_path / 'bare.csv')
    _write_gps_log(bare, positions)
    assert rc.gps_track(rc.read_csv(bare))['z'] is None


def test_gps_track_drops_repeated_positions_and_reads_degrees(tmp_path):
    positions = _circle((24.1, 120.9), 300.0, 12)
    path = str(tmp_path / 'held.csv')
    _write_gps_log(path, positions, repeat=5)
    track = rc.gps_track(rc.read_csv(path))
    # One point for each position, at the time of its first row.
    assert 12 == len(track['time'])
    np.testing.assert_allclose(track['time'], 0.5 * np.arange(12),
                               atol=1e-6)
    np.testing.assert_allclose(np.hypot(track['x'], track['y']), 300.0,
                               atol=0.01)
    # A position without a unit is in degrees.
    bare = str(tmp_path / 'bare.csv')
    _write_gps_log(bare, positions, units=False)
    other = rc.gps_track(rc.read_csv(bare))
    np.testing.assert_allclose(other['x'], track['x'], atol=1e-6)
    np.testing.assert_allclose(other['y'], track['y'], atol=1e-6)


def test_gps_track_needs_positions(tmp_path):
    bare = str(tmp_path / 'bare.csv')
    with open(bare, 'w') as fobj:
        fobj.write("timestamp,lateral_acc\nunix time,G\n,calc\n"
                   "1.0,0.0\n1.1,0.0\n")
    with pytest.raises(ValueError, match="no GPS position"):
        rc.gps_track(rc.read_csv(bare))
    path = str(tmp_path / 'one.csv')
    _write_gps_log(path, [(24.1, 120.9)], repeat=4)
    with pytest.raises(ValueError, match="fewer than two"):
        rc.gps_track(rc.read_csv(path))


def test_driver_channels_sparse_sources_and_laps(tmp_path):
    path = tmp_path / 'driver.csv'
    path.write_text(
        'timestamp,lap_number,speed,speed,speed,lateral_acc,steering_angle,'
        'yaw_rate,brake_pressure,accelerator_pos,gear,rpm,wheel_speed_fl\n'
        's,,m/s,km/h,m/s,G,deg,deg/s,kPa,%,,rpm,m/s\n'
        ',,calc,100: gps,200: canbus,canbus,canbus,canbus,canbus,'
        'canbus,canbus,canbus,canbus\n'
        '12,2,1,36,20,-1,-90,-180,100,50,3,4000,21\n'
        '10,1,1,36,10,1,90,180,200,25,2,3000,11\n'
        '11,1,1,36,,2,,,300,,2,,\n'
        '11,1,1,36,99,9,9,9,9,9,9,9,9\n'
        '13,2,1,36,30,3,0,0,400,75,4,5000,31\n')
    result = rc.driver_channels(rc.read_csv(path))
    np.testing.assert_equal(result['time'], [0, 1, 2, 3])
    assert result['laps'] == [(1, 0.0, 1.0), (2, 2.0, 3.0)]
    assert result['sources']['speed'] == '200: canbus'
    values = result['data']
    np.testing.assert_equal(values['speed'], [10, np.nan, 20, 30])
    np.testing.assert_allclose(values['lateral_acc'],
                               np.array([1, 2, -1, 3], dtype='float64')
                               * rc.STANDARD_GRAVITY)
    np.testing.assert_allclose(values['steering'],
                               [np.pi / 2, np.nan, -np.pi / 2, 0])
    np.testing.assert_allclose(values['z_rate'], [np.pi, np.nan, -np.pi, 0])
    np.testing.assert_equal(values['brake_pressure'],
                            [200000, 300000, 100000, 400000])
    np.testing.assert_equal(values['accelerator_pos'], [25, np.nan, 50, 75])
    np.testing.assert_equal(values['gear'], [2, 2, 3, 4])
    np.testing.assert_equal(values['rpm'], [3000, np.nan, 4000, 5000])
    np.testing.assert_equal(values['wheel_speed_fl'], [11, np.nan, 21, 31])
    assert 'brake_pos' not in values


def test_complementary_rows_share_a_timestamp_but_conflicts_do_not(tmp_path):
    path = tmp_path / 'split.csv'
    path.write_text('time (s),speed (m/s),brake_pos (%),lap_number,'
                    'lateral_acc (G),latitude,longitude\n'
                    '1,11,0,1,1,24.1,120\n'
                    '0,10,,1,,24,\n0,,50,1,,,\n0,,,,0,,120\n'
                    '1,99,100,2,2,25,120\n')
    log = rc.read_csv(path)
    result = rc.driver_channels(log)
    np.testing.assert_equal(result['time'], [0., 1.])
    np.testing.assert_equal(result['data']['speed'], [10., 11.])
    np.testing.assert_equal(result['data']['brake_pos'], [50., 0.])
    assert result['laps'] == [(1, 0., 1.)]
    assert any("complementary" in note for note in result['notes'])
    np.testing.assert_equal(rc.vehicle_motion(log)['ay'],
                            [0., rc.STANDARD_GRAVITY])
    np.testing.assert_equal(rc.gps_track(log)['time'], [0., 1.])
    assert np.isnan(log['data'][2][1])


def test_single_speed_reading_kept_beside_a_usable_source(tmp_path):
    path = tmp_path / 'speeds.csv'
    path.write_text('timestamp,speed,speed,gear\n'
                    's,km/h,m/s,\n,CAN,GPS,CAN\n'
                    '0,72,10,4\n1,,10,\n2,,10,\n')
    driver = rc.driver_channels(rc.read_csv(path))
    assert driver['sources']['speed'] == 'GPS'
    np.testing.assert_equal(driver['data']['speed'], [10, 10, 10])
    np.testing.assert_equal(driver['data']['gear'], [4, np.nan, np.nan])
    can = rc.select_speed(driver, 1)
    assert can['sources']['speed'] == 'CAN'
    assert can['units']['speed'] == 'km/h'
    np.testing.assert_equal(can['data']['speed'], [20, np.nan, np.nan])
    np.testing.assert_equal(driver['data']['speed'], [10, 10, 10])


def test_position_columns_use_the_same_working_receiver(tmp_path):
    path = tmp_path / 'gps.csv'
    path.write_text('timestamp,latitude,latitude,longitude,longitude\n'
                    's,deg,deg,deg,deg\n,device,GPS,device,GPS\n'
                    '0,,24,110,120\n1,,24.001,111,120.001\n')
    track = rc.gps_track(rc.read_csv(path))
    assert track['source'] == 'GPS'
    np.testing.assert_equal(track['time'], [0., 1.])
    assert track['x'][1] - track['x'][0] == pytest.approx(101.58, abs=.1)


def test_bad_position_and_another_receivers_height_are_not_used(tmp_path):
    path = tmp_path / 'receivers.csv'
    path.write_text('timestamp,latitude,longitude,latitude,longitude,'
                    'altitude\ns,deg,deg,deg,deg,m\n'
                    ',GPS1,GPS1,GPS2,GPS2,GPS1\n'
                    '0,999,120,24,120,2\n1,24,222,24.001,120.001,3\n')
    track = rc.gps_track(rc.read_csv(path))
    assert track['source'] == 'GPS2'
    assert track['z'] is None
    assert track['x'][1] - track['x'][0] == pytest.approx(101.58, abs=.1)


def test_driver_channels_rejects_bad_optional_units_and_falls_back(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text(
        'time,speed,speed,speed,brake_pos,clutch_pos,distance_traveled,'
        'accuracy,wheel_speed_rr,lateral_acc\n'
        's,mph,m/s,knots,,%,m,m,km/h,G\n'
        ',calc,100: gps,200: canbus,canbus,canbus,gps,gps,canbus,calc\n'
        '1,5,4,9,0.5,20,10,2,36,1\n'
        '2,6,5,10,0.6,30,20,3,72,2\n')
    log = rc.read_csv(path)
    result = rc.driver_channels(log)
    assert result['sources']['speed'] == '100: gps'
    np.testing.assert_equal(result['data']['speed'], [4, 5])
    np.testing.assert_equal(result['data']['wheel_speed_rr'], [10, 20])
    assert 'brake_pos' not in result['data']
    assert any('unsupported unit' in note for note in result['notes'])
    assert any('unknown scaling' in note for note in result['notes'])
    assert result['laps'] == []
    assert rc.vehicle_motion(log)['ay'].size == 2


def test_replay_uses_a_usable_measured_source_before_calc(tmp_path):
    path = tmp_path / 'sources.csv'
    path.write_text('timestamp,speed,speed,speed,lateral_acc,lateral_acc\n'
                    's,m/s,m/s,km/h,bad,m/s^2\n'
                    ',100: calc,101: gps,200: canbus,gyro,canbus\n'
                    '1,12,14,36,2,3\n1,12,14,36,2,3\n2,12,,54,4,5\n')
    log = rc.read_csv(path)
    motion = rc.vehicle_motion(log)
    assert motion['sources']['speed'] == '200: canbus'
    assert motion['sources']['lateral_acc'] == 'canbus'
    np.testing.assert_equal(motion['speed'], [10., 15.])
    np.testing.assert_equal(motion['ay'], [3., 5.])
    assert any('using 200: canbus' in note for note in motion['notes'])
    preferred = rc.vehicle_motion(log, prefer_source='calc')
    np.testing.assert_equal(preferred['speed'], [12., 12.])


def test_driver_channels_distinguish_gps_from_other_device_rates(tmp_path):
    path = tmp_path / 'rates.csv'
    path.write_text('timestamp,device_update_rate,device_update_rate,'
                    'brake_pressure\ns,Hz,Hz,bar\n,calc,100: gps,CAN\n'
                    '0,100,1,2\n0,100,1,3\n1,100,1,4\n')
    result = rc.driver_channels(rc.read_csv(path))
    np.testing.assert_equal(result['data']['gps_rate'], [1, 1])
    np.testing.assert_equal(result['data']['brake_pressure'], [2e5, 4e5])
    assert result['units']['brake_pressure'] == 'bar'
    assert '1 duplicate' in result['notes'][0]


def test_driver_keeps_missing_pedals_and_warns_about_the_clock(tmp_path):
    path = tmp_path / 'pedals.csv'
    path.write_text('time,accelerator_pos (%),brake_pos (%),gear\n'
                    '0,inf,0,2\n,90,90,1\nnan,90,90,1\n0.1,30,-inf,3\n')
    result = rc.driver_channels(rc.read_csv(path))
    np.testing.assert_equal(result['data']['accelerator_pos'], [np.nan, 30])
    np.testing.assert_equal(result['data']['brake_pos'], [0, np.nan])
    assert any("Skipped 2" in note for note in result['notes'])
    assert any("assuming seconds" in note for note in result['notes'])


@pytest.mark.parametrize('header', [
    'time (s),speed (km/h),gear\n',
    'timestamp,speed,gear\ns,km/h,\n',
])
def test_bad_first_timestamp_is_not_a_units_or_sources_row(tmp_path, header):
    path = tmp_path / 'start.csv'
    path.write_text(header + ',18,1\n1,36,2\n2,54,3\n')
    driver = rc.driver_channels(rc.read_csv(path))
    np.testing.assert_equal(driver['data']['speed'], [10., 15.])
    assert driver['sources']['speed'] == ''
    assert 'Skipped 1' in driver['notes'][0]


def test_unscaled_acceleration_is_disclosed_in_replay(tmp_path):
    path = tmp_path / 'unknown.csv'
    path.write_text('time,lateral_acc\n0,2\n1,3\n')
    log = rc.read_csv(path)
    assert 'lateral_acc' not in rc.driver_channels(log)['data']
    motion = rc.vehicle_motion(log)
    np.testing.assert_equal(motion['ay'], [2., 3.])
    notes = ' '.join(motion['notes'])
    assert 'assuming seconds' in notes
    assert 'lateral_acc: no unit, assuming m/s^2' in notes


def test_rejects_a_file_without_a_time_header():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'x.csv')
        with open(path, 'w', newline='') as fobj:
            csv.writer(fobj).writerows([['a', 'b'], ['1', '2']])
        with pytest.raises(ValueError):
            rc.read_csv(path)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
