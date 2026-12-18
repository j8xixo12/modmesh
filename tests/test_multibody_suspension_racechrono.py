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
    fixes = np.cumsum(rng.uniform(1.0, 3.0, t.size))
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
    # The GPS rates come from the fixes: the sign checks agree.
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


def test_rejects_a_file_without_a_time_header():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'x.csv')
        with open(path, 'w', newline='') as fobj:
            csv.writer(fobj).writerows([['a', 'b'], ['1', '2']])
        with pytest.raises(ValueError):
            rc.read_csv(path)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
