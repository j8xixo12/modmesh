# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Hand-marked GPS gates on synthetic laps."""

import numpy as np
import pytest

from solvcon.multibody.suspension import corners, racechrono as rc


def _session(tmp_path, other, offset=4., accuracy=1., speed=0):
    path = tmp_path / 'corners.csv'
    rows = ['timestamp,lap_number,latitude,longitude,speed,speed,accuracy,'
            'brake_pos,steering,throttle_pos,longitudinal_acc',
            's,,rad,rad,m/s,m/s,m,%,deg,%,m/s2',
            ',,GPS,GPS,CAN,GPS,GPS,CAN,CAN,CAN,CAN']
    for n, points in enumerate(([0, 1], range(0, 90, 10), other, [0, 1]), 1):
        for i, x in enumerate(points):
            y = offset if n == 3 else 0.
            brake = 50 if 2 <= i <= 4 else 0
            steer = [0, 0, 5, 12, 6, 14, 8, 0, 0][i % 9]
            rows.append(f"{(len(rows) - 3) / 2},{n},{y / rc.EARTH_RADIUS},"
                        f"{x / rc.EARTH_RADIUS},{10 + abs(i - 4)},25,"
                        f"{accuracy},{brake},{steer},{50 if i >= 6 else 0},"
                        f"{-brake / 10}")
    path.write_text('\n'.join(rows))
    return corners.Session(rc.read_csv(path), 2, speed)


def test_marked_times_and_spread(tmp_path):
    session = _session(tmp_path, range(0, 89, 8))
    out = session.compare([1, 4, 7], [1, 2, 3, 4])
    assert set(out['excluded']) == {1, 4}
    assert out['rows'][2] == pytest.approx({
        'Entry': .5, 'Apex': 2., 'Exit': 3.5, 'Segment (s)': 3.,
        'Brake onset (s)': .5, 'Release (s)': 2., 'Trail proxy (s)': 1.,
        'Peak -ax (m/s2)': 5., 'Minimum (m/s)': 10., 'Exit (m/s)': 13.,
        'Throttle pickup (s)': 2.5, 'Corrections': 1})
    other = out['rows'][3]
    assert other['Entry'] == pytest.approx(.625)
    assert other['Apex'] == pytest.approx(2.5)
    assert other['Exit'] == pytest.approx(4.375)
    assert other['Exit (m/s)'] == pytest.approx(14.75)
    assert other['Apex left (m)'] == pytest.approx(4)
    assert out['line_range']['Apex left (m)'] == pytest.approx(2)
    assert out['spread']['Segment (s)'] == pytest.approx((2, 3.375, .375))


@pytest.mark.parametrize('accuracy', [3, '', 0])
def test_unresolved_line_and_selected_speed(tmp_path, accuracy):
    session = _session(tmp_path, range(0, 90, 10), accuracy=accuracy, speed=1)
    out = session.compare([1, 4, 7], [3, 3])
    assert list(out['rows']) == [3]
    assert out['rows'][3]['Minimum (m/s)'] == 25.
    assert 'Apex left (m)' not in out['rows'][3]
    assert not session.compare([1, 4, 7], [2, 3])['line_range']
    assert not out['spread']


@pytest.mark.parametrize('points,reason', [
    ([0, 10, 20, 45, 30, 60, 80], 'ambiguous'),
    ([80, 70, 40, 20, 0], 'reverse'),
    ([0, 10, 20, 30, 40, 50], 'no crossing'),
])
def test_unreliable_alignment(tmp_path, points, reason):
    session = _session(tmp_path, points)
    out = session.compare([1, 4, 7], [3])
    assert reason in out['excluded'][3]
    assert not out['rows']
    with pytest.raises(ValueError, match="in order"):
        session.compare([4, 1, 7], [2])
    with pytest.raises(ValueError, match="interior"):
        session.compare([0, 1, 7], [2])


def test_gate_overlap_before_crossing():
    path = np.array([(-5, -16), (0, -16), (0, 16), (-5, 16), (-5, 0),
                     (5, 0)], dtype='float64')
    gate = np.zeros(2, dtype='float64'), np.array([1., 0.], dtype='float64')
    time = np.arange(len(path), dtype='float64')
    with pytest.raises(ValueError, match="ambiguous"):
        corners._crossing(path, time, gate)


@pytest.mark.parametrize('wheel,expected', [
    ([0, 10], .5), ([-10, 0], .5), ([-10, 10], .5), ([15, -5], .5),
    ([5, 5], 1.), ([0, 0], 0.),
])
def test_trail_interpolates_steering(wheel, expected):
    lap = {'time': np.arange(3, dtype='float64'), 'data': {
        'steering': np.radians([*wheel, 0]),
        'brake_pos': np.array([80, 0, 0], dtype='float64')}}
    row = corners._metrics(lap, (0, 1, 2))
    assert row['Trail proxy (s)'] == pytest.approx(expected)


def test_channel_gap_and_uncertain_reference(tmp_path):
    session = _session(tmp_path, range(0, 90, 10))
    session.laps[3]['data']['speed'][3:6] = np.nan
    session.laps[3]['data']['steering'][3:6] = np.nan
    out = session.compare([1, 4, 7], [2, 3])
    assert 'Exit (m/s)' not in out['rows'][3]
    assert 'Trail proxy (s)' not in out['rows'][3]
    assert 'Minimum (m/s)' not in out['spread']
    session.paths[2][-1] = session.paths[2][2]
    with pytest.raises(ValueError, match="Reference Apex: ambiguous"):
        session.compare([1, 4, 6], [3])


def test_curved_path_and_wrong_order(tmp_path):
    session = _session(tmp_path, range(0, 90, 10))
    angles = np.linspace(0., np.pi, 9, dtype='float64')
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    session.paths[2] = 50 * circle
    session.paths[3] = 45 * circle
    out = session.compare([1, 4, 7], [2, 3])
    assert out['rows'][3]['Apex left (m)'] == pytest.approx(5.)
    assert out['rows'][3]['Segment (s)'] == pytest.approx(3.)
    session.paths[3] = circle[[3, 4, 5, 0, 1, 2, 6, 7, 8]] * 45
    out = session.compare([1, 4, 7], [3])
    assert 'wrong gate order' in out['excluded'][3]


def test_missing_fixes_and_repeated_lap_numbers(tmp_path):
    path = tmp_path / 'gap.csv'
    rows = ['time (s),lap_number,latitude (deg),longitude (deg)']
    for n in [1, 2, 3, 4, 3, 5]:
        for i in range(9):
            lat = '' if n == 4 and i == 4 else '0'
            rows.append(f'{len(rows)},{n},{lat},{i / 10000}')
    path.write_text('\n'.join(rows))
    log = rc.read_csv(path)
    session = corners.Session(log, 2)
    assert list(session.laps) == [2]
    assert 'fragment' in session.excluded[3]
    assert 'gap' in session.excluded[4]
    with pytest.raises(ValueError, match='boundary'):
        corners.Session(log, 1)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
