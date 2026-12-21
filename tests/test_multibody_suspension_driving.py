# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Driving comparisons on uneven samples, independent of GPS and MBS."""

import numpy as np
import pytest

from solvcon.multibody.suspension import driving
from solvcon.multibody.suspension import racechrono as rc


def test_time_loss_on_shared_distance(tmp_path):
    path = tmp_path / 'laps.csv'
    path.write_text('time (s),lap_number,speed (m/s),distance_traveled (m)\n'
                    '5,2,10,40\n5.5,2,10,44\n6,2,10,48\n'
                    '7,3,5,49\n7.5,3,5,52\n8.5,3,5,54\n9.5,3,5,58\n')
    driver = rc.driver_channels(rc.read_csv(path))
    a, b = [driving.lap(driver, span) for span in driver['laps']]
    np.testing.assert_equal(a['time'], [0., .5, 1.])
    assert b['start'] == 2.
    np.testing.assert_equal(a['distances']['distance_traveled'], [0, 4, 8])
    assert a['distance_difference'] == pytest.approx(-.2)
    assert any("-2.0 m (-20.0%)" in note for note in a['notes'])
    x, dt = driving.time_delta(a, b)
    np.testing.assert_equal(x, [0., 2.5, 5., 7.5, 10.])
    np.testing.assert_allclose(dt, x / 10)
    np.testing.assert_equal(driving.time_delta(b, a)[1], -dt)
    np.testing.assert_equal(driving.time_delta(b, b)[1], 0.)
    s, dt = driving.time_delta(a, b, 'distance_traveled')
    assert s[-1] == 8.
    assert dt[-1] == pytest.approx(1.25)


@pytest.mark.parametrize('sources', [',CAN,GPS,', ',CAN,CAN,'])
def test_compare_speed_integrals_only_from_the_same_column(tmp_path, sources):
    path = tmp_path / 'sources.csv'
    path.write_text('timestamp,speed,speed,distance_traveled\n'
                    f's,m/s,m/s,m\n{sources}\n'
                    '0,10,9,0\n0.5,10,9,5\n1,10,9,10\n')
    driver = rc.driver_channels(rc.read_csv(path))
    a = driving.lap(driver)
    b = driving.lap(rc.select_speed(driver, 1))
    assert a['sources']['speed'] == 'CAN'
    with pytest.raises(ValueError, match="same speed source"):
        driving.time_delta(a, b)
    np.testing.assert_equal(driving.time_delta(a, b, 'distance_traveled')[1],
                            0.)


def test_sparse_speed_and_irregular_pedal_samples(tmp_path):
    path = tmp_path / 'sparse.csv'
    path.write_text('time (s),speed (m/s),brake_pos (%),brake_pressure (kPa),'
                    'longitudinal_acc (G),accelerator_pos (%)\n'
                    '0,10,50,0,-0.8,0\n0.25,,20,30,-0.7,0\n'
                    '1,6,0,0,-0.9,100\n1.5,6,0,0,0,90\n')
    driver = rc.driver_channels(rc.read_csv(path))
    lap = driving.lap(driver)
    assert np.isnan(lap['data']['speed'][1])
    np.testing.assert_allclose(lap['distances']['speed'], [0, 2.375, 8, 11])
    assert lap['pedals']['brake_pos'] == (1., 1.5)
    assert lap['pedals']['accelerator_pos'] == (.5, 1.5)
    assert 'zero in 1/2' in lap['notes'][0]
    assert any("interpolates" in note for note in lap['notes'])
    assert driving.consistency(driver) is None


def test_pedal_coverage_excludes_bad_readings_and_long_gaps(tmp_path):
    path = tmp_path / 'pedal.csv'
    path.write_text('time (s),brake_pos (%),throttle_position (%)\n'
                    '0,80,100\n0.2,110,100\n0.5,0,100\n0.6,60,100\n'
                    '2,50,100\n2.2,0,100\n')
    record = rc.driver_channels(rc.read_csv(path))
    lap = driving.lap(record)
    assert 'accelerator_pos' not in lap['data']
    np.testing.assert_equal(lap['data']['throttle_pos'], 100)
    assert lap['pedals']['brake_pos'] == pytest.approx((.2, .3))


def test_one_second_samples_count_toward_lap_and_pedal_time(tmp_path):
    path = tmp_path / 'slow.csv'
    path.write_text('time (s),lap_number,speed (m/s),brake_pos (%)\n'
                    '0,1,10,0\n1,1,10,0\n1.22,2,10,30\n2.22,2,10,0\n'
                    '3.22,3,10,0\n4.22,3,10,0\n5,4,10,0\n5.5,4,10,0\n')
    driver = rc.driver_channels(rc.read_csv(path))
    lap = driving.lap(driver, driver['laps'][1])
    assert not lap['notes']
    np.testing.assert_allclose(lap['distances']['speed'], [0., 10.])
    assert lap['pedals']['brake_pos'] == pytest.approx((1., 1.))
    stats = driving.consistency(driver)
    assert stats is not None and stats['count'] == 2


@pytest.mark.parametrize('speed', [
    [np.nan, 1, 2, 3], [1, 1, 2, np.nan], [1, np.nan, np.nan, 2],
    [1, 0, 0, 2], [10, -1, 10, 12],
])
def test_unusable_distance_keeps_raw_time(speed):
    driver = {'time': np.arange(4, dtype='float64') * .5,
              'data': {'speed': np.array(speed, dtype='float64'),
                       'distance_traveled': np.array([0, 1, 0, 2],
                                                     dtype='float64')}}
    lap = driving.lap(driver)
    np.testing.assert_equal(lap['time'], driver['time'])
    assert not lap['distances']
    with pytest.raises(ValueError, match='both laps'):
        driving.time_delta(lap, lap)


def test_consistency_excludes_file_edges_and_gaps():
    time = np.r_[np.arange(7, dtype='float64'), 10., 11., 12.]
    speed = np.ones_like(time, dtype='float64')
    driver = {'time': time, 'data': {'speed': speed},
              'laps': [(1, 0, 1), (2, 2, 3), (3, 4, 6),
                       (4, 6, 10), (5, 11, 12)]}
    assert driving.consistency(driver) == {
        'count': 2, 'median': 1.5, 'mad': .5}
    gap = driving.lap(driver, driver['laps'][3])
    assert 'Time gap' in gap['notes'][0]
    assert not gap['distances']
    assert 'incomplete' in driving.lap(driver, driver['laps'][0])['notes'][0]


def test_missing_lap_markers_do_not_make_fast_laps(tmp_path):
    path = tmp_path / 'fragment.csv'
    path.write_text('time (s),lap_number,brake_pos (%)\n'
                    '0,,0\n1,1,0\n2,1,10\n3,,20\n4,1,0\n5,1,0\n'
                    '6,2,0\n7,2,0\n8,2,0\n9,,0\n')
    driver = rc.driver_channels(rc.read_csv(path))
    assert [span[0] for span in driver['laps']] == [1, 1, 2]
    for span in driver['laps'][:2]:
        part = driving.lap(driver, span)
        assert any("fragment" in note for note in part['notes'])
    assert driving.consistency(driver) is None


def test_gap_across_a_lap_change_leaves_both_spans_uncertain(tmp_path):
    path = tmp_path / 'gap.csv'
    path.write_text('time (s),lap_number,speed (m/s)\n'
                    '0,1,12\n1,2,12\n1.5,2,12\n4,3,13\n4.5,3,13\n'
                    '5,4,13\n6,4,13\n7,5,11\n8,5,11\n9,6,11\n')
    driver = rc.driver_channels(rc.read_csv(path))
    assert driving.consistency(driver) == {
        'count': 2, 'median': 1., 'mad': 0.}
    for span in driver['laps'][:2]:
        part = driving.lap(driver, span)
        assert any("fragment" in note for note in part['notes'])
        assert part['time'][-1] == .5


@pytest.mark.parametrize('markers, count', [
    ('0 1 1 - 1 2 2 3 3 4', 2),
    ('0 1 1 - - 2 2 3 3 4', 0),
    ('0 1 1 0 1 2 2 3 3 4', 2),
])
def test_consistency_excludes_partial_laps(tmp_path, markers, count):
    path = tmp_path / 'fragment.csv'
    rows = [f"{t},{n.replace('-', '')},10"
            for t, n in enumerate(markers.split())]
    path.write_text("time (s),lap_number,speed (m/s)\n" + "\n".join(rows))
    driver = rc.driver_channels(rc.read_csv(path))
    assert driver['laps'][0] == (1, 1., 2.)
    part = driving.lap(driver, driver['laps'][0])
    assert any("fragment" in note for note in part['notes'])
    stats = driving.consistency(driver)
    if count:
        assert stats == {'count': count, 'median': 1., 'mad': 0.}
    else:
        assert stats is None

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
