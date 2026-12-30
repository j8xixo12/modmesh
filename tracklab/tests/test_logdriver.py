"""Verify measured inputs separately from forward vehicle response."""

from dataclasses import replace
import math
import threading

import numpy as np
import pytest

from tracklab import calibrated, logdriver, vehicle
from tracklab.tests.logsample import samples, wheel_samples, write


def _log(tmp_path, rows=None):
    return logdriver.read(write(tmp_path / 'synthetic.csv', rows))


def test_elapsed_time_duplicates_hold_and_launch(tmp_path):
    rows = list(samples())
    rows[5][9] = 67
    rows.insert(5, [*rows[5][:9], 90, *rows[5][10:]])
    rows[7][2] = '12.020400'
    log = _log(tmp_path, rows)
    assert log.duration == 3
    assert log.bounds(0.02, 0.1) == (0.0204, 0.0996)
    assert log.clock[2] == 20400
    assert len(log.clock) == 301
    s = logdriver.select(log, 0, 0.251)
    assert s.skip == 0
    assert s.duration == 0.246
    assert s.speed == 20
    assert s.rpm == calibrated.launch_rpm(20, 3)
    assert [c['throttle'] for c in s.controls[:5]] == [
        0.4, 0.4, 0.67, 0.67, 0.4]
    assert s.controls[0] == dict(steer=0, clutch=1, gear=3, throttle=0.4,
                                 brake=0)
    assert not log.clock.flags.writeable
    assert not log.data['steering_angle'].flags.writeable


def test_pilot_bounds_map_between_samples_without_looking_ahead(tmp_path):
    rows = list(samples(6))
    rows[5][2] = '12.011000'
    rows[5][9] = 65
    log = _log(tmp_path, rows)
    assert log.bounds(0.005, 0.010) == (0.0055, 0.010)
    assert log.bounds(0.01, 0.010) == (0.011, 0.009)
    assert log.bounds(0.010001, 0.010)[0] == 0.011001
    assert log.bounds(0.015, 0.05) == (0.0155, 0.0495)
    before = logdriver.select(log, *log.bounds(0.009999, 0.012))
    at = logdriver.select(log, *log.bounds(0.010, 0.012))
    assert before.controls[0]['throttle'] == 0.4
    assert at.controls[0]['throttle'] == 0.65


def test_pilot_keeps_first_timestamp_and_can_keeps_last_elapsed(tmp_path):
    rows = list(samples(5))
    rows.insert(5, [*rows[4]])
    rows[5][0] = '1700000000.001'
    rows[5][9] = 55
    rows.insert(7, [*rows[6]])
    rows[7][2] = '12.010900'
    rows[7][9] = 80
    log = _log(tmp_path, rows)
    assert log.bounds(0, 0.001) == (0, 0)
    assert log.bounds(0.001, 0.009) == (0, 0.010)
    assert log.bounds(0.010, 0.010) == (0.010, 0.010)
    assert len(log.clock) == 6
    seg = logdriver.select(log, 0, 0.018)
    assert [cmd['throttle'] for cmd in seg.controls] == [0.55, 0.55, 0.8]


def test_repeated_last_timestamp_cannot_hide_an_outside_end(tmp_path):
    rows = list(samples(5))
    rows.append([*rows[-1]])
    rows[-1][2] = '12.040500'
    log = _log(tmp_path, rows)
    assert log.duration == 0.0405
    assert log.bounds(0.01, 0.03) == (0.01, 0.03)
    outside = log.bounds(0.01, 0.030001)
    assert outside == (0.01, 0.030501)
    with pytest.raises(ValueError, match='beyond the log'):
        logdriver.select(log, *outside)


def test_pilot_uses_relative_timestamps_and_millisecond_units(tmp_path):
    rows = list(samples(4))
    rows[4][0] = '1700000000.0000007'
    rows[6][0] = '1700000000.0200003'
    rows[6][2] = '12.020400'
    first = float(rows[6][0]) - float(rows[4][0])
    log = _log(tmp_path, rows)
    assert log.bounds(first, 0.006)[0] == 0.0204
    rows[2][0] = 'ms'
    for i, row in enumerate(rows[4:]):
        row[0] = 1700000000000 + 10 * i
    assert _log(tmp_path, rows).bounds(0, 0.020) == (0, 0.0204)
    rows[2][0] = 'min'
    with pytest.raises(ValueError, match='timestamp unit'):
        _log(tmp_path, rows)


def test_pilot_prefers_measured_elapsed_time_to_calculated_stamp(tmp_path):
    rows = list(samples(5))
    rows[3][0] = 'calc'
    rows[5][2] = '12.010500'
    assert _log(tmp_path, rows).bounds(0.01, 0.02) == (0.01, 0.02)


def test_shift_uses_previous_integer_gear_and_real_clutch(tmp_path):
    rows = list(samples())
    for row, gear, pedal in zip(rows[9:12], (3.2, 3.8, 4), (10, 100, 25)):
        row[11:13] = gear, pedal
    s = logdriver.select(_log(tmp_path, rows), 0, 0.3)
    assert [(c['gear'], c['clutch']) for c in s.controls[8:13]] == [
        (3, 1), (3, 0.9), (3, 0), (3, 0), (4, 0.75)]
    assert s.gear_age_us == 26000


def test_corner_preroll_and_optional_overlays(tmp_path):
    log = _log(tmp_path)
    seg = logdriver.select(log, 0.65, 0.6)
    assert 0.35 < seg.preroll <= 0.65
    assert seg.controls[0]['brake'] == 0
    assert seg.controls[seg.skip // 2]['brake'] == 0.18
    assert seg.controls[seg.skip // 2]['steer'] > 0
    gps, measured = logdriver.overlays(log, seg)
    assert gps is not None
    np.testing.assert_allclose(gps[:, 0], np.arange(201, dtype='f8') * 0.06)
    np.testing.assert_allclose(gps[:, 1], 0, atol=1e-9)
    assert measured['specific_y'][0] > 0
    assert measured['yaw_rate'][0] > 0
    np.testing.assert_array_equal(measured['speed'], 72)
    rows = list(samples())
    for row in rows[1:]:
        del row[13:]
        del row[3:7]
    other = _log(tmp_path, rows)
    assert logdriver.select(other, 0.65, 0.6) == seg
    gps, measured = logdriver.overlays(other, seg)
    assert gps is None
    assert list(measured) == ['speed']


def test_wheel_observations_are_only_four_wheel_statistics(tmp_path):
    rows = wheel_samples()
    log = _log(tmp_path, rows)
    segment = logdriver.select(log, 0, 0.3)
    _, measured = logdriver.overlays(log, segment)
    ticks = np.arange(101, dtype='float64') * 0.003
    np.testing.assert_allclose(measured['wheel_mean'], 72)
    np.testing.assert_allclose(measured['wheel_min'], 3.6 * (17 + ticks))
    np.testing.assert_allclose(measured['wheel_max'], 3.6 * (23 - ticks))
    assert not any(k.startswith('wheel_speed') for k in measured)

    for row in rows[4:]:
        row[-4:] = reversed(row[-4:])
    permuted = _log(tmp_path, rows)
    assert logdriver.select(permuted, 0, 0.3) == segment
    _, other = logdriver.overlays(permuted, segment)
    for key, values in measured.items():
        np.testing.assert_allclose(other[key], values)

    rows[8][-1] = ''
    partial = _log(tmp_path, rows)
    _, other = logdriver.overlays(partial, segment)
    assert not any(k.startswith('wheel_') for k in other)
    assert 'speed' in other
    rows[8][-1] = 23
    rows[1][-1] = rows[1][-2]
    _, other = logdriver.overlays(_log(tmp_path, rows), segment)
    assert not any(k.startswith('wheel_') for k in other)


def test_north_crossing_uses_short_arc_and_rejects_invalid_gps(tmp_path):
    rows = list(samples())
    for i, row in enumerate(rows[4:]):
        row[3], row[4] = row[4], 0
        row[5] = 1 if i else 359
    log = _log(tmp_path, rows)
    segment = logdriver.select(log, 0.005, 0.3)
    gps, _ = logdriver.overlays(log, segment)
    assert gps is not None
    np.testing.assert_allclose(gps[-1], [6, 0], atol=1e-10)
    for row, column, value in ((4, 5, -1), (4, 5, 361), (5, 3, ''),
                               (9, 4, 99), (6, 4, 190)):
        saved = rows[row][column]
        rows[row][column] = value
        other = _log(tmp_path, rows)
        assert logdriver.select(other, 0.005, 0.3) == segment
        gps, measured = logdriver.overlays(other, segment)
        assert gps is None and 'speed' in measured
        rows[row][column] = saved


def test_one_minute_limit_and_millisecond_timestamp_roundoff(tmp_path):
    rows = list(samples(6002))
    rows[6004][2] = '72.000400'
    log = _log(tmp_path, rows)
    assert log.bounds(0, 60) == (0, 60)
    segment = logdriver.select(log, 0, 60)
    assert segment.duration == 60 and len(segment.controls) == 10000
    with pytest.raises(ValueError, match='60 s'):
        logdriver.select(log, 0, 60.000001)
    with pytest.raises(ValueError, match='format 3'):
        _log(tmp_path, [['Format', '2'], *rows[1:]])


def test_one_minute_cap_cannot_hide_an_outside_timestamp(tmp_path):
    rows = list(samples(6001))
    rows[-1][0] = '1700000059.999900'
    rows[-1][2] = '72.000400'
    log = _log(tmp_path, rows)
    assert log.bounds(0, 59.999900) == (0, 60)
    outside = log.bounds(0, 60)
    assert outside == (0, 60.000500)
    with pytest.raises(ValueError, match='beyond the log'):
        logdriver.select(log, *outside)


def test_stale_preroll_and_no_eligible_launch_within_twelve_seconds(tmp_path):
    rows = list(samples(1401))
    for row in rows[30:]:
        row[8] = 30
    log = _log(tmp_path, rows)
    assert logdriver.select(log, 12.259999, 0.3).preroll == 12
    with pytest.raises(ValueError, match='rolling launch'):
        logdriver.select(log, 12.26, 0.3)
    del rows[34:45]
    with pytest.raises(ValueError, match='Pre-roll CAN'):
        logdriver.select(_log(tmp_path, rows), 0.6, 0.3)


@pytest.mark.parametrize('line,index,value,message', [
    (3, 7, 'gps', 'speed'),
    (2, 8, 'rad', 'steering_angle'),
    (1, 9, 'throttle_pos', 'accelerator_pos'),
    (1, 10, 'something_else', 'brake_pos'),
    (1, 11, 'something_else', 'gear'),
    (1, 12, 'something_else', 'clutch_pos'),
    (8, 0, 1700000000.055, 'disagree'),
    (8, 2, '12.0400001', 'microsecond'),
    (8, 2, 'inf', 'elapsed'),
    (8, 8, 'nan', 'steering_angle'),
    (8, 9, 101, 'accelerator_pos'),
    (8, 10, -5, 'brake_pos'),
    (8, 11, 0, 'forward gear'),
    (8, 12, '', 'clutch_pos'),
    (8, 8, 350, 'rack travel'),
    (4, 7, 1, 'rolling launch'),
    (4, 7, 89, 'rolling launch'),
    (4, 10, 3, 'rolling launch'),
    (4, 12, 15, 'rolling launch'),
    (4, 8, 30, 'rolling launch'),
])
def test_bad_signal_or_launch(tmp_path, line, index, value, message):
    rows = list(samples())
    rows[line][index] = value
    with pytest.raises(ValueError, match=message):
        logdriver.select(_log(tmp_path, rows), 0, 0.21)


def test_stale_signals_and_reversed_clock(tmp_path):
    rows = list(samples())
    rows[7], rows[8] = rows[8], rows[7]
    with pytest.raises(ValueError, match='backwards'):
        _log(tmp_path, rows)
    rows = list(samples())
    del rows[6:15]
    with pytest.raises(ValueError, match='60 ms'):
        logdriver.select(_log(tmp_path, rows), 0, 0.3)
    rows = list(samples())
    for row in rows[5:17]:
        row[11] = 3.2
    with pytest.raises(ValueError, match='100 ms'):
        logdriver.select(_log(tmp_path, rows), 0, 0.3)


def test_source_change_and_unsupported_bounds(tmp_path):
    log = _log(tmp_path)
    for start, length in ((-1, 1), (0, 0.005), (0, 61), (2.5, 0.51)):
        with pytest.raises(ValueError):
            logdriver.select(log, start, length)
    log.path.write_text('replaced')
    with pytest.raises(ValueError, match='CSV changed'):
        logdriver.select(log, 0, 0.5)
    with pytest.raises(InterruptedError):
        logdriver.read(write(log.path), cancel=lambda: True)


def test_source_replaced_while_reading_is_rejected(tmp_path):
    path = write(tmp_path / 'first.csv', samples(600))
    other = write(tmp_path / 'replacement.csv')

    def replace_once():
        if other.exists():
            other.replace(path)
        return False

    with pytest.raises(ValueError, match='CSV changed'):
        logdriver.read(path, cancel=replace_once)
    assert logdriver.read(path).duration == 3


def test_cold_model_and_axle_curves_leave_research_defaults_alone():
    m = calibrated.MODEL
    assert m.full_load_scale == 0.8475529917385493
    assert m.max_brake == 3200.8565169384788
    assert (m.pressure_time, m.release_time) == (0.02, 0.08)
    assert m.rack_gain == -0.007724450424969948
    assert m.stations == 3 and m.thermal and m.dry_compound and m.rim
    assert m.effective_radius and m.tire_c == 25 and m.cold_kpa == 200
    assert m.substeps == 24 and not m.schur and not m.scalar
    radius = 0.3 / math.cos(math.radians(2))
    assert calibrated.nominal_radii() == pytest.approx((radius,) * 4)
    for front, mu, b in ((True, 1.4953040453097413, 18.64608895605619),
                         (False, 1.5848776381190275, 23.65808163418407)):
        tire = calibrated.tire_spec(front)['curve']
        assert tire.lateral['mu'] == tire.longitudinal['mu'] == mu
        assert math.isclose(tire.lateral['stiffness'], b, rel_tol=1e-14)
        assert vehicle.tire_spec(front=front)['curve'].lateral['mu'] == 1
    assert vehicle.Setup().max_brake == 5000


def test_native_pair_captures_both_holds_and_same_initial_state(tmp_path):
    rows = list(samples())
    for row in rows[4:]:
        row[8] = float(row[8]) - 10
    seg = logdriver.select(_log(tmp_path, rows), 0, 0.12)
    a, b = calibrated.compare(seg, vehicle.Suspension(front_spring=1.25))
    keys = ('steer_rad', 'throttle', 'brake', 'gear', 'clutch')
    for key in keys:
        expected = [cmd['steer' if key == 'steer_rad' else key]
                    for cmd in seg.controls]
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key][1:], np.repeat(expected, 2))
    np.testing.assert_allclose(a['time_s'], np.arange(41, dtype='f8') * 0.003)
    assert a['yaw_rate_rad_s'][-1] > 0
    for key in ('position_m', 'rpy_rad', 'fz_n', 'tread_c', 'tire_kpa'):
        np.testing.assert_array_equal(a[key][0], b[key][0])
        assert not np.array_equal(a[key], b[key])
    with pytest.raises(InterruptedError):
        calibrated.compare(seg, vehicle.Suspension(), cancel=lambda: True)


@pytest.mark.parametrize('field', vehicle.ALIGNMENT_LIMITS)
def test_alignment_changes_response_with_same_controls(tmp_path, field):
    rows = list(samples())
    for row in rows[4:]:
        row[8] = float(row[8]) - 10
    seg = logdriver.select(_log(tmp_path, rows), 0, 0.12)
    a, b = calibrated.compare(seg, vehicle.Suspension(**{field: 0.25}))
    for key in ('steer_rad', 'throttle', 'brake', 'gear', 'clutch'):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ('position_m', 'rpy_rad'):
        np.testing.assert_array_equal(a[key][0], b[key][0])
    for car in (a, b):
        assert abs(car['engine_rpm'][0] - seg.rpm) < 1e-9
    assert np.max(abs(a['fy_n'] - b['fy_n'])) > 0.01


def test_pair_advances_concurrently_and_reports_completed_frames(
        tmp_path, monkeypatch):
    seg = logdriver.select(_log(tmp_path), 0, 0.078)
    caller = threading.current_thread()
    ready = threading.Barrier(2, timeout=5)
    runner = calibrated._TRACK.Runner
    step = runner.step
    completed = {}
    reports = []

    def advance(car, **command):
        ready.wait()
        sample = step(car, **command)
        completed[threading.current_thread()] = sample['time']
        return sample

    def report(frame, total):
        assert threading.current_thread() is caller
        if frame:
            assert len(completed) == 2
            for stamp in completed.values():
                assert stamp == pytest.approx(frame * vehicle.PERIOD)
        reports.append((frame, total))

    monkeypatch.setattr(runner, 'step', advance)
    calibrated.compare(seg, vehicle.Suspension(), progress=report)
    assert reports == [(0, 26), (25, 26), (26, 26)]
    assert all(t is caller or not t.is_alive() for t in completed)


@pytest.mark.parametrize('fail_in_worker', [True, False])
def test_either_car_failure_stops_the_pair(
        tmp_path, monkeypatch, fail_in_worker):
    seg = logdriver.select(_log(tmp_path), 0, 0.06)
    caller = threading.current_thread()
    ready = threading.Barrier(2, timeout=5)
    runner = calibrated._TRACK.Runner
    step = runner.step
    started = []
    reports = []

    def advance(car, **command):
        thread = threading.current_thread()
        started.append(thread)
        ready.wait()
        if (thread is not caller) == fail_in_worker:
            raise RuntimeError('step failed')
        return step(car, **command)

    monkeypatch.setattr(runner, 'step', advance)
    with pytest.raises(RuntimeError, match='step failed'):
        calibrated.compare(seg, vehicle.Suspension(),
                           progress=lambda frame, total: reports.append(frame))
    assert reports == [0]
    assert len(started) == 2
    assert all(t is caller or not t.is_alive() for t in started)


def test_equal_rates_and_preroll_preserve_all_publications(tmp_path):
    rows = list(samples())
    for row in rows[7:]:
        row[8] = float(row[8]) - 32
    seg = logdriver.select(_log(tmp_path, rows), 0.09, 0.03)
    assert seg.skip > 0
    a, b = calibrated.compare(seg, vehicle.Suspension())
    assert len(a['time_s']) == 11
    assert a['time_s'][0] == pytest.approx(seg.preroll)
    for key, values in a.items():
        np.testing.assert_array_equal(values, b[key])
    full, _ = calibrated.compare(replace(seg, skip=0), vehicle.Suspension())
    for key, values in full.items():
        np.testing.assert_array_equal(a[key], values[seg.skip:])


def test_half_rates_increase_body_motion_during_synthetic_turn(tmp_path):
    seg = logdriver.select(_log(tmp_path), 0, 1.2)
    rates = vehicle.Suspension(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    a, b = calibrated.compare(seg, rates)
    for key in ('time_s', 'steer_rad', 'throttle', 'brake', 'clutch', 'gear'):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ('rpy_rad', 'travel_m', 'fz_n'):
        np.testing.assert_array_equal(a[key][0], b[key][0])
    for axis in (0, 1):
        peak_a, peak_b = (np.max(np.abs(car['rpy_rad'][:, axis]))
                          for car in (a, b))
        assert peak_b > peak_a
    assert np.max(np.abs(b['travel_m'])) > np.max(np.abs(a['travel_m']))


@pytest.mark.parametrize('axle', ('front', 'rear'))
@pytest.mark.parametrize('part', ('spring', 'damper', 'bar'))
@pytest.mark.parametrize('factor', (0.35, 1.75))
def test_each_adjustment_reaches_the_native_car(tmp_path, axle, part, factor):
    rows = list(samples(12))
    for row in rows[5:]:
        row[8] = -42
    seg = logdriver.select(_log(tmp_path, rows), 0, 0.078)
    rates = vehicle.Suspension(**{f'{axle}_{part}': factor})
    a, b = calibrated.compare(seg, rates)
    wheel = 0 if axle == 'front' else 2
    assert abs(a['fz_n'][-1, wheel] - b['fz_n'][-1, wheel]) > 1e-4
    np.testing.assert_array_equal(a['position_m'][0], b['position_m'][0])
    np.testing.assert_array_equal(a['steer_rad'], b['steer_rad'])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
