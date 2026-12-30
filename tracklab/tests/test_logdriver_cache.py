"""Exercise the calibrated A cache with synthetic RaceChrono input."""

from dataclasses import replace
import threading

import numpy as np
import pytest

from tracklab import calibrated, logdriver, vehicle
from tracklab.tests.logsample import samples, write


@pytest.fixture
def selection(tmp_path):
    rows = list(samples())
    for row in rows[7:]:
        row[8] = float(row[8]) - 32
    log = logdriver.read(write(tmp_path / 'synthetic.csv', rows))
    segment = logdriver.select(log, 0.09, 0.03)
    assert segment.skip > 0
    return log, segment


def test_b_only_hit_matches_parallel_replay(selection, monkeypatch):
    log, segment = selection
    rates = vehicle.Suspension(front_spring=1.25, front_toe=0.25)
    expected = calibrated.compare(segment, rates)
    runner = calibrated._TRACK.Runner
    step = runner.step
    callers = []
    events = []
    both = threading.Barrier(2, timeout=5)

    def advance(car, **command):
        callers.append(threading.current_thread())
        if not events[0][1]:
            both.wait()
        return step(car, **command)

    def report(hit):
        events.append(('hit', hit))

    def progress(frame, total):
        events.append(('frame', frame, total))

    monkeypatch.setattr(runner, 'step', advance)
    cache = logdriver.ACache()
    first, _ = logdriver.compare(log, segment, vehicle.Suspension(),
                                 cache=cache, report=report, progress=progress)
    assert len(set(callers)) == 2
    assert len(callers) == 4 * len(segment.controls)
    miss_progress = events[1:]
    assert events[0] == ('hit', False)
    first['speed_m_s'][:] = -1
    first.clear()

    callers.clear()
    events.clear()
    actual = logdriver.compare(log, segment, rates, cache=cache,
                               report=report, progress=progress)
    assert events == [('hit', True), *miss_progress]
    assert set(callers) == {threading.current_thread()}
    assert len(callers) == 2 * len(segment.controls)
    for cold, warm in zip(expected, actual, strict=True):
        assert cold.keys() == warm.keys()
        for name in cold:
            np.testing.assert_array_equal(cold[name], warm[name])

    actual[0]['speed_m_s'][:] = -2
    again, _ = logdriver.compare(log, segment, rates, cache=cache)
    np.testing.assert_array_equal(expected[0]['speed_m_s'], again['speed_m_s'])


@pytest.mark.parametrize('change', [
    'lap', 'start', 'span', 'preroll', 'command', 'speed', 'rpm', 'thermal',
    'integrator', 'calibration', 'program', 'path', 'version', 'content',
])
def test_a_inputs_invalidate(selection, tmp_path, monkeypatch, change):
    log, segment = selection
    path = log.path
    if change == 'content':
        version = log.version
        monkeypatch.setattr(logdriver, 'file_version', lambda stat: version)
    elif change == 'path':
        other = tmp_path / 'other.csv'
        other.hardlink_to(path)
        log = logdriver.read(path)

    cache = logdriver.ACache()
    reports = []
    rates = vehicle.Suspension()
    lap = (0, 200)
    logdriver.compare(log, segment, rates, cache=cache, lap=lap,
                      report=reports.append)
    if change == 'lap':
        lap = (0, len(log.clock))
    elif change == 'start':
        segment = replace(segment, start_us=segment.start_us + 1)
    elif change == 'span':
        segment = logdriver.select(log, 0.09, 0.030001)
    elif change == 'preroll':
        segment = replace(segment, skip=segment.skip - 2)
    elif change == 'command':
        first, *rest = segment.controls
        segment = replace(segment, controls=(dict(first, throttle=0.3),
                                             *rest))
    elif change in ('speed', 'rpm'):
        segment = replace(segment, **{change: getattr(segment, change) + 0.1})
    elif change in ('thermal', 'integrator'):
        model = (replace(calibrated.MODEL, tire_c=26) if change == 'thermal'
                 else replace(calibrated.MODEL, substeps=12))
        monkeypatch.setattr(calibrated, 'MODEL', model)
    elif change == 'calibration':
        monkeypatch.setattr(calibrated, 'MU', calibrated.MU - 0.01)
    elif change == 'program':
        original = calibrated.compare

        def compare(*args, **kwargs):
            return original(*args, **kwargs)

        monkeypatch.setattr(calibrated, 'compare', compare)
    elif change == 'path':
        log = logdriver.read(other)
    else:
        rewritten = tmp_path / 'rewritten.csv'
        contents = path.read_bytes()
        if change == 'content':
            # Change only the BOM; the parser still sees the same rows.
            contents = contents.removeprefix(b'\xef\xbb\xbf')
        rewritten.write_bytes(contents)
        rewritten.replace(path)
        log = logdriver.read(path)

    logdriver.compare(log, segment, rates, cache=cache, lap=lap,
                      report=reports.append)
    logdriver.compare(log, segment, rates, cache=cache, lap=lap,
                      report=reports.append)
    assert reports == [False, False, True]


def test_cancel_and_failure_do_not_publish(selection, monkeypatch):
    log, segment = selection
    cache = logdriver.ACache()
    reports = []
    rates = vehicle.Suspension()
    cancelled = False
    fail = False
    runner = calibrated._TRACK.Runner
    step = runner.step

    def advance(car, **command):
        if fail:
            raise RuntimeError('synthetic step failure')
        return step(car, **command)

    def progress(frame, total):
        nonlocal cancelled
        cancelled = frame == total

    monkeypatch.setattr(runner, 'step', advance)
    with pytest.raises(InterruptedError):
        logdriver.compare(log, segment, rates, cache=cache,
                          cancel=lambda: cancelled, progress=progress,
                          report=reports.append)
    fail = True
    with pytest.raises(RuntimeError, match='synthetic step failure'):
        logdriver.compare(log, segment, rates, cache=cache,
                          report=reports.append)
    fail = False
    logdriver.compare(log, segment, rates, cache=cache, report=reports.append)
    assert reports == [False, False, False]

    cancelled = False
    with pytest.raises(InterruptedError):
        logdriver.compare(log, segment, rates, cache=cache,
                          cancel=lambda: cancelled, progress=progress,
                          report=reports.append)
    fail = True
    with pytest.raises(RuntimeError, match='synthetic step failure'):
        logdriver.compare(log, segment, rates, cache=cache,
                          report=reports.append)
    fail = False
    logdriver.compare(log, segment, rates, cache=cache, report=reports.append)
    assert reports[3:] == [True, True, True]


def test_stale_source_is_rejected_during_a_hit(selection):
    log, segment = selection
    cache = logdriver.ACache()
    rates = vehicle.Suspension()
    logdriver.compare(log, segment, rates, cache=cache)
    reports = []

    def progress(frame, total):
        if frame == total:
            write(log.path)

    with pytest.raises(ValueError, match='CSV changed'):
        logdriver.compare(log, segment, rates, cache=cache, progress=progress,
                          report=reports.append)
    assert reports == [True]
    with pytest.raises(ValueError, match='CSV changed'):
        logdriver.compare(log, segment, rates, cache=cache,
                          report=reports.append)
    assert reports == [True]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
