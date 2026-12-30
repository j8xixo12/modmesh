# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Synthetic GPS and plot selections on the same CAN clock."""

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension._logsegment import SegmentPage
    from tracklab import logdriver
    from tracklab.tests.logsample import samples, write
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def page():
    app = QApplication.instance() or QApplication([])
    widget = SegmentPage()
    widget.resize(1000, 500)
    widget.gps.resize(620, 320)
    widget.show()
    widget.gps.show()
    app.processEvents()
    yield widget
    widget.gps.close()
    widget.close()
    app.processEvents()


def _map_at(canvas, seconds):
    point = canvas._sample(round(seconds * 1e6))
    return canvas._projection().map(QPointF(*point)).toPoint()


def _plot_at(plot, seconds):
    rect = plot._lineplot_rect()
    x = plot._mapper(rect)(seconds, plot.limits().ymin).x()
    return QPointF(x, rect.center().y()).toPoint()


def _drag(widget, start, end, mods=Qt.KeyboardModifier.NoModifier):
    button = Qt.MouseButton.LeftButton
    QTest.mousePress(widget, button, mods, start)
    QTest.mouseMove(widget, end)
    QTest.mouseRelease(widget, button, mods, end)


@testing.requires_live_window
def test_bidirectional_selection_and_handles(page, tmp_path):
    rows = list(samples())
    for i, row in enumerate(rows[204:]):
        row[4] = rows[4 + i][4]
    log = logdriver.read(write(tmp_path / 'overlapping-laps.csv', rows))
    page.set_log(log, 0, 0, None)
    canvas = page.gps._map
    assert 'Choose a specific lap' in page.gps.status.text()
    _drag(canvas, _map_at(canvas, 0.2), _map_at(canvas, 0.4))
    assert page.length.value() == 0
    page.lap.setCurrentIndex(2)
    assert page.lap.currentData() == (200, 301)
    _drag(canvas, _map_at(canvas, 2.20), _map_at(canvas, 2.45))
    assert page.start.value() == pytest.approx(2.20, abs=0.004)
    assert page.length.value() == pytest.approx(0.25, abs=0.004)
    assert page.run.isEnabled()
    start = page.start.value()
    end = start + page.length.value()
    _drag(canvas, _map_at(canvas, end), _map_at(canvas, 2.65))
    assert page.start.value() == start
    assert page.start.value() + page.length.value() == pytest.approx(
        2.65, abs=0.004)

    for modifiers in (Qt.KeyboardModifier.NoModifier,
                      Qt.KeyboardModifier.ShiftModifier):
        _drag(page.hand, _plot_at(page.hand, 2.32),
              _plot_at(page.hand, 2.53), modifiers)
        assert page.length.value() == pytest.approx(0.21, abs=0.007)
        assert canvas.interval[0] == round(page.start.value() * 1e6)
        assert page.lap.currentIndex() == 2
    end = page.start.value() + page.length.value()
    _drag(page.pedals, _plot_at(page.pedals, page.start.value()),
          _plot_at(page.pedals, 2.37))
    assert page.start.value() == pytest.approx(2.37, abs=0.004)
    assert page.start.value() + page.length.value() == pytest.approx(end)
    page.length.setValue(0.1)
    assert canvas.interval[1] - canvas.interval[0] == 100000
    page.gps.color.setCurrentIndex(1)
    canvas.render(QImage(canvas.size(), QImage.Format.Format_RGB32))


@testing.requires_live_window
def test_crossing_requires_a_time_reference(page, tmp_path):
    rows = list(samples(count=101))
    # Two diagonals cross at CAN 0.160 and 0.800 s.
    corners = np.array([[-10, -10], [10, 10], [-10, 10], [10, -10]],
                       dtype='float64')
    ticks = [0, 32, 64, 96]
    for i, row in enumerate(rows[4:]):
        east, north = (np.interp(i, ticks, corners[:, j]) for j in (0, 1))
        row[3], row[4] = np.rad2deg([north / 6371000, east / 6371000])
    page.set_log(logdriver.read(write(tmp_path / 'crossing.csv', rows)),
                 0, 0, None)
    canvas = page.gps._map
    cross = _map_at(canvas, 0.16)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=cross)
    assert 'Ambiguous GPS hit: 0.16' in page.gps.status.text()
    _drag(canvas, _map_at(canvas, 0.73), cross)
    assert page.start.value() == pytest.approx(0.73, abs=0.004)
    assert page.start.value() + page.length.value() == pytest.approx(
        0.8, abs=0.004)


@testing.requires_live_window
@pytest.mark.parametrize('missing', [None, 'gap', 'bearing', 'gps'])
def test_result_clock_and_missing_gps(page, tmp_path, missing):
    rows = list(samples())
    for i, row in enumerate(rows[4:]):
        if missing == 'gps' or missing == 'gap' and i == 58:
            row[3] = row[4] = ''
        if missing == 'bearing':
            row[5] = ''
    log = logdriver.read(write(tmp_path / 'results.csv', rows))
    page.set_log(log, 0.55, 0.063, 'Synthetic')
    segment = page.segment
    assert segment.preroll > 0
    assert segment.duration == pytest.approx(0.06)
    ticks = np.arange(21, dtype='float64') * 0.003
    aa = np.column_stack((20 * ticks + 5, np.zeros_like(ticks)))
    bb = aa + np.column_stack((ticks, ticks))
    yaw = np.zeros((len(ticks), 3), dtype='float64')
    speed = np.full(len(ticks), 20, dtype='float64')
    a = {'time': ticks, 'position': aa, 'start_s': segment.preroll,
         'rpy': yaw, 'speed': speed}
    b = {'time': ticks, 'position': bb, 'rpy': yaw, 'speed': speed + 1}
    gps = np.column_stack((20 * ticks, np.zeros_like(ticks)))
    page.gps.set_results(a, b, gps, segment.start_us)
    canvas = page.gps._map
    sought = []
    page.gps.seek.connect(sought.append)
    page.gps.max_gap.click()
    assert sought == [20]
    assert '0.610000 s' in page.gps.max_gap.text()
    page.gps.set_index(20)
    assert canvas.time_us == 610000
    assert page.hand.cursor == page.pedals.cursor == 0.61
    assert '+0.060 m along, +0.060 m left' in page.gps.metrics.text()
    assert 'Exit B-A: +3.60 km/h' in page.gps.metrics.text()
    page.gps.set_index(0)
    assert canvas.time_us == 550000
    assert page.hand.cursor == page.pedals.cursor == 0.55
    assert bool(canvas.paths) == (missing is None)
    if missing == 'gap':
        assert 'GPS gaps' in page.gps.status.text()
        assert canvas._sample(580000) is None
    elif missing == 'gps':
        assert 'GPS unavailable' in page.gps.status.text()
    elif missing is None:
        np.testing.assert_allclose(canvas.paths[1][0],
                                   canvas._sample(550000))
        np.testing.assert_allclose(canvas.paths[2][-1] - canvas.paths[1][-1],
                                   [0.06, 0.06])
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=_map_at(canvas, 0.58))
        assert sought[-1] == 10
    page.length.setValue(0.066)
    assert not canvas.paths and not len(canvas.result_clock)
    assert page.gps.max_gap.isHidden() and page.run.isEnabled()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
