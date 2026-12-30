# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Live-window tests of the aligned chassis path plot."""

import numpy as np
import pytest

from solvcon import pilot, testing

if pilot.enable:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QImage, QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    from solvcon.apps.suspension._pathplot import PathPlot
else:
    pytest.skip("Pilot unavailable", allow_module_level=True)


@pytest.fixture
def plot():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.resize(500, 400)
    widget = PathPlot(parent)
    widget.resize(260, 150)
    parent.show()
    app.processEvents()
    yield widget
    parent.close()
    app.processEvents()


def _render(plot):
    image = QImage(plot.size(), QImage.Format.Format_RGB32)
    plot.render(image)
    return image


def _view(plot):
    return plot._projection(plot._frame())


def _sample_position(plot, index, trace=0):
    return _view(plot).map(QPointF(*plot._paths[trace][index]))


def _wheel(plot, point, ticks):
    event = QWheelEvent(
        point, plot.mapToGlobal(point), QPoint(), QPoint(0, 120 * ticks),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(plot, event)
    assert event.isAccepted()


@testing.requires_live_window
def test_fit_direction_scale_and_resize(plot):
    a = np.array([[10, 5], [12, 7], [14, 9]], dtype="float64")
    b = a + [1, -1]
    gps = a + [0, -2]
    plot.set_paths(a, b, gps)
    assert plot.minimumWidth() <= 270 and plot.minimumHeight() <= 160
    start = _sample_position(plot, 0)
    delta = _sample_position(plot, 1) - start
    assert delta.x() == pytest.approx(-delta.y())
    assert delta.x() > 0
    offset = _sample_position(plot, 0, 1) - start
    assert offset.x() == pytest.approx(delta.x() / 2)
    assert offset.y() == pytest.approx(delta.x() / 2)
    assert _sample_position(plot, 0, 2).y() - start.y() == pytest.approx(
        delta.x())
    scale = _view(plot).m11()
    plot.resize(480, 380)
    assert _view(plot).m11() > scale
    for trace in range(3):
        for index in (0, 2):
            assert plot._frame().contains(_sample_position(plot, index, trace))


@testing.requires_live_window
def test_seek_on_segments_and_drag_between_traces(plot):
    a = np.array([[0, 0], [5, 0], [10, 0]], dtype="float64")
    plot.set_paths(a, a + [0, 3], a + [0, -3])
    button = Qt.MouseButton.LeftButton
    sought = []
    plot.seek.connect(sought.append)
    gap = (_sample_position(plot, 1) + _sample_position(plot, 1, 1)) / 2
    QTest.mouseClick(plot, button, pos=gap.toPoint())
    assert sought == []

    start = _sample_position(plot, 0, 1)
    end = _sample_position(plot, 1, 1)
    segment = (start + 3 * end) / 4
    QTest.mousePress(plot, button, pos=segment.toPoint())
    QTest.mouseMove(plot, _sample_position(plot, 2, 2).toPoint())
    QTest.mouseRelease(plot, button, pos=segment.toPoint())
    assert sought == [1, 2]
    plot.clear()
    plot.set_index(20)
    QTest.mouseClick(plot, button, pos=segment.toPoint())
    assert sought == [1, 2]


@testing.requires_live_window
def test_zoom_is_cursor_anchored_and_double_click_fits(plot):
    x = np.linspace(0, 100, 20001, dtype="float64")
    a = np.column_stack((x, np.zeros_like(x, dtype="float64")))
    b = a.copy()
    b[:, 1] += 0.01
    plot.set_paths(a, b)
    start = _sample_position(plot, 8700)
    _wheel(plot, start, 34)
    zoomed = _sample_position(plot, 8700)
    assert zoomed.x() == pytest.approx(start.x())
    assert zoomed.y() == pytest.approx(start.y())
    amber = _sample_position(plot, 8700, 1)
    assert zoomed.y() - amber.y() > 10
    plot.set_index(8700)
    image = _render(plot)
    assert image.pixelColor(amber.toPoint()).name() == "#ffbd75"
    assert image.pixelColor(zoomed.toPoint() + QPoint(6, 0)).name() == (
        "#70baff")
    assert image.pixelColor(zoomed.toPoint() + QPoint(30, 0)).name() == (
        "#70baff")
    QTest.mouseDClick(plot, Qt.MouseButton.LeftButton, pos=start.toPoint())
    assert zoomed.y() - _sample_position(plot, 8700, 1).y() < 1


@testing.requires_live_window
def test_coincident_markers_and_lines_and_invalid_replacement(plot):
    still = np.full((5, 2), [12, -5], dtype="float64")
    plot.set_paths(still, still, still)
    plot.set_index(100)
    center = _sample_position(plot, 4).toPoint()
    image = _render(plot)
    assert image.pixelColor(center).name() == "#ffbd75"
    assert image.pixelColor(center + QPoint(6, 0)).name() == "#70baff"
    gray = image.pixelColor(center + QPoint(10, 0))
    assert (gray.red(), gray.green(), gray.blue()) == pytest.approx(
        (146, 158, 170), abs=20
    )
    sought = []
    plot.seek.connect(sought.append)
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=center)
    assert sought == [4]

    straight = np.array([[0, 0], [10, 0]], dtype="float64")
    plot.set_paths(straight, straight)
    with pytest.raises(ValueError, match="finite aligned"):
        plot.set_paths(straight, np.full((2, 2), np.nan, dtype="float64"))
    with pytest.raises(ValueError, match="finite aligned"):
        plot.set_paths(straight, straight, still)
    end = _sample_position(plot, 1)
    image = _render(plot)
    colors = {
        image.pixelColor(x, int(end.y())).name()
        for x in range(int(end.x()) - 50, int(end.x()) - 15)
    }
    assert {"#70baff", "#ffbd75"} <= colors


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
