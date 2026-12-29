"""Offscreen tests for the driver command plot."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tracklab.tools.driver_plot import DriverPlot  # noqa: E402
from tracklab.tools import driver_plot  # noqa: E402


@pytest.fixture
def plot():
    app = QApplication.instance() or QApplication([])
    widget = DriverPlot()
    widget.resize(505, 120)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def commands():
    return {
        "time_s": np.array([2, 2.003, 2.006, 2.009], dtype="float64"),
        "throttle": np.array([0.9, 0, 1, 0], dtype="float64"),
        "brake": np.array([0.9, 1, 0, 1], dtype="float64"),
        "steer_rad": np.radians([90, -10, 0, 10]),
    }


def test_seek_alignment_and_cursor(plot):
    plot.set_commands(commands())
    found = []
    plot.seek.connect(found.append)
    frame = plot.frame()
    assert frame.left() == 90 and frame.right() == 465
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=QPoint(0, 30))
    QTest.mousePress(plot, Qt.MouseButton.LeftButton, pos=QPoint(215, 30))
    QTest.mouseMove(plot, QPoint(465, 30))
    QTest.mouseRelease(plot, Qt.MouseButton.LeftButton, pos=QPoint(465, 30))
    assert found == [0, 1, 3]
    before = plot.grab().toImage()
    paths = plot.paths
    plot.set_index(2)
    assert plot.grab().toImage() != before
    assert plot.paths is paths


def test_interval_steps_and_disabled_hides_data(plot):
    empty = plot.grab().toImage()
    data = commands()
    plot.set_commands(data)
    data["throttle"][:] = 0.5
    image = plot.grab().toImage()
    assert image != empty
    # Each sample owns the preceding interval, including the last one.
    gas = plot.paths[0]
    assert gas.elementAt(0).y == 27
    assert gas.elementAt(2).y == 3
    assert gas.elementAt(4).y == 27
    brake = plot.paths[1]
    assert brake.elementAt(2).y == 59
    assert plot.steer_scale == pytest.approx(10)
    plot.setEnabled(False)
    assert plot.grab().toImage() == empty
    found = []
    plot.seek.connect(found.append)
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=QPoint(300, 30))
    assert not found
    plot.setEnabled(True)
    assert plot.grab().toImage() == image


def test_new_commands_replace_old_paths(plot):
    plot.set_commands(commands())
    before = plot.grab().toImage()
    data = commands()
    data["throttle"][1:] = 0.25
    data["brake"][1:] = 0
    plot.set_commands(data)
    assert plot.grab().toImage() != before
    assert plot.paths[1].elementAt(0).y == 59


def test_steering_scale_labels_fit_and_align(plot, monkeypatch):
    data = commands()
    data["steer_rad"][1:] = np.radians([-55, 0, 55])
    plot.set_commands(data)
    labels = []
    lines = []

    class RecordingPainter(QPainter):
        def drawText(self, rect, flags, text):
            labels.append((rect, flags, text))
            return super().drawText(rect, flags, text)

        def drawLine(self, start, end):
            lines.append((start, end, self.pen().style()))
            return super().drawLine(start, end)

    monkeypatch.setattr(driver_plot, "QPainter", RecordingPainter)
    plot.grab()
    scale = next(item for item in labels if item[2] == "+/-55.0")
    zero = next(item for item in labels if item[2] == "0")
    frame = plot.frame()
    assert scale[0].left() >= 0 and scale[0].right() < frame.left()
    assert zero[0].left() > frame.right() and zero[0].right() <= plot.width()
    assert zero[0].center().y() == frame.top() + 80
    assert zero[1] & Qt.AlignmentFlag.AlignVCenter
    assert any(start.x() == frame.left() and end.x() == frame.right()
               and start.y() == end.y() == zero[0].center().y()
               and style == Qt.PenStyle.DashLine
               for start, end, style in lines)
    metrics = plot.fontMetrics()
    for rect, _, text in labels:
        assert metrics.horizontalAdvance(text) <= rect.width()
        assert metrics.boundingRect(text).height() <= rect.height()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
