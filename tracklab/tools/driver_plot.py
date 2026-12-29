"""Aligned driver command history for the paired telemetry viewer."""

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class DriverPlot(QWidget):
    """Show interval commands and request a row when the plot is clicked."""

    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(120)
        self.clear()

    def clear(self):
        self.time = None
        self.index = 0
        self.paths = ()
        self.steer_scale = 1.0
        self.update()

    def frame(self):
        return QRectF(90, 10, max(1, self.width() - 130), 100)

    def set_commands(self, arrays):
        self.time = np.asarray(arrays["time_s"], dtype="float64").copy()
        self.time -= self.time[0]
        values = [np.asarray(arrays[name], dtype="float64").copy()
                  for name in ("throttle", "brake", "steer_rad")]
        values[2] = np.degrees(values[2])
        self.steer_scale = max(1.0, float(np.max(np.abs(values[2][1:]))))
        self.paths = tuple(self._path(value, lane)
                           for lane, value in enumerate(values))
        self.index = 0
        self.update()

    def _path(self, values, lane):
        path = QPainterPath()
        for i in range(1, len(self.time)):
            x0 = self.time[i - 1] / self.time[-1]
            x1 = self.time[i] / self.time[-1]
            if lane < 2:
                y = lane * 32 + 27 - 24 * float(values[i])
            else:
                y = 80 - 12 * float(values[i]) / self.steer_scale
            if i == 1:
                path.moveTo(x0, y)
            else:
                path.lineTo(x0, y)
            path.lineTo(x1, y)
        return path

    def set_index(self, index):
        if self.time is not None:
            self.index = max(0, min(int(index), len(self.time) - 1))
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101c29"))
        if not self.isEnabled() or self.time is None:
            return
        frame = self.frame()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#405265"), 1))
        for y in (0, 32, 64, 96):
            painter.drawLine(QPointF(frame.left(), frame.top() + y),
                             QPointF(frame.right(), frame.top() + y))
        painter.setPen(QPen(QColor("#708497"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(frame.left(), frame.top() + 80),
                         QPointF(frame.right(), frame.top() + 80))
        for y, text, color in (
            (0, "Gas %", "#59d6c0"), (32, "Brake %", "#ff9f80"),
            (64, "Steer deg", "#9dcfff"),
        ):
            painter.setPen(QColor(color))
            painter.drawText(QRectF(0, frame.top() + y, 84, 16),
                             Qt.AlignmentFlag.AlignRight, text)
        painter.setPen(QColor("#b7c8d6"))
        for y, text in ((16, "0-100"), (48, "0-100"),
                        (80, f"+/-{self.steer_scale:.1f}")):
            painter.drawText(QRectF(0, frame.top() + y, 84, 16),
                             Qt.AlignmentFlag.AlignRight, text)
        painter.drawText(QRectF(frame.right() + 4, frame.top() + 72, 32, 16),
                         Qt.AlignmentFlag.AlignLeft
                         | Qt.AlignmentFlag.AlignVCenter, "0")
        painter.save()
        painter.setClipRect(frame.adjusted(-1, -1, 1, 1))
        painter.translate(frame.left(), frame.top())
        painter.scale(frame.width(), 1)
        for path, color in zip(self.paths, ("#59d6c0", "#ff9f80",
                                            "#9dcfff")):
            pen = QPen(QColor(color), 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.restore()
        x = (frame.left() + frame.width() * self.time[self.index]
             / self.time[-1])
        painter.setPen(QPen(QColor("#e5eef6"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))

    def _seek(self, event):
        if self.time is None or not self.isEnabled():
            return
        frame = self.frame()
        fraction = max(0.0, min(1.0, (event.position().x() - frame.left())
                                / frame.width()))
        target = fraction * self.time[-1]
        index = min(int(np.searchsorted(self.time, target)),
                    len(self.time) - 1)
        if index and target - self.time[index - 1] < self.time[index] - target:
            index -= 1
        self.seek.emit(index)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._seek(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
