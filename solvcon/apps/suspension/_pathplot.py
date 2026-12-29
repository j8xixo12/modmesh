# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""An equal-scale plan view of aligned chassis replay paths."""

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform,
)
from PySide6.QtWidgets import QWidget


_BACKGROUND = QColor("#101c29")
_TEXT = QColor("#c1ced9")
_GRID = QColor("#25394a")
_FRAME = QColor("#405265")
_A = QColor("#59d6c0")
_B = QColor("#ffbd75")
_GPS = QColor("#929eaa")
_TRACES = (
    ("A", _A, 3.4, Qt.PenStyle.SolidLine),
    ("B", _B, 1.7, Qt.PenStyle.DashLine),
    ("GPS", _GPS, 5.0, Qt.PenStyle.SolidLine),
)
_HIT_PIXELS = 9
_MAX_ZOOM = 16384


class PathPlot(QWidget):
    """Show and scrub aligned chassis paths in the local heading frame."""

    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(260, 150)
        self.setToolTip("Click or drag near a path to seek. "
                        "Scroll to zoom; double-click to fit.")
        self._paths = ()
        self._curves = ()
        self._radius = 1.0
        self._span = np.zeros(2, dtype="float64")
        self._index = 0
        self._dragging = False
        self.fit()

    def set_paths(self, a, b, gps=None):
        """Set aligned (N, 2) arrays in metres, with x forward and y left."""
        paths = (a, b) if gps is None else (a, b, gps)
        for path in paths:
            if (not isinstance(path, np.ndarray) or path.ndim != 2
                    or path.shape != a.shape or path.shape[1] != 2
                    or len(path) < 2 or path.dtype.kind not in "iuf"
                    or not np.isfinite(path).all()):
                raise ValueError("expected finite aligned (N, 2) paths, N>=2")

        paths = tuple(path.astype("float64", copy=False) for path in paths)
        low = np.min([path.min(axis=0) for path in paths], axis=0)
        high = np.max([path.max(axis=0) for path in paths], axis=0)
        # A shared normalization keeps painter coordinates near unity.
        center = 0.5 * low + 0.5 * high
        half_span = np.maximum(center - low, high - center)
        radius = max(float(half_span.max()), 1e-9) if half_span.any() else 1.0
        self._paths = tuple((path - center) / radius for path in paths)
        self._radius = radius
        self._span = (high - center) / radius + (center - low) / radius
        self._curves = tuple(self._curve(path) for path in self._paths)
        self._index = 0
        self._dragging = False
        self.fit()

    def clear(self):
        """Remove all paths and reset zoom and playback position."""
        self._paths = ()
        self._curves = ()
        self._index = 0
        self._dragging = False
        self.fit()

    def set_index(self, i):
        """Show the current shared sample, clamped to the loaded range."""
        if self._paths:
            index = min(max(int(i), 0), len(self._paths[0]) - 1)
            if index != self._index:
                self._index = index
                self.update()

    def fit(self):
        """Fit all paths without changing the current sample."""
        self._center = QPointF()
        self._zoom = 1.0
        self.update()

    @staticmethod
    def _curve(path):
        curve = QPainterPath()
        curve.addPolygon(QPolygonF([QPointF(x, y) for x, y in path]))
        return curve

    @staticmethod
    def _pen(trace):
        _, color, width, style = _TRACES[trace]
        pen = QPen(color, width, style)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        return pen

    def _frame(self):
        return QRectF(10, 27, self.width() - 20, self.height() - 61)

    def _projection(self, frame):
        width, height = frame.width() - 28, frame.height() - 28
        span_x, span_y = self._span
        extent = max(span_x / width, span_y / height)
        shortest = min(width, height)
        scale = 1 / max(extent, 1e-9 / shortest) if extent else shortest / 2
        scale *= self._zoom
        offset = frame.center()
        return QTransform(scale, 0, 0, -scale,
                          offset.x() - scale * self._center.x(),
                          offset.y() + scale * self._center.y())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), _BACKGROUND)
        frame = self._frame()
        painter.setPen(_FRAME)
        painter.drawRect(frame)
        self._draw_labels(painter, frame)

        if not self._paths:
            painter.setPen(_TEXT)
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter,
                             "No paths loaded")
            return

        projection = self._projection(frame)
        maximum = self._radius * min(1.0, 68 / projection.m11())
        decade = 10.0 ** math.floor(math.log10(maximum))
        ratio = maximum / decade
        metres = decade * (5 if ratio >= 5 else 2 if ratio >= 2 else 1)
        pixels = metres / self._radius * projection.m11()
        self._draw_scale(painter, frame, pixels, metres)

        painter.save()
        painter.setClipRect(frame.adjusted(1, 1, -1, -1))
        self._draw_grid(painter, frame, projection.map(QPointF()), pixels)
        order = (2, 0, 1) if len(self._paths) == 3 else (0, 1)
        painter.save()
        painter.setWorldTransform(projection)
        for index in order:
            painter.setPen(self._pen(index))
            painter.drawPath(self._curves[index])
        painter.restore()
        for index in order:
            point = projection.map(QPointF(*self._paths[index][self._index]))
            self._draw_marker(painter, index, point)
        painter.restore()

    def _draw_labels(self, painter, frame):
        painter.setPen(_TEXT)
        painter.drawText(QPointF(frame.left(), 18), "Chassis path")
        painter.drawText(QPointF(frame.left(), self.height() - 12),
                         "+x forward / +y left")
        right = frame.right()
        metrics = painter.fontMetrics()
        for trace in reversed(range(max(2, len(self._paths)))):
            label = _TRACES[trace][0]
            right -= metrics.horizontalAdvance(label)
            painter.setPen(_TEXT)
            painter.drawText(QPointF(right, 18), label)
            painter.setPen(self._pen(trace))
            painter.drawLine(QPointF(right - 22, 14), QPointF(right - 5, 14))
            right -= 31

    def _draw_scale(self, painter, frame, pixels, metres):
        right = frame.right()
        left = right - pixels
        y = self.height() - 10
        painter.setPen(_TEXT)
        label = f"{metres:g} m"
        width = painter.fontMetrics().horizontalAdvance(label)
        painter.drawText(QPointF(min(right - width,
                                     (left + right - width) / 2), y - 6),
                         label)
        painter.drawLine(QPointF(left, y), QPointF(right, y))
        for x in (left, right):
            painter.drawLine(QPointF(x, y - 3), QPointF(x, y + 3))

    @staticmethod
    def _draw_grid(painter, frame, anchor, spacing):
        painter.setPen(_GRID)
        for x in np.arange(frame.left() + (anchor.x() - frame.left())
                           % spacing, frame.right(), spacing,
                           dtype="float64"):
            painter.drawLine(QPointF(x, frame.top()),
                             QPointF(x, frame.bottom()))
        for y in np.arange(frame.top() + (anchor.y() - frame.top())
                           % spacing, frame.bottom(), spacing,
                           dtype="float64"):
            painter.drawLine(QPointF(frame.left(), y),
                             QPointF(frame.right(), y))

    @staticmethod
    def _draw_marker(painter, index, point):
        # The two rings and diamond remain distinct at the same point.
        if index == 1:
            x, y = point.x(), point.y()
            painter.setPen(QPen(_BACKGROUND, 1))
            painter.setBrush(_B)
            painter.drawPolygon(QPolygonF([
                QPointF(x, y - 4), QPointF(x + 4, y),
                QPointF(x, y + 4), QPointF(x - 4, y),
            ]))
        else:
            color, radius = (_A, 6.5) if index == 0 else (_GPS, 10)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_BACKGROUND, 4))
            painter.drawEllipse(point, radius, radius)
            painter.setPen(QPen(color, 2))
            painter.drawEllipse(point, radius, radius)

    def _seek_at(self, position):
        frame = self._frame()
        if not frame.contains(position):
            return
        projection = self._projection(frame)
        hit = projection.inverted()[0].map(position)
        target = np.array([hit.x(), hit.y()], dtype="float64")
        best = (_HIT_PIXELS ** 2 / projection.m11() ** 2, math.inf, 0)
        for path in self._paths:
            # Project onto segments so sparse traces can be scrubbed too.
            delta = np.diff(path, axis=0)
            offset = target - path[:-1]
            length2 = np.einsum("ij,ij->i", delta, delta)
            dot = np.einsum("ij,ij->i", offset, delta)
            fraction = np.divide(dot, length2,
                                 out=np.zeros_like(dot, dtype="float64"),
                                 where=length2 > 0).clip(0, 1)
            residual = offset - fraction[:, None] * delta
            distances = np.einsum("ij,ij->i", residual, residual)
            distance = distances.min()
            segments = np.flatnonzero(distances == distance)
            later = (fraction[segments] > 0.5) | (
                (length2[segments] == 0) & (segments < self._index))
            samples = segments + later
            gap = np.abs(samples - self._index)
            closest = gap.argmin()
            best = min(best, (distance, gap[closest], samples[closest]))
        if best[1] != math.inf:
            self.seek.emit(int(best[2]))

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self._paths
                and self._frame().contains(event.position())):
            self._dragging = True
            self._seek_at(event.position())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_at(event.position())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._paths:
            self._dragging = False
            self.fit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        position = event.position()
        frame = self._frame()
        ticks = event.angleDelta().y() / 120
        if not self._paths or not frame.contains(position) or not ticks:
            super().wheelEvent(event)
            return
        zoom = min(_MAX_ZOOM, max(1.0, self._zoom * 1.25 ** ticks))
        if zoom == 1.0:
            self.fit()
        elif zoom != self._zoom:
            anchor = self._projection(frame).inverted()[0].map(position)
            self._center = anchor + (self._center - anchor) * self._zoom / zoom
            self._zoom = zoom
            self.update()
        event.accept()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
