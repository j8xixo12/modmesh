# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The K&C curve plot: the pilot line plot with a dashed previous curve and the
shared cursor.

:class:`~solvcon.pilot.visual.LinePlotWidget` draws every series solid and
has no marker.  An adjuster change has to show the curve it replaced, and
the sweep slider has to show where the 3D pose sits on each curve, so the
plot here draws the series it is told are dashed with a dashed pen, and
paints the cursor (a vertical line and a dot on each curve) over the curves.
"""

import math

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ... import pilot
from ...pilot import visual

__all__ = [
    'CURRENT_COLOR',
    'PREVIOUS_COLOR',
    'KCPlot',
    'ReplayPlot',
    'TrackPlot',
]

CURRENT_COLOR = (31, 95, 168)
PREVIOUS_COLOR = (194, 87, 26)


def display_color(color, palette):
    ink = QColor(*color)
    if palette.window().color().lightness() < 128:
        ink = ink.lighter(150)
    return ink


class KCPlot(visual.LinePlotWidget):
    """One K&C quantity over the sweep, with units on both axes.

    :ivar cursor: The cursor abscissa, or None for no cursor.
    """

    def __init__(self, title, xlabel, ylabel, parent=None):
        super().__init__(title=title, xlabel=xlabel, ylabel=ylabel,
                         parent=parent)
        self.setMinimumSize(220, 180)
        self.cursor = None
        self._dashed = set()
        self._markers = set()

    def _series_color(self, series):
        color = series.color
        return display_color((color.r, color.g, color.b, color.a),
                             self.palette())

    def set_curves(self, curves):
        """Replace the curves with ``[(label, x, y, color, dashed)]``.

        The plot model cannot drop a series, so a fresh one takes the new
        curves; the view follows the data again.
        """
        self.model = pilot.RPlotModel()
        self._dashed = set()
        for label, xs, ys, color, dashed in curves:
            series = self.add_series(label, color=pilot.PlotColor(*color))
            # A column of a table is a strided view; the plot model takes
            # contiguous data only.
            series.set_data(visual.plot_array(np.ascontiguousarray(xs)),
                            visual.plot_array(np.ascontiguousarray(ys)))
            series.line_width = 1.5
            if dashed:
                self._dashed.add(label)
        self.refresh()

    def set_markers(self, labels):
        """Draw the series named in ``labels`` as dots without a line
        (measured points)."""
        self._markers = set(labels)
        self.update()

    def markers(self, label):
        """Whether the series named ``label`` is drawn as dots."""
        return label in self._markers

    def set_xlabel(self, text):
        self._xlabel = text
        self.update()

    def set_cursor(self, x):
        self.cursor = x
        self.update()

    def labels(self):
        return [self.model.series(it).label for it in range(self.model.size)]

    def dashed(self, label):
        """Whether the series named ``label`` is drawn dashed."""
        return label in self._dashed

    def data(self, label):
        """Return ``(x, y)`` lists of the series named ``label``."""
        for it in range(self.model.size):
            series = self.model.series(it)
            if series.label == label:
                return ([series.x(jt) for jt in range(series.size)],
                        [series.y(jt) for jt in range(series.size)])
        raise KeyError(label)

    def marker(self, label):
        """The ordinate of the series ``label`` at the cursor, linearly
        interpolated, or None outside it."""
        if self.cursor is None:
            return None
        xs, ys = self.data(label)
        for it in range(len(xs) - 1):
            x0, x1 = xs[it], xs[it + 1]
            if min(x0, x1) <= self.cursor <= max(x0, x1):
                if x1 == x0:
                    return ys[it]
                frac = (self.cursor - x0) / (x1 - x0)
                return ys[it] + frac * (ys[it + 1] - ys[it])
        return None

    def _draw_series(self, painter, rect, to_screen):
        painter.save()
        painter.setClipRect(rect)
        for it in range(self.model.size):
            series = self.model.series(it)
            points = self._drawn_points(series, rect)
            if len(points) < 2:
                continue
            color = self._series_color(series)
            pen = QPen(color)
            pen.setWidthF(series.line_width)
            if series.label in self._markers:
                painter.setPen(pen)
                painter.setBrush(color)
                for x, y in points:
                    painter.drawEllipse(QPointF(to_screen(x, y)), 2.5, 2.5)
                continue
            if series.label in self._dashed:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawPolyline(
                QPolygonF([to_screen(x, y) for x, y in points]))
        painter.restore()

    def paintEvent(self, event):
        super().paintEvent(event)
        limits = self.limits()
        if self.cursor is None or limits is None:
            return
        if not limits.xmin <= self.cursor <= limits.xmax:
            return
        rect = self._lineplot_rect()
        to_screen = self._mapper(rect)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        ink = QColor(self.palette().windowText().color())
        ink.setAlpha(140)
        top = to_screen(self.cursor, limits.ymax)
        bottom = to_screen(self.cursor, limits.ymin)
        painter.setPen(QPen(ink, 1.0, Qt.DotLine))
        painter.drawLine(top, bottom)
        for it in range(self.model.size):
            series = self.model.series(it)
            value = self.marker(series.label)
            if value is None or not math.isfinite(value):
                continue
            color = self._series_color(series)
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(to_screen(self.cursor, value)),
                                3.5, 3.5)


class ReplayPlot(KCPlot):
    selected = Signal(float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selection_enabled = False
        self.interval = None
        self._selection_start = None
        self.setToolTip("Drag to select a replay interval; click to seek. "
                        "Shift+drag to pan; wheel to zoom.")

    def mousePressEvent(self, event):
        if (self.selection_enabled and self.limits() is not None
                and event.button() == Qt.LeftButton
                and not event.modifiers() & Qt.ShiftModifier
                and self._lineplot_rect().contains(
                    event.position().toPoint())):
            self._selection_start = self._to_data(event.position())[0]
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._selection_start is None:
            super().mouseMoveEvent(event)
            return
        end = self._to_data(event.position())[0]
        self.interval = tuple(sorted((self._selection_start, end)))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._selection_start is None or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        start = self._selection_start
        self._selection_start = None
        end = self._to_data(event.position())[0]
        self.selected.emit(*sorted((start, end)))
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.limits() is None:
            return
        rect = self._lineplot_rect()
        mapper = self._mapper(rect)
        painter = QPainter(self)
        painter.setClipRect(rect)
        if self.interval is not None:
            left, right = [mapper(t, self.limits().ymin).x()
                           for t in self.interval]
            painter.fillRect(
                QRectF(left, rect.top(), right - left, rect.height()),
                QColor(70, 150, 230, 45))
        if self.cursor is not None:
            x = mapper(self.cursor, self.limits().ymin).x()
            painter.setPen(QPen(self.palette().highlight().color(), 2))
            painter.drawLine(QPointF(x, rect.top()),
                             QPointF(x, rect.bottom()))
            label_rect = rect.adjusted(6, 4, -6, -4)
            label_rect.setWidth(110)
            label_rect.setHeight(self.fontMetrics().height() + 4)
            painter.fillRect(label_rect, self.palette().window())
            painter.setPen(self.palette().windowText().color())
            painter.drawText(label_rect, Qt.AlignVCenter | Qt.AlignLeft,
                             f"t = {self.cursor:.2f} s")


class TrackPlot(QWidget):
    """The path of a driving log on a flat map (x east, y north), drawn to
    scale: the whole path, the replayed part of it, and the place of the
    3D frame.

    :ivar window: ``(start, end)`` of the replayed part (s of the log), or
        None.
    :ivar cursor: The time (s of the log) of the place marker, or None.
    """

    #: The margin (px) between the path and the edge of the widget.
    MARGIN = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 180)
        self._track = None
        self._note = ""
        self.window = None
        self.cursor = None
        self.set_track(None)

    def set_track(self, track, note="Open a log with a GPS position to see "
                                    "its path."):
        """Show a path (dict with ``time``, ``x``, ``y``; see
        :meth:`SuspensionSession.log_track`), or ``note`` for None.  The
        replayed part and the place marker of the last path go."""
        self._track = None if track is None else {
            key: np.asarray(track[key], dtype='float64')
            for key in ('time', 'x', 'y')}
        self._note = note
        self.window = self.cursor = None
        self.update()

    def set_window(self, window):
        self.window = None if window is None else (float(window[0]),
                                                   float(window[1]))
        self.update()

    def set_cursor(self, time):
        self.cursor = None if time is None else float(time)
        self.update()

    def track(self):
        """The path shown (``time``, ``x``, ``y`` arrays), or None."""
        return self._track

    def window_points(self):
        """``(x, y)`` of the replayed part of the path (empty arrays
        without one)."""
        track = self._track
        if track is None or self.window is None:
            return np.zeros(0), np.zeros(0)
        inside = ((track['time'] >= self.window[0])
                  & (track['time'] <= self.window[1]))
        return track['x'][inside], track['y'][inside]

    def cursor_point(self):
        """``(x, y)`` of the place marker on the path, or None."""
        track = self._track
        if track is None or self.cursor is None:
            return None
        if not track['time'][0] <= self.cursor <= track['time'][-1]:
            return None
        return (float(np.interp(self.cursor, track['time'], track['x'])),
                float(np.interp(self.cursor, track['time'], track['y'])))

    def _mapper(self):
        """The map from a path point (m) to the widget (px): one scale for
        both axes, north up, the path centered."""
        track = self._track
        lo = np.array([track['x'].min(), track['y'].min()])
        hi = np.array([track['x'].max(), track['y'].max()])
        size = np.array([self.width(), self.height()]) - 2.0 * self.MARGIN
        scale = float(np.min(size / np.maximum(hi - lo, 1e-9)))
        center = 0.5 * (lo + hi)

        def to_screen(x, y):
            return QPointF(
                0.5 * self.width() + scale * (x - center[0]),
                0.5 * self.height() - scale * (y - center[1]))
        return to_screen

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        ink = QColor(self.palette().windowText().color())
        if self._track is None:
            painter.setPen(ink)
            painter.drawText(self.rect().adjusted(8, 8, -8, -8),
                             Qt.AlignCenter | Qt.TextWordWrap, self._note)
            return
        to_screen = self._mapper()
        track = self._track
        ink.setAlpha(110)
        painter.setPen(QPen(ink, 1.0))
        painter.drawPolyline(QPolygonF(
            [to_screen(x, y) for x, y in zip(track['x'], track['y'])]))
        xs, ys = self.window_points()
        if len(xs) > 1:
            painter.setPen(QPen(display_color(CURRENT_COLOR,
                                              self.palette()), 3.0))
            painter.drawPolyline(QPolygonF(
                [to_screen(x, y) for x, y in zip(xs, ys)]))
        point = self.cursor_point()
        if point is not None:
            color = self.palette().highlight().color()
            painter.setPen(QPen(self.palette().window().color(), 1.5))
            painter.setBrush(color)
            painter.drawEllipse(to_screen(*point), 5.5, 5.5)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
