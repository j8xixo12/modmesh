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

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF

from ... import pilot
from ...pilot import visual

__all__ = [
    'CURRENT_COLOR',
    'PREVIOUS_COLOR',
    'GripCirclePlot',
    'KCPlot',
    'ReplayPlot',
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

    equal_axes = False

    def __init__(self, title, xlabel, ylabel, parent=None):
        super().__init__(title=title, xlabel=xlabel, ylabel=ylabel,
                         parent=parent)
        self.setMinimumSize(200, 120)
        self.cursor = None
        self._dashed = set()
        self._markers = set()
        #: The samples of each series, ``{label: (x, y)}`` arrays.
        self._arrays = {}
        #: The picture of the axes and the curves, and what it was painted
        #: for.  A cursor that moves paints the picture and the cursor over
        #: it, not the curves again.
        self._picture = None
        self._picture_key = None
        self._revision = 0

    def _series_color(self, series):
        color = series.color
        return display_color((color.r, color.g, color.b, color.a),
                             self.palette())

    def _equal_limits(self, limits):
        rect = self._lineplot_rect()
        width, height = rect.width(), rect.height()
        scale = max((limits.xmax - limits.xmin) / width,
                    (limits.ymax - limits.ymin) / height)
        x = (limits.xmin + limits.xmax) * 0.5
        y = (limits.ymin + limits.ymax) * 0.5
        dx, dy = width * scale * 0.5, height * scale * 0.5
        return pilot.PlotLimits2d(x - dx, x + dx, y - dy, y + dy)

    def _calc_limits(self):
        limits = super()._calc_limits()
        if self.equal_axes and limits is not None:
            return self._equal_limits(limits)
        return limits

    def _view_model(self):
        model = super()._view_model()
        # A gesture starts from the padded limits on screen. Keep the
        # unpadded view between resizes so the padding cannot accumulate.
        if self.equal_axes and self.limits() is not None:
            model.set_view_limits(self.limits())
        return model

    def _axes_at(self, pos):
        axes = super()._axes_at(pos)
        if self.equal_axes and axes is not None:
            return (True, True)
        return axes

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.equal_axes:
            self.refresh()

    def set_curves(self, curves):
        """Replace the curves with ``[(label, x, y, color, dashed)]``.

        The plot model cannot drop a series, so a fresh one takes the new
        curves; the view follows the data again.
        """
        self.model = pilot.RPlotModel()
        self._dashed = set()
        self._arrays = {}
        for label, xs, ys, color, dashed in curves:
            series = self.add_series(label, color=pilot.PlotColor(*color))
            # A column of a table is a strided view; the plot model takes
            # contiguous data only.
            xs = np.ascontiguousarray(xs, dtype='float64')
            ys = np.ascontiguousarray(ys, dtype='float64')
            series.set_data(visual.plot_array(xs), visual.plot_array(ys))
            series.line_width = 1.5
            self._arrays[label] = (xs, ys)
            if dashed:
                self._dashed.add(label)
        self._revision += 1
        self.refresh()

    def set_markers(self, labels):
        """Draw the series named in ``labels`` as dots without a line
        (measured points)."""
        self._markers = set(labels)
        self._revision += 1
        self.update()

    def markers(self, label):
        """Whether the series named ``label`` is drawn as dots."""
        return label in self._markers

    def set_title(self, text):
        """Rename the plot."""
        self._title = text
        self._revision += 1
        self.update()

    def set_xlabel(self, text):
        self._xlabel = text
        self._revision += 1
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
        xs, ys = self._arrays[label]
        return xs.tolist(), ys.tolist()

    def nearest_sample(self, label):
        """Pick a sample on an ordered axis without filling in data gaps."""
        x, y = self._arrays[label]
        if self.cursor is None or not len(x):
            return None
        index = x.searchsorted(self.cursor)
        if 0 < index < len(x) and np.isfinite(y[index - 1:index + 1]).all():
            if self.cursor - x[index - 1] < x[index] - self.cursor:
                index -= 1
            return float(y[index])

        # An isolated reading rarely falls on the exact mouse coordinate.
        limits = self.limits()
        if limits is None:
            return None
        width = self._lineplot_rect().width()
        half = 0.5 * (limits.xmax - limits.xmin) / width
        lo = x.searchsorted(self.cursor - half)
        hi = x.searchsorted(self.cursor + half, side='right')
        valid = np.flatnonzero(np.isfinite(y[lo:hi])) + lo
        if not len(valid):
            return None
        nearest = valid[np.argmin(np.abs(x[valid] - self.cursor))]
        return float(y[nearest])

    def marker(self, label):
        """Read the series at the cursor, or None outside it.

        Interpolate lines and pick the nearest sample for dots over time.
        """
        if self.cursor is None:
            return None
        xs, ys = self._arrays[label]
        if len(xs) > 1 and np.all(np.diff(xs) > 0.0):
            if self.markers(label):
                return self.nearest_sample(label)
            # A series over time: one lookup, not a walk over the samples.
            if not xs[0] <= self.cursor <= xs[-1]:
                return None
            return float(np.interp(self.cursor, xs, ys))
        for it in range(len(xs) - 1):
            x0, x1 = xs[it], xs[it + 1]
            if min(x0, x1) <= self.cursor <= max(x0, x1):
                if x1 == x0:
                    return float(ys[it])
                frac = (self.cursor - x0) / (x1 - x0)
                return float(ys[it] + frac * (ys[it + 1] - ys[it]))
        return None

    def _screen_points(self, label, rect):
        """Return pixel coordinates and the indices after gaps in the curve.

        The samples are mapped as arrays: a zoom or a pan draws every
        curve of every plot of a replay again, and a call for each sample
        made the wheel slow.  A dense line keeps the extent of each pixel
        column. Markers keep their measured coordinates.
        """
        xs, ys = self._arrays[label]
        limits = self.limits()
        ordered = len(xs) > 1 and bool(np.all(np.diff(xs) > 0.0))
        if ordered:
            # The part in sight, and a sample to each side of it.
            first = max(0, int(np.searchsorted(xs, limits.xmin)) - 1)
            last = min(len(xs), int(np.searchsorted(xs, limits.xmax)) + 1)
            xs, ys = xs[first:last], ys[first:last]
        keep = np.isfinite(xs) & np.isfinite(ys)
        breaks = []
        if not keep.all():
            valid = np.flatnonzero(keep)
            breaks = np.flatnonzero(np.diff(valid) > 1) + 1
            xs, ys = xs[valid], ys[valid]
        across = rect.left() + (xs - limits.xmin) / (
            limits.xmax - limits.xmin) * rect.width()
        down = rect.bottom() - (ys - limits.ymin) / (
            limits.ymax - limits.ymin) * rect.height()
        ratio = self.devicePixelRatioF()
        columns = max(1, math.ceil(rect.width() * ratio))
        if ordered and len(xs) > 4 * columns:
            if self.markers(label):
                column = np.floor(across * ratio)
                change = (np.diff(column) != 0) | (np.diff(down) != 0)
                keep = np.r_[True, change]
                return across[keep], down[keep], []
            column = np.floor((across - across[0]) / max(
                across[-1] - across[0], 1e-9) * (columns - 1)).astype(
                    'int64')
            starts = np.concatenate(
                [[0], np.nonzero(np.diff(column))[0] + 1])
            if len(breaks):
                # A gap can split a column into two four-point groups.
                starts = np.union1d(starts, breaks)
                if 4 * len(starts) >= len(xs):
                    return across, down, breaks
                breaks = 4 * np.searchsorted(starts, breaks)
            ends = np.concatenate([starts[1:], [len(xs)]]) - 1
            middle = 0.5 * (across[starts] + across[ends])
            across = np.repeat(middle, 4)
            down = np.column_stack([
                down[starts], np.minimum.reduceat(down, starts),
                np.maximum.reduceat(down, starts), down[ends]]).ravel()
            if len(breaks):
                # Qt skips a polyline of coincident vertices. A lone
                # reading between gaps must remain a single dot.
                change = (np.diff(across) != 0) | (np.diff(down) != 0)
                keep = np.r_[True, change]
                keep[breaks] = True
                breaks = np.flatnonzero(keep).searchsorted(breaks)
                across, down = across[keep], down[keep]
        return across, down, breaks

    def _draw_series(self, painter, rect, to_screen):
        painter.save()
        painter.setClipRect(rect)
        for it in range(self.model.size):
            series = self.model.series(it)
            across, down, breaks = self._screen_points(series.label, rect)
            if not len(across):
                continue
            points = [QPointF(x, y)
                      for x, y in zip(across.tolist(), down.tolist())]
            color = self._series_color(series)
            pen = QPen(color)
            pen.setWidthF(series.line_width)
            if series.label in self._markers:
                painter.setPen(pen)
                painter.setBrush(color)
                for point in points:
                    painter.drawEllipse(point, 2.5, 2.5)
                continue
            if series.label in self._dashed:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            start = 0
            for end in (*breaks, len(points)):
                if end - start >= 2:
                    painter.drawPolyline(QPolygonF(points[start:end]))
                elif end > start:
                    painter.drawEllipse(points[start], 1.5, 1.5)
                start = end
        painter.restore()

    def _draw_legend(self, painter, rect):
        """Name each curve in its own color, inside the top right, in as
        many columns as the height of the plot asks for: a low plot of
        many curves has its names inside the frame."""
        metrics = self.fontMetrics()
        series = [self.model.series(it) for it in range(self.model.size)]
        series = [one for one in series if one.label]
        if not series:
            return
        line = metrics.height()
        rows = max(1, min(len(series), (rect.height() - 8) // line))
        columns = [series[at:at + rows] for at in range(0, len(series),
                                                        rows)]
        backing = QColor(self.palette().window().color())
        backing.setAlpha(216)
        right = rect.right() - 4
        for column in reversed(columns):
            width = max(metrics.horizontalAdvance(one.label)
                        for one in column) + 8
            box = QRect(right - width, rect.top() + 4, width,
                        line * len(column))
            painter.fillRect(box, backing)
            for at, one in enumerate(column):
                painter.setPen(QPen(self._series_color(one)))
                painter.drawText(
                    QRect(box.left(), box.top() + at * line, width, line),
                    Qt.AlignRight | Qt.AlignVCenter, one.label)
            right -= width

    def _paint_picture(self):
        """Paint the picture of the axes and the curves when what it shows
        changed (the curves, the view, the size, or the palette)."""
        limits = self.limits()
        ratio = self.devicePixelRatioF()
        key = (self._revision, self.width(), self.height(), ratio,
               self.palette().cacheKey(),
               None if limits is None else (limits.xmin, limits.xmax,
                                            limits.ymin, limits.ymax))
        if self._picture is not None and key == self._picture_key:
            return
        picture = QPixmap(max(1, round(self.width() * ratio)),
                          max(1, round(self.height() * ratio)))
        picture.setDevicePixelRatio(ratio)
        picture.fill(self.palette().window().color())
        painter = QPainter(picture)
        self._paint(painter)
        painter.end()
        self._picture = picture
        self._picture_key = key

    def paintEvent(self, event):
        self._paint_picture()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._picture)
        limits = self.limits()
        if self.cursor is None or limits is None:
            return
        if not limits.xmin <= self.cursor <= limits.xmax:
            return
        rect = self._lineplot_rect()
        to_screen = self._mapper(rect)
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
    """A plot over the time of a replay.  A press or a drag on the curves
    moves the time shown (:attr:`seeked`); a drag with Shift held selects
    the part that plays (:attr:`selected`); a drag with Ctrl held pans, the
    wheel zooms, and a double click shows all of it again.  Plots that
    :meth:`share_time` show the same part of the time.

    :ivar interval: ``(start, end)`` (s) of the part that plays, or None
        for all of it.
    :ivar selection_enabled: Whether the plot has a replay to move in.
    """

    seeked = Signal(float)
    selected = Signal(float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selection_enabled = False
        self.lift_time = None
        self.interval = None
        self._selection_start = None
        self._seeking = False
        self._time_peers = []
        self._following = False
        self.setToolTip("Click or drag: move the time.  Shift+drag: select "
                        "the part that plays.  Ctrl+drag: pan.  Wheel: "
                        "zoom.  Double click: show all.")

    def _draw_legend(self, painter, rect):
        # ChannelPlot lays out the legend below the time axis.
        return

    def share_time(self, others):
        """Keep the time axis of the plots ``others`` the one of this plot:
        a zoom or a pan here moves them too.  The ordinates stay apart;
        they are different quantities."""
        self._time_peers = [plot for plot in others if plot is not self]

    def follow(self, other):
        """Show the part of the time ``other`` shows: for a plot that
        joins plots that share the time."""
        limits = other.limits()
        if limits is not None:
            self._follow_time(other.model.auto_view, limits.xmin,
                              limits.xmax)

    def refresh(self):
        super().refresh()
        limits = self.limits()
        if self._following or limits is None:
            return
        for peer in self._time_peers:
            peer._follow_time(self.model.auto_view, limits.xmin, limits.xmax)

    def _follow_time(self, whole, start, end):
        """Show the time from ``start`` to ``end``, or all of it for
        ``whole``, as a plot this one shares the time with does."""
        if self.limits() is None:
            return
        # The refresh of this plot does not go back to the one it follows.
        self._following = True
        try:
            if whole:
                if not self.model.auto_view:
                    self.reset_view()
                return
            own = self.model.view_limits()
            if (own.xmin, own.xmax) != (start, end):
                self.model.set_view_limits(pilot.PlotLimits2d(
                    start, end, own.ymin, own.ymax))
                self.refresh()
        finally:
            self._following = False

    def _on_curves(self, event):
        return (self.selection_enabled and self.limits() is not None
                and event.button() == Qt.LeftButton
                and self._lineplot_rect().contains(
                    event.position().toPoint()))

    def mousePressEvent(self, event):
        if not self._on_curves(event) \
                or event.modifiers() & Qt.ControlModifier:
            super().mousePressEvent(event)
            return
        time = self._to_data(event.position())[0]
        if event.modifiers() & Qt.ShiftModifier:
            self._selection_start = time
        else:
            self._seeking = True
            self.seeked.emit(time)
        event.accept()

    def mouseMoveEvent(self, event):
        time = self._to_data(event.position())[0] \
            if self.limits() is not None else 0.0
        if self._seeking:
            self.seeked.emit(time)
        elif self._selection_start is not None:
            self.interval = tuple(sorted((self._selection_start, time)))
            self.update()
        else:
            super().mouseMoveEvent(event)
            return
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or not (
                self._seeking or self._selection_start is not None):
            super().mouseReleaseEvent(event)
            return
        if self._seeking:
            self._seeking = False
        else:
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
        if self.lift_time is not None:
            x = mapper(self.lift_time, self.limits().ymin).x()
            color = display_color((190, 40, 60), self.palette())
            painter.setPen(QPen(color, 2, Qt.DashDotLine))
            painter.drawLine(QPointF(x, rect.top()),
                             QPointF(x, rect.bottom()))
        if self.cursor is not None:
            x = mapper(self.cursor, self.limits().ymin).x()
            painter.setPen(QPen(self.palette().highlight().color(), 2))
            painter.drawLine(QPointF(x, rect.top()),
                             QPointF(x, rect.bottom()))


class GripCirclePlot(KCPlot):
    """Longitudinal versus lateral acceleration with fixed reference
    circles and a dot at the time shown. One g is as long on both axes.

    Seen from above with the nose up: braking is down, and a left turn is
    to the left.

    :ivar time: The time (s) of the dot, or None.
    """

    equal_axes = True
    TRACE = "driven"
    REFERENCES = (0.5, 1.0, 1.5)
    #: The window is this much wider than the largest acceleration.
    MARGIN = 1.15
    #: The points of the circle.
    CIRCLE_POINTS = 121

    def __init__(self, parent=None):
        # Short names: the plot is narrow, and the name of the ordinate
        # is beside the title.
        super().__init__("G-G", "a_y [g], right +",
                         "a_x [g]", parent=parent)
        left, top, right, bottom = self.MARGINS
        self.MARGINS = left, top, right, bottom + self.fontMetrics().height()
        self.setToolTip(
            "The accelerations of the log, seen from above with the nose "
            "up: braking is down, a left turn is to the left. "
            "Rings: 0.5, 1 and 1.5 g. The observed peak is not a grip "
            "limit. The highlighted trace covers the last second.")
        self.time = None
        self._times = None
        self.largest = 0.0

    def set_trace(self, time, forward, left):
        """Show the accelerations ``forward`` and ``left`` (g, to the
        front and to the left of the car) at ``time`` (s); None for
        ``time`` shows nothing."""
        self.time = None
        if time is None:
            self._times = None
            self.largest = 0.0
            self.set_title("G-G")
            self.set_curves([])
            return
        self._times = np.asarray(time, dtype='float64')
        right = -np.asarray(left, dtype='float64')
        forward = np.asarray(forward, dtype='float64')
        self.largest = float(np.hypot(right, forward).max())
        turn = np.linspace(0.0, 2.0 * math.pi, self.CIRCLE_POINTS,
                           dtype='float64')
        self.set_title(f"Observed peak: {self.largest:.2f} g")
        rings = [(f"{radius:g} g", radius * np.cos(turn),
                  radius * np.sin(turn), (125, 125, 125), True)
                 for radius in self.REFERENCES]
        self.set_curves(rings + [
            (self.TRACE, right, forward, CURRENT_COLOR, False)])

    def _draw_legend(self, painter, rect):
        # Name the rings in the margin instead of covering the trace.
        painter.setPen(self.palette().windowText().color())
        height = self.fontMetrics().height()
        labels = ", ".join(f"{r:g}" for r in self.REFERENCES)
        painter.drawText(QRect(0, self.height() - 2 * height,
                               self.width(), height),
                         Qt.AlignCenter, f"Rings: {labels} g")

    def set_time(self, time):
        """Put the dot at ``time`` (s); None takes it away."""
        self.time = time
        self.update()

    def point(self):
        """The accelerations at the dot, ``(to the right, forward)`` in g,
        or None without a dot."""
        if self.time is None or self._times is None \
                or not self._times[0] <= self.time <= self._times[-1]:
            return None
        right, forward = self._arrays[self.TRACE]
        return (float(np.interp(self.time, self._times, right)),
                float(np.interp(self.time, self._times, forward)))

    def recent_trace(self):
        """Return (right, forward) pairs for the second up to the dot."""
        point = self.point()
        if point is None:
            return []
        start = max(self._times[0], self.time - 1.0)
        first = self._times.searchsorted(start, side='right')
        last = self._times.searchsorted(self.time)
        right, forward = self._arrays[self.TRACE]
        trace = [(np.interp(start, self._times, right),
                  np.interp(start, self._times, forward))]
        trace.extend(zip(right[first:last], forward[first:last]))
        trace.append(point)
        return trace

    def _calc_limits(self):
        if self._times is None or not self.model.auto_view:
            return super()._calc_limits()
        radius = self.MARGIN * max(self.largest, self.REFERENCES[-1])
        return self._equal_limits(
            pilot.PlotLimits2d(-radius, radius, -radius, radius))

    def paintEvent(self, event):
        super().paintEvent(event)
        trace = self.recent_trace()
        if not trace or self.limits() is None:
            return
        rect = self._lineplot_rect()
        painter = QPainter(self)
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.Antialiasing, True)
        mapper = self._mapper(rect)
        color = display_color(PREVIOUS_COLOR, self.palette())
        painter.setPen(QPen(color, 3.0))
        painter.drawPolyline(QPolygonF([mapper(*xy) for xy in trace]))
        painter.setPen(QPen(self.palette().window().color(), 1.5))
        painter.setBrush(color)
        painter.drawEllipse(mapper(*trace[-1]), 5.5, 5.5)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
