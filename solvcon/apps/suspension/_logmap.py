# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Local GPS selection and fixed-origin comparison on the CAN clock."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from ._plots import display_color


_GAP_US = 500_000
_HIT_PX = 9
_TRACK = (115, 125, 135)
_SELECTED = (0, 119, 105)
_PREROLL = (117, 78, 150)
_A = (28, 104, 190)
_B = (194, 87, 26)
_CHANNELS = (
    ('Speed [km/h]', 'speed', 3.6, 0, 180),
    ('Accelerator [%]', 'accelerator_pos', 1, 0, 100),
    ('Brake [%]', 'brake_pos', 1, 0, 100),
    ('Heading [deg]', 'bearing', 1, 0, 360),
    ('Lateral acceleration [g]', 'lateral_acc', 1, -2, 2),
    ('CAN steering [deg]', 'steering_angle', 1, -180, 180),
)


class LogMap(QWidget):
    """Display one lap in east/north metres and select on its time axis."""

    seek = Signal(int)
    selected = Signal(float, float)
    inspected = Signal(float)
    shown_time = Signal(float)

    def __init__(self):
        super().__init__()
        self._map = _MapCanvas()
        self._map.selected.connect(self.selected)
        self._map.inspected.connect(self.inspected)
        self._map.seek.connect(self.seek)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self._map.message.connect(self.status.setText)
        self.color = QComboBox()
        self.color.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.color.setMinimumContentsLength(18)
        self.color.addItem('Log color: plain', None)
        for title, key, scale, lo, hi in _CHANNELS:
            self.color.addItem(f'Log color: {title} ({lo:g} to {hi:g})',
                               (key, scale, lo, hi))
        self.color.currentIndexChanged.connect(self._color)
        self.metrics = QLabel()
        self.metrics.setWordWrap(True)
        self.max_gap = QPushButton()
        self.max_gap.hide()
        self.max_gap.clicked.connect(lambda: self.seek.emit(self._peak))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self._map, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.color)
        layout.addWidget(self.max_gap)
        layout.addWidget(self.metrics)
        self.clear_log()

    def clear_log(self):
        self._map.set_lap(None, None, False)
        self._clear_readout()

    def set_lap(self, log, bounds, *, choose_lap=False):
        if (log is not self._map.log or bounds != self._map.bounds
                or choose_lap != self._map.choose_lap):
            self._map.set_lap(log, bounds, choose_lap)
            self._clear_readout()
            self._color()

    def _color(self):
        self._map.set_color(self.color.currentData())

    def set_selection(self, start_us, end_us, launch_us):
        self._map.set_selection(start_us, end_us, launch_us)

    def set_time(self, time_us):
        self._map.time_us = time_us
        self._map.update()

    def inspect_time(self, time_us):
        self.set_time(time_us)
        clock = self._map.result_clock
        if len(clock) and clock[0] <= time_us <= clock[-1]:
            right = int(clock.searchsorted(time_us))
            left = max(0, right - 1)
            self.seek.emit(left if time_us - clock[left]
                           < clock[right] - time_us else right)

    def set_results(self, a, b, gps, start_us):
        """At result index zero, CAN time is ``start_us`` (after pre-roll)."""
        distance = self._map.set_results(a, b, gps, start_us)
        self._peak = int(distance.argmax())
        seconds = self._map.result_clock[self._peak] / 1e6
        self.max_gap.setText(
            f'Max A/B separation: {distance[self._peak]:.4g} m '
            f'at CAN {seconds:.6f} s')
        self.max_gap.show()
        self._results = a, b
        self.set_index(0)

    def set_index(self, i):
        clock = self._map.result_clock
        if len(clock):
            self._map.index = min(max(0, int(i)), len(clock) - 1)
            time_us = int(clock[self._map.index])
            self.set_time(time_us)
            self.shown_time.emit(time_us / 1e6)
            self._show_metrics(self._map.index)

    def clear_results(self):
        self._map.clear_results()
        self._clear_readout()

    def _clear_readout(self):
        self.max_gap.hide()
        self.metrics.clear()
        self._results = None

    def _show_metrics(self, i):
        a, b = self._results
        metrics = []
        if 'rpy' in a and 'rpy' in b:
            yaw = a['rpy'][i, 2]
            c, s = np.cos(yaw), np.sin(yaw)
            dx, dy = b['position'][i, :2] - a['position'][i, :2]
            angle = np.rad2deg(b['rpy'][i, 2] - yaw)
            metrics.append(
                f'B-A at this time, in A heading: {c * dx + s * dy:+.3f} m '
                f'along, {c * dy - s * dx:+.3f} m left, '
                f'{(angle + 180) % 360 - 180:+.2f} deg yaw')
        key = 'vehicle_speed' if 'vehicle_speed' in a else 'speed'
        if key in a and key in b:
            exit_delta = (b[key][-1] - a[key][-1]) * 3.6
            metrics.append(f'Exit B-A: {exit_delta:+.2f} km/h')
        self.metrics.setText(' | '.join(metrics))


class _MapCanvas(QWidget):
    message = Signal(str)
    seek = Signal(int)
    selected = Signal(float, float)
    inspected = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 145)
        self.setToolTip(
            'Drag along the lap to select; drag either circle to adjust. '
            'Click to inspect. Double-click to toggle the whole-lap view.')

    def set_lap(self, log, bounds, choose_lap):
        self.log, self.bounds = log, bounds
        self.choose_lap = choose_lap
        self.clock = np.empty(0, dtype='int64')
        self.points = np.empty((0, 2), dtype='float64')
        self.links = np.empty(0, dtype='bool')
        self.interval = self.time_us = self._anchor = self._last_hit = None
        self._preview = None
        self._colors = None
        self._runs = []
        if log is not None and {'latitude', 'longitude'} <= log.data.keys():
            sl = slice(*bounds)
            lat, lon = (log.data[key][sl] for key in ('latitude', 'longitude'))
            valid = (abs(lat) < 90) & (abs(lon) <= 180)
            if valid.any():
                self._set_track(log.clock[sl], lat, lon, valid)
        self.clear_results()

    def _set_track(self, clock, lat, lon, valid):
        first = np.flatnonzero(valid)[0]
        delta = (lon - lon[first] + 180) % 360 - 180
        east = delta * np.cos(np.deg2rad(lat[first]))
        self.points = 6371000 * np.deg2rad(
            np.column_stack((east, lat - lat[first])))
        self.points[~valid] = np.nan
        self.clock = clock
        dt = np.diff(clock)
        length = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.links = (dt <= _GAP_US) & (length <= 170 * dt / 1e6)
        self._runs = np.split(np.arange(len(clock), dtype='int64'),
                              np.flatnonzero(~self.links) + 1)
        self._runs = [run for run in self._runs if valid[run[0]]]

    def set_selection(self, start_us, end_us, launch_us):
        self.interval = start_us, end_us
        self.launch_us = launch_us
        self.update()

    def set_color(self, channel):
        self._colors = None
        if channel is not None and self.log is not None:
            key, scale, low, high = channel
            values = self.log.data.get(key)
            if values is not None:
                values = values[slice(*self.bounds)] * scale
                fraction = np.clip((values - low) / (high - low), 0, 1)
                # Heading wraps back to the same color at 360 degrees.
                hue = fraction if key == 'bearing' else (1 - fraction) * 0.65
                self._colors = np.where(np.isfinite(hue), hue, -1)
        self.update()

    def _sample(self, time_us):
        i = self.clock.searchsorted(time_us)
        if i < len(self.clock) and time_us == self.clock[i]:
            point = self.points[i]
            return point if np.isfinite(point).all() else None
        if 0 < i < len(self.clock) and self.links[i - 1]:
            fraction = (time_us - self.clock[i - 1]) / (
                self.clock[i] - self.clock[i - 1])
            return self.points[i - 1] + fraction * (
                self.points[i] - self.points[i - 1])
        return None

    def _heading(self, time_us):
        clock = self.log.clock
        bearing = self.log.data.get('bearing')
        if bearing is None:
            return None
        i = clock.searchsorted(time_us)
        exact = i < len(clock) and time_us == clock[i]
        if exact:
            return np.deg2rad(bearing[i]) if 0 <= bearing[i] <= 360 else None
        if not 0 < i < len(clock) or clock[i] - clock[i - 1] > _GAP_US:
            return None
        angles = bearing[i - 1:i + 1]
        if np.all((angles >= 0) & (angles <= 360)):
            return np.interp(time_us, clock[i - 1:i + 1],
                             np.unwrap(np.deg2rad(angles)))
        return None

    def set_results(self, a, b, gps, start_us):
        self.result_clock = start_us + np.rint(
            np.asarray(a['time']) * 1e6).astype('int64')
        self.paths = ()
        self.index = 0
        self.time_us = int(self.result_clock[0])
        aa, bb = (np.asarray(item['position'])[:, :2] for item in (a, b))
        if gps is not None and len(self.clock):
            self._align(aa, bb, gps, a, start_us)
        self._zoom_to_result = True
        self.message.emit(self._status())
        self.update()
        return np.linalg.norm(bb - aa, axis=1)

    def _align(self, aa, bb, gps, a, start_us):
        origin = self._sample(start_us)
        end = int(self.result_clock[-1])
        lo = max(0, self.clock.searchsorted(start_us, 'right') - 1)
        hi = self.clock.searchsorted(end)
        launch = start_us - round(a.get('start_s', 0) * 1e6)
        angle = self._heading(launch)
        if (origin is None or self._sample(end) is None
                or not self.links[lo:hi].all() or angle is None):
            return
        s, c = np.sin(angle), np.cos(angle)
        rotation = np.array([[s, c], [-c, s]], dtype='float64')
        self.paths = (np.asarray(gps) @ rotation + origin,
                      (aa - aa[0]) @ rotation + origin,
                      (bb - aa[0]) @ rotation + origin)

    def clear_results(self):
        self.paths = ()
        self.result_clock = np.empty(0, dtype='int64')
        self._zoom_to_result = False
        self.message.emit(self._status())
        self.update()

    def _status(self):
        if not self._runs:
            return 'GPS unavailable. Select on the CAN plots.'
        status = 'Circles: selection ends. Purple: pre-roll. North is up.'
        if self.choose_lap:
            status = 'Choose a specific lap to select on GPS.'
        if not self.links.all():
            status += ' GPS gaps are left open.'
        if self.paths:
            status += ' Grey: Log. Blue: A. Orange: B.'
        elif len(self.result_clock):
            status += ' GPS overlay unavailable for this result.'
        return status

    def _projection(self):
        points = self.points[np.isfinite(self.points).all(axis=1)]
        if self._zoom_to_result:
            if self.paths:
                points = np.vstack(self.paths)
            elif len(self.result_clock):
                lo, hi = self.result_clock[[0, -1]]
                selected = self.points[(self.clock >= lo)
                                       & (self.clock <= hi)]
                selected = selected[np.isfinite(selected).all(axis=1)]
                if len(selected):
                    points = selected
        frame = QRectF(self.rect()).adjusted(15, 15, -15, -15)
        if not len(points):
            return QTransform()
        low, high = points.min(axis=0), points.max(axis=0)
        x, y = (high + low) / 2
        scale = 1 / max(np.maximum(high - low, 1) /
                        [frame.width(), frame.height()])
        center = frame.center()
        return QTransform(scale, 0, 0, -scale,
                          center.x() - x * scale, center.y() + y * scale)

    def _draw(self, painter, projection, points, color, width, dashed=False):
        pen = QPen(display_color(color, self.palette()), width)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        poly = projection.map(QPolygonF([QPointF(*p) for p in points]))
        if len(poly) == 1:
            painter.drawPoint(poly[0])
        else:
            painter.drawPolyline(poly)
        return poly

    def _draw_track(self, painter, projection, run):
        poly = self._draw(painter, projection, self.points[run], _TRACK, 2)
        if self._colors is not None:
            bins = np.rint(self._colors[run[:-1]] * 24).astype('int64')
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
            for lo, hi in zip(starts, np.r_[starts[1:], len(bins)]):
                if lo < hi and bins[lo] >= 0:
                    color = QColor.fromHsvF(bins[lo] / 24, 0.85, 0.85)
                    painter.setPen(QPen(color, 3))
                    painter.drawPolyline(
                        QPolygonF([poly[i] for i in range(lo, hi + 1)]))
        painter.setPen(QPen(display_color(_TRACK, self.palette()), 2))
        for i in range(1, len(poly), max(1, len(poly) // 8)):
            self._arrow(painter, poly[i - 1], poly[i])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        if not self._runs:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             'No GPS track')
            return
        projection = self._projection()
        for run in self._runs:
            self._draw_track(painter, projection, run)
        interval = self._preview or self.interval
        if interval is not None:
            start, end = interval
            if self._preview is None:
                self._highlight(painter, projection, self.launch_us, start,
                                _PREROLL, True)
            self._highlight(painter, projection, start, end, _SELECTED)
        for path, color in zip(self.paths, (_TRACK, _A, _B)):
            self._draw(painter, projection, path, color, 3, color == _B)
            self._dot(painter, projection, path[self.index], color, 4, True)
        if interval is not None:
            for time in interval:
                self._dot(painter, projection, self._sample(time),
                          _SELECTED, 5, False)
        if self.time_us is not None and not self.paths:
            self._dot(painter, projection, self._sample(self.time_us),
                      _SELECTED, 4, True)

    @staticmethod
    def _arrow(painter, tail, head):
        delta = head - tail
        length = np.hypot(delta.x(), delta.y())
        if length > 0.01:
            unit = delta / length
            back = head - unit * 7
            side = QPointF(-unit.y(), unit.x()) * 3
            painter.drawPolyline(QPolygonF([back + side, head, back - side]))

    def _highlight(self, painter, projection, start, end, color, dashed=False):
        if start == end:
            return
        for run in self._runs:
            times = self.clock[run]
            lo, hi = max(start, times[0]), min(end, times[-1])
            if lo <= hi:
                middle = run[(times > lo) & (times < hi)]
                points = [self._sample(lo), *self.points[middle],
                          self._sample(hi)]
                self._draw(painter, projection, points, color, 4, dashed)

    def _dot(self, painter, projection, point, color, radius, filled):
        if point is not None:
            ink = display_color(color, self.palette())
            painter.setPen(QPen(ink, 2))
            painter.setBrush(ink if filled else self.palette().base())
            painter.drawEllipse(projection.map(QPointF(*point)),
                                radius, radius)

    def _hit(self, position, projection):
        edges = np.flatnonzero(self.links)
        if not len(edges):
            return None
        target = projection.inverted()[0].map(position)
        xy = np.array([target.x(), target.y()], dtype='float64')
        offset = xy - self.points[edges]
        delta = self.points[edges + 1] - self.points[edges]
        dot = np.einsum('ij,ij->i', offset, delta)
        length = np.einsum('ij,ij->i', delta, delta)
        frac = np.divide(dot, length, out=np.zeros_like(dot),
                         where=length > 0).clip(0, 1)
        distance = np.linalg.norm(offset - frac[:, None] * delta, axis=1)
        distance *= projection.m11()
        hits = np.flatnonzero(distance <= _HIT_PX)
        if not len(hits):
            return None
        # The minima are individual passes, even if two passes are connected
        # by a turn that also lies inside the hit radius.
        joined = np.diff(edges) == 1
        rising = np.diff(distance) > 1e-6
        falling = np.diff(distance) < -1e-6
        minimum = (np.r_[True, ~(joined & rising)]
                   & np.r_[~(joined & falling), True])
        hits = hits[minimum[hits]]
        groups = np.split(hits, np.flatnonzero(np.diff(edges[hits]) > 1) + 1)
        best = np.array([group[distance[group].argmin()] for group in groups])
        best = best[distance[best] <= distance[best].min() + 3]
        left = self.clock[edges[best]]
        right = self.clock[edges[best] + 1]
        times = left + np.rint((right - left) * frac[best]).astype('int64')
        if len(times) > 1:
            if self._last_hit is not None:
                order = np.argsort(abs(times - self._last_hit))
                gap = abs(times[order] - self._last_hit)
                if gap[0] + 100_000 < gap[1]:
                    return int(times[order[0]])
            choices = ', '.join(f'{t / 1e6:.3f} s' for t in times[:4])
            self.message.emit(f'Ambiguous GPS hit: {choices}. '
                              'Start on a distinct part of the lap.')
            return None
        return int(times[0])

    def _handle(self, position, projection):
        if self.interval is None:
            return None
        hits = []
        for i, time in enumerate(self.interval):
            point = self._sample(time)
            if point is not None:
                delta = projection.map(QPointF(*point)) - position
                hits.append((np.hypot(delta.x(), delta.y()), i))
        if hits and min(hits)[0] <= _HIT_PX:
            return min(hits)[1]
        return None

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        projection = self._projection()
        if self.choose_lap:
            self._seek_result_at(event.position(), projection)
            return
        handle = self._handle(event.position(), projection)
        time = (self._hit(event.position(), projection) if handle is None
                else self.interval[handle])
        if time is not None:
            self._last_hit = time
            self._anchor = (time if handle is None
                            else self.interval[1 - handle])
            self._press = event.position()
            self.message.emit(self._status())
        elif self.paths:
            self._seek_result_at(event.position(), projection)

    def mouseMoveEvent(self, event):
        if self._anchor is not None:
            time = self._hit(event.position(), self._projection())
            if time is not None:
                self._last_hit = time
                if (event.position() - self._press).manhattanLength() >= 4:
                    self._preview = tuple(sorted((self._anchor, time)))
                    self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._anchor is None:
            return super().mouseReleaseEvent(event)
        anchor, self._anchor = self._anchor, None
        self._preview = None
        self.update()
        delta = event.position() - self._press
        if delta.manhattanLength() >= 4:
            time = self._hit(event.position(), self._projection())
            if time is not None:
                self._last_hit = time
                self.selected.emit(*sorted((anchor / 1e6, time / 1e6)))
        elif not self._seek_result_at(event.position(), self._projection()):
            self.inspected.emit(self._last_hit / 1e6)

    def _seek_result_at(self, position, projection):
        if not self.paths:
            return False
        target = projection.inverted()[0].map(position)
        xy = np.array([target.x(), target.y()], dtype='float64')
        offset = xy - np.asarray(self.paths)
        distance = np.linalg.norm(offset, axis=2).min(axis=0)
        near = np.flatnonzero(
            distance <= min(distance.min() + 2 / projection.m11(),
                            _HIT_PX / projection.m11()))
        if not len(near):
            return False
        self.seek.emit(int(near[abs(near - self.index).argmin()]))
        return True

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._anchor = self._preview = None
            self._zoom_to_result = not self._zoom_to_result
            self.update()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
