# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Time traces for the free driving player."""

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF

from ._channels import DEG, DRIVER_CHANNELS, WHEELS
from ._comparison import _trace
from ._corners import CLOCK_TOL

WHEEL_COLORS = ('#54dafa', '#ffb760', '#bba0ff', '#75e6a5')
_NAVY = '#101a29'
_SPEEDS = 'Log wheel speed (km/h)'
_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
_TIRES = (
    ('utilization', 'Model utilization (%)', 100),
    ('wheel_angle', 'Wheel angle (deg)', DEG),
    ('slip_angle', 'Lateral slip (deg)', DEG),
    ('force_slip_angle', 'Force slip angle (deg)', DEG),
    ('slip_ratio', 'Longitudinal slip ratio (%)', 100),
    ('loads', 'Fz (N)', 1),
    ('fx', 'Fx (N)', 1),
    ('fy', 'Fy (N)', 1),
)


def _sample(seconds, t, v):
    # Subtracting a lap offset can cost several ULPs of elapsed time.
    i = t.searchsorted(seconds - CLOCK_TOL)
    if i < len(t) and t[i] <= seconds + CLOCK_TOL:
        return float(v[i])
    return float(np.interp(seconds, t, v, left=np.nan, right=np.nan))


def _logged(record, end):
    if 'logged' not in record:
        return
    raw, data = record['logged']
    lo = max(0, raw.searchsorted(0.) - 1)
    hi = raw.searchsorted(end, side='right') + 1
    time = raw[lo:hi]
    if not len(time):
        return

    edges = np.array([0., end] if end else [0.], dtype='float64')

    def series(key, label):
        if key not in data:
            return label, edges, np.full(edges.shape, np.nan, dtype='float64')
        values = data[key][lo:hi] * DRIVER_CHANNELS[key][2]
        # Break gaps on the original clock before interpolating either edge.
        t, v = _trace(time, time, values)
        middle = (t > CLOCK_TOL) & (t < end - CLOCK_TOL)
        limits = [_sample(s, t, v) for s in edges]
        x = np.concatenate((edges[:1], t[middle], edges[1:]))
        y = np.concatenate((limits[:1], v[middle], limits[1:]))
        return label, x, y

    for prefix, title in (('wheel_speed', _SPEEDS),
                          ('tire_pressure', 'Log tire pressure (kPa)'),
                          ('tire_temp', 'Log tire temperature (deg C)')):
        curves = [series(f'{prefix}_{w.lower()}', w) for w in WHEELS]
        if any(np.isfinite(y).any() for _, _, y in curves):
            yield title, curves
    for key, title in (('z_rate', 'Device Z (deg/s)'),
                       ('drift_angle', 'Drift angle (deg)')):
        curve = series(key, 'Log')
        if np.isfinite(curve[2]).any():
            yield title, [curve]


def _channels(motion, record):
    t = np.asarray(motion['time'], dtype='float64')
    contact = motion.get('contact', True)
    for key, title, factor in _TIRES:
        if motion.get(key) is not None:
            values = np.asarray(motion[key], dtype='float64') * factor
            if key not in ('wheel_angle', 'loads'):
                values = np.where(contact, values, np.nan)
            yield title, [(w, t, v) for w, v in zip(WHEELS, values.T)]

    for key, title in (('sideslip', 'Sideslip (deg)'),
                       ('yaw_rate', 'Yaw rate (deg/s)'),
                       ('yaw', 'Yaw (deg)'), ('roll', 'Roll (deg)'),
                       ('pitch', 'Pitch (deg)')):
        if motion.get(key) is not None:
            yield title, [('Model', t, np.degrees(motion[key]))]
    if 'rack' in motion:
        yield 'Rack travel (mm)', [('Prescribed', t, motion['rack'] * 1000)]
    if 'gps_separation' in motion:
        yield 'GPS separation (m)', [('Gap', t, motion['gps_separation'])]

    inputs = record.get('inputs', {})
    stamps = np.asarray(inputs.get('time', []), dtype='float64')
    speed = []
    if motion.get('speed') is not None:
        model = np.asarray(motion['speed'], dtype='float64')
        speed.append(('Model', t, model * 3.6))
    if stamps.size:
        if record.get('speed') is not None:
            log = np.asarray(record['speed'], dtype='float64')
            speed.append(('Log', stamps, log * 3.6))
        assumed = record.get('assumed', {})
        pedals = [(k.title() + ('*' if assumed.get(k) else ''), stamps,
                   np.asarray(inputs[k], dtype='float64') * 100)
                  for k in ('drive', 'brake') if inputs.get(k) is not None]
        if pedals:
            yield 'Pedals (%)', pedals
        if inputs.get('steering') is not None:
            yield 'Steering (deg)', [
                ('Adjusted', stamps, np.degrees(inputs['steering']))]
    if speed:
        yield 'Speed (km/h)', speed
    yield from _logged(record, t[-1])


def _segments(t, values, start, end):
    # Include a neighbor on each side for lines crossing the viewport.
    left = max(0, t.searchsorted(start) - 1)
    right = t.searchsorted(end, side='right') + 1
    t, values = t[left:right], values[left:right]
    valid = np.isfinite(t) & np.isfinite(values)
    edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    for a, b in edges.reshape(-1, 2):
        yield t[a:b], values[a:b]


class MotionTraces(W.QWidget):
    """Display one channel at a time and request seeks in run seconds."""

    seeked = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(105)
        self.setStyleSheet("""
            QComboBox, QComboBox QAbstractItemView {
                background: #203148; color: #edf5ff;
                border: 1px solid #364c67; border-radius: 4px;
                padding: 3px 6px; font-size: 12px;
                selection-background-color: #375679;
            }
            QComboBox:hover { border-color: #54dafa; }
            QLabel { background: transparent; font: bold 12px; }
        """)
        row = W.QHBoxLayout(self)
        row.setContentsMargins(10, 6, 10, 0)
        row.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.channel = W.QComboBox()
        self.channel.setAccessibleName('Motion channel')
        row.addWidget(self.channel)
        self.legend = []
        for color in WHEEL_COLORS:
            label = W.QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet(f'color: {color}')
            policy = W.QSizePolicy.Policy
            label.setSizePolicy(policy.Ignored, policy.Fixed)
            label.setFixedHeight(24)
            self.legend.append(label)
            row.addWidget(label, 1)
        self.span = W.QComboBox()
        self.span.setAccessibleName('Time window')
        self.span.addItem('Full run', 0)
        for seconds in (5, 15, 30):
            self.span.addItem(f'{seconds} s', seconds)
        row.addWidget(self.span)
        self.channel.currentIndexChanged.connect(self._refresh)
        self.span.currentIndexChanged.connect(self._refresh)
        self.clear()

    def sizeHint(self):
        return QSize(850, 140)

    def clear(self):
        self._channels = {}
        self._drag = False
        self._time = 0.
        self._limits = (0., 0.)
        self.channel.clear()
        self.setEnabled(False)
        self._refresh()

    def set_run(self, motion, record):
        self.clear()
        if not len(motion['time']):
            return
        t = motion['time']
        self._limits = (float(t[0]), float(t[-1]))
        self._time = self._limits[0]
        self._channels = dict(_channels(motion, record or {}))
        self.channel.addItems(list(self._channels))
        self.setEnabled(bool(self._channels))

    def _refresh(self):
        self._cache = None
        self._curves = self._channels.get(self.channel.currentText(), [])
        self.set_time(self._time)

    def set_time(self, seconds):
        start, end = self._limits
        self._time = min(end, max(start, seconds))
        self.wheel_speeds: list[float | None] = [None] * 4
        for j, (_, t, v) in enumerate(self._channels.get(_SPEEDS, [])):
            self.wheel_speeds[j] = _sample(self._time, t, v)
        span = self.span.currentData()
        if span and span < end - start:
            # Reuse the background until the cursor leaves the middle half.
            if self._drag or (self._cache is not None and
                              abs(self._time - self._center) <= span / 4):
                start, end = self._window
            else:
                start = max(start, min(self._time - span / 2, end - span))
                end = start + span
        self._window = start, end
        self._center = (start + end) / 2
        for i, label in enumerate(self.legend):
            if i >= len(self._curves):
                label.clear()
                continue
            name, t, v = self._curves[i]
            value = _sample(self._time, t, v)
            text = f'{value:.1f}' if np.isfinite(value) else 'Gap'
            label.setText(f'{name}  {text}')
        self.update()

    def _plot(self):
        return QRectF(58, 40, self.width() - 82, self.height() - 65)

    def _seek(self, x):
        r = self._plot()
        fraction = max(0., min(1., (x - r.left()) / r.width()))
        start, end = self._window
        self.seeked.emit(start + fraction * (end - start))

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self._curves
                and self._plot().contains(event.position())):
            self._drag = True
            self._seek(event.position().x())

    def mouseMoveEvent(self, event):
        if self._drag:
            self._seek(event.position().x())

    def mouseReleaseEvent(self, event):
        if self._drag and event.button() == Qt.MouseButton.LeftButton:
            self._drag = False
            self.set_time(self._time)

    def _x(self, t):
        start, end = self._window
        r = self._plot()
        return r.left() + (t - start) * r.width() / (end - start or 1)

    def _background(self):
        image = QPixmap(self.size())
        image.fill(QColor(_NAVY))
        r = self._plot()
        segments = [(color, t, v)
                    for color, (_, times, values)
                    in zip(WHEEL_COLORS, self._curves)
                    for t, v in _segments(times, values, *self._window)]
        reference = self.channel.currentText() == _TIRES[0][1]
        low = min([0.] + [v.min() for _, _, v in segments])
        high = max([100. if reference else 0.] +
                   [v.max() for _, _, v in segments])
        margin = (high - low or 1) * .08
        high += margin
        low -= margin

        def y(value):
            return r.bottom() - (value - low) * r.height() / (high - low)

        with QPainter(image) as p:
            font = p.font()
            font.setPixelSize(12)
            p.setFont(font)
            for level in (low, high, 0.):
                p.setPen(QColor('#354760'))
                p.drawLine(QPointF(r.left(), y(level)),
                           QPointF(r.right(), y(level)))
                if not level or (reference and abs(y(100) - y(level)) < 15):
                    continue
                p.setPen(QColor('#b6c8dc'))
                p.drawText(QRectF(0, y(level) - 9, 51, 18), _RIGHT,
                           f'{level:.1f}' if abs(level) < 10
                           else f'{level:.0f}')
            ticks = np.linspace(*self._window, 5, dtype='float64')
            for t in np.unique(ticks):
                x = self._x(t)
                p.setPen(QColor('#26384e'))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                p.setPen(QColor('#b6c8dc'))
                p.drawText(QRectF(min(x - 37, self.width() - 74),
                                  r.bottom() + 3, 74, 20),
                           Qt.AlignmentFlag.AlignCenter, f'{t:.2f} s')
            if reference:
                p.setPen(QColor('#ff919c'))
                p.drawText(QRectF(0, y(100) - 9, 51, 18), _RIGHT, '100%')
                p.setPen(QPen(QColor('#ff7885'), 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(r.left(), y(100)),
                           QPointF(r.right(), y(100)))
            p.setClipRect(r.adjusted(-1, -1, 1, 1))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for color, t, v in segments:
                points = QPolygonF([QPointF(a, b)
                                    for a, b in zip(self._x(t), y(v))])
                if points.size() == 1:
                    p.setPen(QPen(QColor(color), 4))
                    p.drawPoint(points.at(0))
                else:
                    p.setPen(QPen(QColor(color), 1.6))
                    p.drawPolyline(points)
        return image

    def paintEvent(self, event):
        with QPainter(self) as p:
            if not self._curves:
                p.fillRect(self.rect(), QColor(_NAVY))
                p.setPen(QColor('#b6c8dc'))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           'No motion traces')
                return
            key = self.size(), self._window
            if self._cache != key:
                self._image = self._background()
                self._cache = key
            p.drawPixmap(0, 0, self._image)
            r = self._plot()
            x = self._x(self._time)
            p.setPen(QPen(QColor('#ffffff'), 1.5))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
