"""A self-contained comparison of two aligned telemetry captures."""

import math

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget,
)

from .telemetry import _HEAT, _ROW


_COMMANDS = ("steer_rad", "throttle", "brake", "gear", "clutch")
_REQUIRED_FINITE = (
    "time_s", *_COMMANDS, "rpy_rad", "yaw_rate_rad_s", "fz_n",
    "travel_m", "fx_n", "fy_n", "speed_m_s",
)
_CORNERS = ("FL", "FR", "RL", "RR")


def _channels():
    channels = [
        ("Roll change (deg)", "rpy_rad", 0, 180 / np.pi, True),
        ("Pitch change (deg)", "rpy_rad", 1, 180 / np.pi, True),
        ("Yaw rate (deg/s)", "yaw_rate_rad_s", None, 180 / np.pi, False),
        ("Front load R-L (N)", "fz_n", (1, 0), 1, False),
        ("Rear load R-L (N)", "fz_n", (3, 2), 1, False),
    ]
    for key, title, unit, scale in (
        ("fz_n", "Load", "N", 1), ("travel_m", "Travel +bump", "mm", 1000),
        ("fx_n", "Tire Fx", "N", 1), ("fy_n", "Tire Fy", "N", 1),
    ):
        channels.extend((f"{title} {corner} ({unit})", key, index,
                         scale, False)
                        for index, corner in enumerate(_CORNERS))
    channels.append(("Speed (m/s)", "speed_m_s", None, 1, False))
    return channels


_CHANNELS = _channels()
_PRECISION = {"tread_c": 4, "carcass_c": 5, "gas_c": 6, "tire_kpa": 6,
              "tire_wear": 8, "grip_factor": 7}
_HEAT_CHANNELS = [
    (f"{title} {corner} ({unit})", key, index, 1, False)
    for key, title, unit in (
        ("tread_c", "Tread", "C"), ("carcass_c", "Carcass", "C"),
        ("gas_c", "Gas", "C"), ("tire_kpa", "Tire pressure", "kPa"),
        ("tire_wear", "Tire wear", "fraction"),
        ("grip_factor", "Grip factor", "unitless"),
    )
    for index, corner in enumerate(_CORNERS)
]


def _validate(result):
    if not isinstance(result, dict):
        raise ValueError("results must be dictionaries of numpy arrays")
    names = set(result)
    heat = names.intersection(_HEAT)
    if heat and heat != set(_HEAT):
        raise ValueError("thermal fields must be supplied together")
    if names != set(_ROW.names) | heat:
        raise ValueError("results must contain every native telemetry field")
    time = result["time_s"]
    if not isinstance(time, np.ndarray) or time.ndim != 1 or len(time) < 2:
        raise ValueError("at least two telemetry rows are required")
    count = len(time)
    copied = {}
    for name in _ROW.names:
        value = result[name]
        dtype = _ROW.fields[name][0]
        shape = dtype.shape
        if (not isinstance(value, np.ndarray)
                or value.shape != (count, *shape)
                or value.dtype.kind not in "iuf"):
            raise ValueError(f"invalid telemetry field: {name}")
        if name in _REQUIRED_FINITE and not np.isfinite(value).all():
            raise ValueError(f"non-finite telemetry field: {name}")
        copied[name] = value.copy()
    for name in _HEAT if heat else ():
        value = result[name]
        if (not isinstance(value, np.ndarray) or value.shape != (count, 4)
                or value.dtype.kind not in "iuf"
                or not np.isfinite(value).all()):
            raise ValueError(f"invalid thermal field: {name}")
        if name in ("tire_kpa", "grip_factor") and np.any(value < 0):
            raise ValueError(f"{name} must be nonnegative")
        if name == "tire_wear" and np.any((value < 0) | (value > 1)):
            raise ValueError("tire_wear must lie in [0, 1]")
        copied[name] = value.copy()
    if (time[0] < 0 or not np.allclose(
            np.diff(time), 0.003, rtol=0, atol=1e-10)):
        raise ValueError("telemetry clock must advance by 3 ms")
    return copied


def _series(result, channel):
    _, key, index, scale, relative = channel
    values = result[key]
    if isinstance(index, tuple):
        values = values[:, index[0]] - values[:, index[1]]
    elif index is not None:
        values = values[:, index]
    values = values * scale
    return values - values[0] if relative else values


def _tick(value, step):
    if step < 1e-9 and abs(value) <= step * 100:
        return f"{value:.2e}" if value else "0"
    decimals = max(0, min(12, -math.floor(math.log10(step)) + 1))
    if abs(value) < 0.5 * 10 ** -decimals:
        value = 0
    return f"{value:,.{decimals}f}"


class _Plot(QWidget):
    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = None
        self.index = 0
        self.delta = False
        self.setMinimumSize(240, 120)
        self.setMouseTracking(True)

    def frame(self):
        return QRectF(90, 14, max(1, self.width() - 130),
                      max(1, self.height() - 47))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#101c29"))
        frame = self.frame()
        painter.setPen(QPen(QColor("#405265"), 1))
        painter.drawRect(frame)
        if not self.isEnabled() or self.values is None:
            painter.setPen(QColor("#c1ced9"))
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter,
                             "Pending changes - apply to compare"
                             if not self.isEnabled()
                             else "No comparison loaded")
            return
        time, a, b = self.values
        curves = ((b - a, "#d8a5ff"),) if self.delta else (
            (a, "#59d6c0"), (b, "#ffbd75"))
        low = min(float(values.min()) for values, _ in curves)
        high = max(float(values.max()) for values, _ in curves)
        if self.delta:
            low, high = min(low, 0), max(high, 0)
        if high == low:
            margin = max(abs(low) * 0.01, 1e-9)
            low -= margin
            high += margin
        pad = (high - low) * 0.06
        low, high = low - pad, high + pad
        painter.setPen(QColor("#b7c8d6"))
        step = (high - low) / 2
        width = frame.left() - 6
        metrics = painter.fontMetrics()
        if self.delta:
            zero = frame.bottom() - frame.height() * -low / (high - low)
        for fraction in (0, 0.5, 1):
            value = high - fraction * (high - low)
            y = frame.top() + fraction * frame.height()
            if self.delta and abs(y - zero) < 18:
                continue
            label = _tick(value, step)
            if (metrics.horizontalAdvance(label) > width
                    and abs(value) <= step * 1000):
                label = f"{value:.3e}"
            # Tiny changes around a large baseline need every digit.
            extent = max(width, metrics.horizontalAdvance(label) + 1)
            painter.save()
            painter.scale(width / extent, 1)
            painter.drawText(QRectF(0, y - 9, extent, 18),
                             Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter, label)
            painter.restore()
        for fraction in (0, 0.5, 1):
            x = frame.left() + fraction * frame.width()
            painter.drawText(QRectF(x - 40, frame.bottom() + 4, 80, 20),
                             Qt.AlignmentFlag.AlignCenter,
                             f"{time[-1] * fraction:.3f} s")
        if self.delta:
            painter.drawText(QRectF(0, zero - 9, frame.left() - 6, 18),
                             Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter, "0")
        painter.save()
        painter.setClipRect(frame.adjusted(-1, -1, 1, 1))
        if self.delta:
            painter.setPen(QPen(QColor("#a5b5c5"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(frame.left(), zero),
                             QPointF(frame.right(), zero))
        for values, color in curves:
            painter.setPen(QPen(QColor(color), 1.6))
            path = QPainterPath()
            # Retain extrema in each pixel column for long captures.
            edges = np.linspace(0, len(time), min(len(time),
                                max(2, int(frame.width()))) + 1, dtype="int64")
            indices = []
            for start, end in zip(edges[:-1], edges[1:]):
                segment = values[start:end]
                picks = {start, end - 1, start + int(segment.argmin()),
                         start + int(segment.argmax())}
                indices.extend(sorted(picks))
            for j, index in enumerate(indices):
                x = frame.left() + frame.width() * time[index] / time[-1]
                y = frame.bottom() - frame.height() * (
                    float(values[index]) - low) / (high - low)
                if j:
                    path.lineTo(QPointF(x, y))
                else:
                    path.moveTo(QPointF(x, y))
            painter.drawPath(path)
        x = frame.left() + frame.width() * time[self.index] / time[-1]
        painter.setPen(QPen(QColor("#e5eef6"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
        for number, (values, color) in enumerate(curves):
            y = frame.bottom() - frame.height() * (
                float(values[self.index]) - low) / (high - low)
            painter.setPen(QPen(QColor(color), 2))
            painter.setBrush(QColor("#101c29"))
            point = QPointF(x, y)
            if number == 0:
                painter.drawEllipse(point, 5, 5)
            else:
                painter.drawRect(QRectF(x - 4, y - 4, 8, 8))
        painter.restore()

    def _seek(self, event):
        if self.values is not None:
            frame = self.frame()
            fraction = max(0.0, min(1.0, (event.position().x()
                                          - frame.left()) / frame.width()))
            time = self.values[0]
            target = fraction * time[-1]
            index = int(np.searchsorted(time, target))
            index = min(index, len(time) - 1)
            if index and target - time[index - 1] < time[index] - target:
                index -= 1
            self.seek.emit(index)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._seek(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek(event)


class PairView(QWidget):
    """Overlay one selected telemetry channel and inspect aligned samples.

    Select a channel, drag or click the plot, use the slider, or use the
    left/right arrow keys to step. Inputs are copied on successful loading.
    Invalid input clears the comparison and raises ValueError.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._results = None
        self._channels = _CHANNELS
        self.channel = QComboBox()
        self.channel.addItems([item[0] for item in _CHANNELS])
        self.delta = QCheckBox("Difference B - A")
        self.delta.setToolTip("Show B minus A relative to zero")
        self.plot = _Plot()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.readout = QLabel("A / B / B-A: --")
        self.commands = QLabel("Commands: --")
        self.commands.setWordWrap(True)
        self.note = QLabel("Row 0: initial snapshot; later commands apply "
                           "over the preceding interval.")
        self.note.setWordWrap(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(QLabel("Channel"))
        top.addWidget(self.channel, 1)
        top.addWidget(self.delta)
        layout.addLayout(top)
        self.legend = QLabel(
            '<span style="color:#59d6c0">A: circle</span>'
            '&nbsp;&nbsp;&nbsp; <span style="color:#ffbd75">B: square</span>'
            '&nbsp;&nbsp;&nbsp; <span style="color:#d8a5ff">'
            'Difference B - A</span>')
        self.legend.setStyleSheet("background-color: #101c29;")
        layout.addWidget(self.legend)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.readout)
        layout.addWidget(self.commands)
        layout.addWidget(self.note)
        self.channel.currentIndexChanged.connect(self._refresh)
        self.delta.toggled.connect(self._refresh)
        self.slider.valueChanged.connect(self._refresh)
        self.plot.seek.connect(self.slider.setValue)
        self._refresh()

    def set_results(self, a, b):
        """Copy and validate aligned 3 ms captures and identical commands."""
        try:
            a, b = _validate(a), _validate(b)
            if ("tread_c" in a) != ("tread_c" in b):
                raise ValueError("captures must have matching thermal fields")
            if (a["time_s"].shape != b["time_s"].shape
                    or not np.allclose(a["time_s"], b["time_s"],
                                       rtol=0, atol=1e-10)):
                raise ValueError("telemetry clocks are not aligned")
            if any(not np.array_equal(a[key], b[key]) for key in _COMMANDS):
                raise ValueError("command signals differ")
        except ValueError:
            self.clear()
            raise
        self._set_channels("tread_c" in a)
        self._results = (a, b)
        self.slider.setRange(0, len(a["time_s"]) - 1)
        self.slider.setValue(0)
        self._refresh()

    def clear(self):
        self._results = None
        self._set_channels(False)
        self.slider.setRange(0, 0)
        self.plot.index = 0
        self._refresh()

    def _set_channels(self, heat):
        selected = self.channel.currentText()
        self._channels = _CHANNELS + (_HEAT_CHANNELS if heat else [])
        self.channel.blockSignals(True)
        self.channel.clear()
        self.channel.addItems([item[0] for item in self._channels])
        index = self.channel.findText(selected)
        self.channel.setCurrentIndex(max(0, index))
        self.channel.blockSignals(False)

    def _refresh(self, *args):
        if self._results is None:
            self.plot.values = None
            self.plot.update()
            self.readout.setText("A / B / B-A: --")
            self.commands.setText("Commands: --")
            return
        a, b = self._results
        index = self.slider.value()
        channel = self._channels[self.channel.currentIndex()]
        av, bv = _series(a, channel), _series(b, channel)
        time = a["time_s"] - a["time_s"][0]
        self.plot.values = (time, av, bv)
        self.plot.index = index
        self.plot.delta = self.delta.isChecked()
        self.plot.update()
        digits = _PRECISION.get(channel[1], 3)
        difference = bv[index] - av[index]
        delta = (f"{difference:+.3e}" if 0 < abs(difference) < 10**-digits
                 else f"{difference:+.{digits}f}")
        self.readout.setText(
            f"t {time[index]:.3f} s   A {av[index]:.{digits}f}   "
            f"B {bv[index]:.{digits}f}   B-A {delta}")
        self.commands.setText(
            f"Handwheel {np.degrees(a['steer_rad'][index]):+.1f} deg   "
            f"Gas {a['throttle'][index]:.3f}   "
            f"Brake {a['brake'][index]:.3f}   "
            f"Gear {a['gear'][index]:g}   "
            f"Clutch engagement {a['clutch'][index]:.3f}")

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if event.key() == Qt.Key.Key_Left else 1
            self.slider.setValue(self.slider.value() + step)
            event.accept()
        else:
            super().keyPressEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
