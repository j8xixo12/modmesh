# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Inspect independent log and replay snapshots."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ...multibody.suspension import racechrono, tire_analysis as tires
from . import _channels, _plots
from ._comparison import _Overlay, _trace

_COLORS = (_plots.CURRENT_COLOR, _plots.PREVIOUS_COLOR,
           (156, 72, 169), (41, 137, 74))
_FIELDS = (('wheel_speed', "Wheel speed"), ('tire_pressure', "Pressure"),
           ('tire_temp', "Temperature"))


def _value(values, index):
    if values is None or index is None or not np.isfinite(values[index]):
        return "--"
    return f"{values[index]:.2f}"


class _Recording(QtWidgets.QWidget):
    """One native sample drives the four cards and every trace cursor."""

    def __init__(self, driver):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        if driver is None:
            layout.addWidget(QtWidgets.QLabel(
                "Open a RaceChrono CSV in Driving, then reopen Tires."))
            return

        self.driver = driver
        self.time = driver['time']
        self.gaps = racechrono.time_gaps(self.time)
        self.samples = {}
        self.cards = {}
        cards = QtWidgets.QHBoxLayout()
        layout.addLayout(cards)
        for wheel, color in zip(_channels.WHEELS, _COLORS):
            card = QtWidgets.QLabel()
            card.setStyleSheet(
                f"border-top: 3px solid rgb{color}; padding: 6px;")
            self.cards[wheel] = card
            cards.addWidget(card, 1)

        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.clock = QtWidgets.QLabel()
        self.clock.setMinimumWidth(self.fontMetrics().horizontalAdvance(
            f"{self.time[-1]:.3f} s  Log gap"))
        self.seek = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.seek.setRange(0, len(self.time) - 1)
        row.addWidget(self.clock)
        row.addWidget(self.seek, 1)
        row.addWidget(QtWidgets.QLabel("Hover to seek  |  -- missing"))
        sources = QtWidgets.QPushButton("Sources and statistics")
        row.addWidget(sources)
        sources.clicked.connect(self._sources)

        self.readout = QtWidgets.QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid, 1)
        self.plots = {}
        for field, title in _FIELDS:
            _, unit, scale = _channels.DRIVER_CHANNELS[f'{field}_fl']
            series = {}
            for wheel in _channels.WHEELS:
                key = f'{field}_{wheel.lower()}'
                if key in driver['data']:
                    series[wheel] = driver['data'][key] * scale
            self.samples[field] = series
            self._plot(field, title, unit, series, _channels.WHEELS)
        if 'drift_angle' in driver['data']:
            self.drift = driver['data']['drift_angle'] * _channels.DEG
            self._plot('drift', "Logged drift angle", "deg",
                       {'Drift': self.drift})

        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.yaw = QtWidgets.QComboBox()
        self.yaw.addItems(["Unconfirmed", "Positive left", "Positive right"])
        controls.addWidget(QtWidgets.QLabel("Logged Z rate"))
        controls.addWidget(self.yaw)
        self.widths = []
        for axle in ("Front", "Rear"):
            width = QtWidgets.QDoubleSpinBox()
            width.setDecimals(3)
            width.setRange(0., 10.)
            width.setSingleStep(.01)
            width.setSpecialValueText("Unknown")
            width.setSuffix(" m")
            controls.addWidget(QtWidgets.QLabel(f"{axle} track"))
            controls.addWidget(width)
            self.widths.append(width)
            width.valueChanged.connect(self._refresh)
        self.yaw.currentIndexChanged.connect(self._refresh)
        self.seek.valueChanged.connect(self._show_sample)
        self._refresh()
        for index, plot in enumerate(self.plots.values()):
            span = 2 if index == len(self.plots) - 1 and not index % 2 else 1
            grid.addWidget(plot, index // 2, index % 2, 1, span)
        coverage = np.zeros(len(self.time), dtype='int32')
        for series in self.samples.values():
            for values in series.values():
                coverage += np.isfinite(values)
        self.seek.setValue(int(coverage.argmax()))
        if not self.plots:
            grid.addWidget(QtWidgets.QLabel(
                "No usable wheel, drift or acceleration channels. "
                "Check Sources for import notes."))
        note = QtWidgets.QLabel(
            "Residual = right - left speed - left-positive yaw x track. "
            "Confirm the vertical axis and track first. Steering, rolling "
            "radii and timing affect this difference. Demand = hypot(ax, ay). "
            "These signals cannot establish slip or grip. "
            "Use Free driving for modeled tire utilization.")
        note.setWordWrap(True)
        layout.addWidget(note)

    def _sources(self):
        lines = ["Channel                    valid         min        mean"
                 "         max"]

        def summary(label, values):
            valid = values[np.isfinite(values)]
            if valid.size:
                lines.append(f"{label:24} {valid.size:7} {valid.min():11.4f}"
                             f" {valid.mean():11.4f} {valid.max():11.4f}")

        for field, title in _FIELDS:
            for wheel, values in self.samples[field].items():
                unit = _channels.DRIVER_CHANNELS[f'{field}_fl'][1]
                summary(f"{title} {wheel} ({unit})", values)
        for key in ('ax', 'ay', 'demand'):
            summary(f"{key} (g)", self.data[key])
        for axle in ('front', 'rear'):
            for key, values in self.data[axle].items():
                summary(f"{axle} {key} (m/s)", values)
        if 'drift' in self.plots:
            summary("Logged drift (deg)", self.drift)
        lines.append(f"\n{len(self.time)} rows, {self.gaps.sum()} time gaps."
                     " Sources and original units:")
        for key, source in self.driver['sources'].items():
            unit = self.driver['units'][key]
            lines.append(f"{key}: {source or 'unspecified'} [{unit}]")
        box = _text()
        box.setParent(self, QtCore.Qt.WindowType.Dialog)
        box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setWindowTitle("Logged sources, original units and notes")
        box.setPlainText('\n'.join(lines + self.driver['notes']))
        box.resize(710, 420)
        box.show()

    def _plot(self, key, title, unit, series, order=None):
        curves = []
        for i, label in enumerate(order or series):
            values = series.get(label)
            if values is not None and np.isfinite(values).any():
                x, y = _trace(self.time, self.time, values)
                curves.append((label, x, y, _COLORS[i], False))
        if not curves and key not in self.plots:
            return
        if key not in self.plots:
            plot = _Overlay()
            plot.set_title(title)
            plot.set_xlabel("Log time (s)")
            plot.set_ylabel(unit)
            plot.inspected.connect(self._hover)
            self.plots[key] = plot
        self.plots[key].set_curves(curves)

    def _refresh(self):
        front, rear = (w.value() or None for w in self.widths)
        sign = (None, 1, -1)[self.yaw.currentIndex()]
        self.data = tires.recorded(self.driver, front, rear, sign)
        if 'demand' not in self.plots:
            self._plot('demand', "Acceleration", "g", {
                key: self.data[key] for key in ('ax', 'ay', 'demand')})
        series = {}
        for axle in ('front', 'rear'):
            series[axle.title() + ' R-L'] = self.data[axle]['difference']
            series[axle.title() + ' residual'] = self.data[axle]['residual']
        self._plot('axle', "Axle speeds", "m/s", series)
        self._show_sample(self.seek.value())

    def _hover(self, seconds):
        if seconds is None:
            self._show_sample(self.seek.value())
            return
        i = self.time.searchsorted(seconds)
        if 0 < i < len(self.time) and seconds != self.time[i]:
            if self.gaps[i - 1]:
                self._show_sample(None, seconds)
                return
            if seconds - self.time[i - 1] < self.time[i] - seconds:
                i -= 1
        with QtCore.QSignalBlocker(self.seek):
            self.seek.setValue(min(i, len(self.time) - 1))
        self._show_sample(self.seek.value())

    def _show_sample(self, index, seconds=None):
        if index is not None:
            seconds = self.time[index]
        self.clock.setText(f"{seconds:.3f} s" + (
            "  Log gap" if index is None else ""))
        for plot in self.plots.values():
            plot.set_cursor(seconds)
        for wheel, card in self.cards.items():
            lines = [f"<b>{wheel}</b>"]
            for field, title in _FIELDS:
                unit = _channels.DRIVER_CHANNELS[f'{field}_fl'][1]
                value = _value(self.samples[field].get(wheel), index)
                lines.append(f"{title} &nbsp; <b>{value}</b> {unit}")
            card.setText("<br>".join(lines))
        info = [f"Demand  {_value(self.data['demand'], index)} g"]
        for axle in ('front', 'rear'):
            value = _value(self.data[axle]['residual'], index)
            info.append(f"{axle.title()} residual  {value} m/s")
        if 'drift' in self.plots:
            value = _value(self.drift, index)
            info.append(f"Logged drift  {value} deg")
        self.readout.setText("     |     ".join(info))


def _loads(label, result):
    lines = [f"\n{label}   k N/mm    min N   mean N    max N     SD N"
             "   peak mm   zero rows"]
    for i, corner in enumerate(_channels.WHEELS):
        values = [result[k][i] for k in ('rate', 'minimum', 'mean',
                                         'maximum', 'std')]
        peak = result['deflection'][:, i].max()
        lines.append(f"{corner} " + ''.join(f"{v:9.2f}" for v in values)
                     + f"{peak:10.3f} {result['unloaded'][i]:10}")
    peaks = result['deflection'].max(axis=0)
    for scale in (.9, 1.1):
        values = ', '.join(f"{peak / scale:.2f}" for peak in peaks)
        lines.append(f"At {scale:g} x k, fixed loads: {values} mm (peaks)")
    return lines


def _comparison(store, stem):
    lines = [
        "Modeled loads. Peak mm = max Fz / effective vertical rate",
        "(including rigid multiplier). Static equivalent ignores damping.",
        "Zero load warns of model unloading; actual lift is unknown.",
    ]
    try:
        result = tires.sensitivity(store, stem)
    except ValueError as exc:
        lines.append(f"\nA/B unavailable: {exc}")
        return '\n'.join(lines)

    for slot in ('A', 'B'):
        info = store.summary(stem, slot)
        lines.append(f"\n{slot}: {info['path']} from {info['start']:g} s"
                     f" for {info['duration']:g} s")
        lines.extend(_loads(slot, result[slot]))
        if info['grip_warning']:
            lines.append("Replay grip warning: imposed demand was not cut.")
        if info['lift_time'] is not None:
            lines.append(f"Model unloading at {info['lift_time']:g} s.")
    lines.extend([
        "\nIllustrative relative index, higher first. Fixed replay loads.",
        "Sample mean of sum(weight x (Fz / 4000 N)^p) over wheels.",
        "p models load dependence. Front weight brackets unknown pressure",
        "and temperature effects relative to rear (1). No calibration.",
        "No absolute reserve or pace prediction. That needs measured",
        "force vs slip, load and camber under known operating conditions.",
        "",
        "    p   front             A             B        B - A    first",
    ])
    for row in result['rows']:
        x, y = row['A'], row['B']
        lines.append(f"{row['exponent']:5.2f} {row['front_factor']:7.2f}"
                     f" {x:13.8f} {y:13.8f} {y - x:+12.4g}    {row['winner']}")
    lines.append("\nRanking reversal within sampled scenarios: "
                 + ("yes" if result['reversal'] else "no"))
    return '\n'.join(lines)


def _text():
    box = QtWidgets.QPlainTextEdit()
    box.setReadOnly(True)
    box.setFont(QtGui.QFontDatabase.systemFont(
        QtGui.QFontDatabase.SystemFont.FixedFont))
    return box


def open_tires(parent, store, stem, driver):
    """Show a modeless snapshot. Reopen after changing the log or slots."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle(f"Tire analysis snapshot: {stem or 'no vehicle'}")
    layout = QtWidgets.QVBoxLayout(dialog)
    tabs = QtWidgets.QTabWidget()
    layout.addWidget(tabs)
    tabs.addTab(_Recording(driver), "Current driving log")
    comparison = _text()
    comparison.setPlainText(_comparison(store, stem))
    tabs.addTab(comparison, "Saved A/B replays")
    if driver is None:
        tabs.setCurrentIndex(1)
    dialog.resize(960, 760)
    dialog.show()
    return dialog

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
