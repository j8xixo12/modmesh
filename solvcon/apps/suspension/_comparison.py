# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Lap comparisons from the log and setup comparisons from MBS replays."""

import collections
import os

import numpy as np
from PySide6 import QtCore, QtWidgets

from ...multibody.suspension import driving, racechrono
from . import _channels, _plots

__all__ = [
    'DrivingPage',
    'SetupComparison',
    'lap_choices',
]

COLORS = (_plots.CURRENT_COLOR, _plots.PREVIOUS_COLOR)
DISTANCES = {'speed': "Speed integral", 'distance_traveled': "Log distance"}


class _Overlay(_plots.KCPlot):
    """Inspect a trace or show a GPS path or G-G plot on equal scales."""

    inspected = QtCore.Signal(object)

    def __init__(self):
        super().__init__("", "", "")
        self.setMouseTracking(True)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.equal_axes or self.limits() is None:
            return
        pos = event.position()
        inside = self._lineplot_rect().contains(pos.toPoint())
        self.inspected.emit(self._to_data(pos)[0] if inside else None)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.inspected.emit(None)

    def marker(self, label):
        """Pick the nearest sample, without interpolating a gear or gap."""
        return None if self.equal_axes else self.nearest_sample(label)


class _Comparison(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.controls = QtWidgets.QHBoxLayout()
        layout.addLayout(self.controls)
        self.channel = QtWidgets.QComboBox()
        self.plot = _Overlay()
        self.delta = _Overlay()
        self.delta.hide()
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.plot, 5)
        row.addWidget(self.delta, 3)
        row.addWidget(self.details, 4)
        layout.addLayout(row, 1)
        self.readout = QtWidgets.QLabel()
        policy = QtWidgets.QSizePolicy.Policy
        self.readout.setSizePolicy(policy.Ignored, policy.Fixed)
        layout.addWidget(self.readout)
        for plot in (self.plot, self.delta):
            plot.inspected.connect(self._inspect)

    def _units(self, x, y, change):
        self._xunit, self._unit, self._change = x, y, change
        self._inspect(None)

    def _inspect(self, x):
        for plot in (self.plot, self.delta):
            plot.set_cursor(x)
        if not self.plot.labels() or self.plot.equal_axes:
            self.readout.clear()
            return
        if x is None:
            self.readout.setText("Hover for nearest samples. Wheel: zoom. "
                                 "Drag: pan. Double click: reset.")
            return
        fields = [f"{x:.3f} {self._xunit}"]
        for plot in (self.plot, self.delta):
            for label in plot.labels():
                value = plot.marker(label)
                name, unit = (label, self._unit) if label else self._change
                text = (f"{value:.5g} {unit}" if value is not None
                        and np.isfinite(value) else "--")
                fields.append(f"{name}: {text}")
        self.readout.setText("     |     ".join(fields))

    def _clear(self, message):
        for plot in (self.plot, self.delta):
            plot.set_title("")
            plot.set_xlabel("")
            plot.set_ylabel("")
            plot.set_curves([])
        self._inspect(None)
        self.delta.hide()
        self.details.setPlainText(message)


def _trace(time, x, y, last=None):
    """Break the drawn line where consecutive samples are too far apart."""
    gaps = np.flatnonzero(racechrono.time_gaps(time, last=last)) + 1
    if len(gaps):
        between = (x[gaps - 1] + x[gaps]) * 0.5
        return np.insert(x, gaps, between), np.insert(y, gaps, np.nan)
    return x, y


def lap_choices(spans):
    """Label repeated lap numbers consistently in Driving and Log replay."""
    counts = collections.Counter(n for n, _, _ in spans)
    seen = collections.Counter()
    for number, start, end in spans:
        label = f"Lap {number}"
        if counts[number] > 1:
            seen[number] += 1
            label += f", part {seen[number]}"
        yield label, start, end - start


def _lap_details(name, lap):
    data = lap['data']
    lines = [f"{name}: {lap['time'][-1]:.3f} s of samples", *lap['notes']]
    for key, values in lap['distances'].items():
        lines.append(f"{DISTANCES[key]}: {values[-1]:.1f} m")
    for key, label in (('accuracy', "GPS accuracy"), ('gps_rate', "GPS rate")):
        if key in data and np.isfinite(data[key]).any():
            unit = _channels.DRIVER_CHANNELS[key][1]
            source = lap['sources'].get(key) or "unspecified source"
            lines.append(f"Median {label}: {np.nanmedian(data[key]):.2f} "
                         f"{unit} ({source})")
    for key, label in (('brake_pos', "Brake > 0%"),
                       ('accelerator_pos', "Accelerator > 95%")):
        if key in lap['pedals']:
            active, covered = lap['pedals'][key]
            lines.append(f"{label}: {active:.2f} of {covered:.2f} s covered")
    return lines


class DrivingPage(_Comparison):
    """Inspect the same channels with or without a successful replay."""

    def __init__(self, open_log, use_lap):
        super().__init__()
        self.open_log = QtWidgets.QPushButton("Open log...")
        self.open_log.clicked.connect(open_log)
        self.reference = QtWidgets.QComboBox()
        self.other = QtWidgets.QComboBox()
        self.axis = QtWidgets.QComboBox()
        self.speed_label = QtWidgets.QLabel("Speed")
        self.speed_source = QtWidgets.QComboBox()
        policy = QtWidgets.QComboBox.SizeAdjustPolicy
        self.speed_source.setSizeAdjustPolicy(
            policy.AdjustToMinimumContentsLengthWithIcon)
        self.speed_source.setMinimumContentsLength(13)
        self.use_lap = QtWidgets.QPushButton("Use ref in replay")
        self.use_lap.clicked.connect(
            lambda: use_lap(self.reference.currentIndex()))
        self.controls.setSpacing(2)
        self.controls.addWidget(self.open_log)
        for name, combo in (("Ref", self.reference), ("Other", self.other),
                            ("Plot", self.channel), ("Axis", self.axis)):
            self.controls.addWidget(QtWidgets.QLabel(name))
            self.controls.addWidget(combo, 3 if combo is self.channel else 2)
            combo.currentTextChanged.connect(combo.setToolTip)
        self.controls.addWidget(self.speed_label)
        self.controls.addWidget(self.speed_source, 2)
        self.controls.addWidget(self.use_lap)
        for combo in (self.reference, self.other):
            combo.currentIndexChanged.connect(self._select)
        for combo in (self.channel, self.axis):
            combo.currentIndexChanged.connect(self._draw)
        self.speed_source.currentIndexChanged.connect(self._select_speed)
        self.show_log(None)

    def show_log(self, out):
        """Replace the lap choices, including after an unsuccessful read."""
        self.log = None
        self.driver = None
        self.track = None
        self.laps = []
        for combo in (self.reference, self.other, self.channel, self.axis,
                      self.speed_source):
            with QtCore.QSignalBlocker(combo):
                combo.clear()
        self.speed_label.hide()
        self.speed_source.hide()
        self.use_lap.setEnabled(False)
        if not out or not out['completed']:
            self._clear(out['message'] if out else
                        "Open a RaceChrono CSV to inspect driving data.")
            return
        self.driver = out['driver']
        self.log = out.get('log')
        self._path = out['path']
        self._stats = driving.consistency(self.driver)
        self.track = out['gps']
        speeds = self.driver['speeds']
        if len(speeds) > 1:
            names = [s[0] for s in speeds]
            with QtCore.QSignalBlocker(self.speed_source):
                for i, (source, unit, _) in enumerate(speeds, start=1):
                    name = source or f"Source {i}"
                    if source and names.count(source) > 1:
                        name += f" ({i})"
                    self.speed_source.addItem(f"{name} [{unit}]")
            self.speed_label.show()
            self.speed_source.show()
        spans = self.driver['laps']
        with QtCore.QSignalBlocker(self.reference), \
                QtCore.QSignalBlocker(self.other):
            self.reference.addItem("Whole log", "Whole log")
            self.other.addItem("None")
            for label, _, length in lap_choices(spans):
                text = f"{label}: {length:.2f}s"
                self.reference.addItem(text, label)
                self.other.addItem(text, label)
            if spans:
                self.reference.setCurrentIndex(1)
            if len(spans) > 1:
                self.other.setCurrentIndex(2)
        with QtCore.QSignalBlocker(self.channel):
            data = self.driver['data']
            for key, (label, unit, _) in _channels.DRIVER_CHANNELS.items():
                if key in data:
                    self.channel.addItem(f"{label} [{unit}]", key)
            if {'longitudinal_acc', 'lateral_acc'} <= data.keys():
                self.channel.addItem("G-G (logged signs)", 'gg')
            if self.track is not None:
                self.channel.addItem("GPS paths", 'path')
        self._select()
        for combo in (self.reference, self.other, self.channel, self.axis):
            combo.setToolTip(combo.currentText())

    def _select_speed(self, index):
        if self.driver is None or index < 0:
            return
        self.driver = racechrono.select_speed(self.driver, index)
        self._select()

    def _select(self):
        if self.driver is None:
            return
        self.speed_source.setToolTip(
            f"{self.speed_source.currentText()}\n"
            "Speed for both laps and their speed integral. "
            "Log replay selects its own speed source.")
        ref = self.reference.currentIndex()
        self.use_lap.setEnabled(ref > 0)
        self.other.setEnabled(ref > 0)
        indices = [ref]
        if ref > 0 and self.other.currentIndex() > 0:
            indices.append(self.other.currentIndex())
        spans = self.driver['laps']
        self.laps = [driving.lap(self.driver, spans[i - 1] if i else None)
                     for i in indices]
        current = self.axis.currentData()
        with QtCore.QSignalBlocker(self.axis):
            self.axis.clear()
            for key, label in DISTANCES.items():
                if all(key in lap['distances'] for lap in self.laps):
                    self.axis.addItem(label, key)
            self.axis.addItem("Elapsed time", 'time')
            self.axis.setCurrentIndex(max(0, self.axis.findData(current)))
        self.axis.setToolTip(self.axis.currentText())
        self._draw()

    def _curve(self, lap, key, axis):
        data, time = lap['data'], lap['time']
        if key == 'gg':
            return (data['lateral_acc'] / _channels.GRAVITY,
                    data['longitudinal_acc'] / _channels.GRAVITY)
        if key == 'path' and self.track is not None:
            t = self.track['time']
            last = self.track['last_time']
            start = lap['start']
            inside = (last >= start) & (t - start <= time[-1])
            return _trace(t[inside], self.track['x'][inside],
                          self.track['y'][inside], last[inside])
        x = time if axis == 'time' else lap['distances'][axis]
        y = data[key] * _channels.DRIVER_CHANNELS[key][2]
        return _trace(time + lap['start'], x, y)

    def _draw(self):
        if self.driver is None:
            return
        key, axis = self.channel.currentData(), self.axis.currentData()
        if key is None:
            self._clear("\n".join(["No usable driving channels.",
                                   *self.driver['notes']]))
            return
        self.plot.equal_axes = key in ('path', 'gg')
        self.axis.setEnabled(not self.plot.equal_axes)
        title = "Logged signs"
        xaxis = ("Elapsed time [s]" if axis == 'time' else
                 f"{DISTANCES[axis]} [m]")
        lines = [os.path.basename(self._path)]
        sources = self.driver['sources']
        label, unit, _ = _channels.DRIVER_CHANNELS.get(key, ("", "", 1.))
        if key == 'gg':
            xaxis, ylabel = "Lateral [g]", "Longitudinal [g]"
            title = "G-G (logged signs)"
            lines.append("Observed demand only. Grip limit unknown.")
            selected = ('lateral_acc', 'longitudinal_acc')
        elif key == 'path':
            if self.track is None:
                self._clear("No GPS positions.")
                return
            xaxis, ylabel = "East [m]", "North [m]"
            title = "GPS paths"
            lines.append(f"Position: {self.track['source'] or 'unspecified'}")
            lines.append("GPS paths are approximate. The export may include "
                         "interpolated positions between fixes.")
            selected = ()
        else:
            ylabel = f"{label} [{unit}]"
            selected = (key,)
        for name in selected:
            source = sources[name] or "unspecified source"
            original = self.driver['units'][name] or "unitless"
            lines.append(f"{name}: {source} [{original}]")
            if 'calc' in source.lower():
                lines.append("Derived by RaceChrono.")
        distance_axis = axis != 'time' and not self.plot.equal_axes
        if distance_axis:
            offsets = [f"{name} {lap['distance_difference']:+.1%}"
                       for name, lap in zip(("Ref", "Other"), self.laps)
                       if lap['distance_difference'] is not None]
            if offsets:
                lines.insert(0, "Log distance vs speed integral: "
                             + ", ".join(offsets)
                             + ". Check alignment against elapsed time.")
            lines.append(f"{DISTANCES[axis]}: {sources[axis] or 'log'}. "
                         "Equal distance may mean different positions.")
        curves = []
        for i, lap in enumerate(self.laps):
            name = ("Ref", "Other")[i]
            x, y = self._curve(lap, key, axis)
            good = np.isfinite(x) & np.isfinite(y)
            choice = (self.reference, self.other)[i].currentData()
            lines.extend(['', *_lap_details(f"{name} {choice}", lap)])
            if good.any():
                curves.append((name, x, y, COLORS[i], i == 1))
                if key not in ('gg', 'path'):
                    lines.append(f"{label}: {y[good].min():.2f} to "
                                 f"{y[good].max():.2f} {unit} "
                                 f"({good.sum()}/{len(lap['time'])} samples)")
            else:
                lines.append("No samples here for this channel.")
        self.plot.set_title(title)
        self.plot.set_xlabel(xaxis)
        self.plot.set_ylabel(ylabel)
        dots = key in ('gg', 'gear')
        self.plot.set_markers([c[0] for c in curves] if dots else [])
        self.plot.set_curves(curves)
        if len(self.laps) == 2:
            ref, other = self.laps
            span = other['time'][-1] - ref['time'][-1]
            lines.insert(0, f"Sample span (Other - Ref): {span:+.3f} s. "
                         "Check against official timing.")
        compare = len(self.laps) == 2 and distance_axis
        self.delta.setVisible(compare)
        if compare:
            ref, other = self.laps
            distance, delta = driving.time_delta(ref, other, axis)
            self.delta.set_title("Other - Ref")
            self.delta.set_ylabel("Time [s]")
            self.delta.set_xlabel(f"{DISTANCES[axis]} [m]")
            self.delta.set_curves([("", distance, delta, COLORS[1], False)])
            lines.insert(0, f"Other - Ref at {distance[-1]:.1f} m: "
                         f"{delta[-1]:+.3f} s (+ later)")
        else:
            self.delta.set_curves([])
        self._units("m" if distance_axis else "s", unit, ("Other - Ref", "s"))
        if any(lap['pedals'] for lap in self.laps):
            lines.append("Pedal times assume readings hold until the next "
                         f"sample, at most {racechrono.MAX_GAP:g} s.")
        stats = self._stats
        if stats:
            lines.append("")
            lines.append(f"{stats['count']} unique interior laps without time "
                         f"gaps: median span {stats['median']:.3f} s, median "
                         f"absolute deviation {stats['mad']:.3f} s. "
                         "Check pit and traffic laps.")
        lines.extend(self.driver['notes'])
        self.details.setPlainText("\n".join(lines))


def _settings_changes(a, b, fields):
    lines = []
    for axle, left in a['setups'].items():
        right = b['setups'][axle]
        for key in fields:
            if left.get(key) == right.get(key):
                continue
            label, unit = fields[key][:2]
            old = f"{left[key]:g}" if key in left else "n/a"
            new = f"{right[key]:g}" if key in right else "n/a"
            lines.append(f"{axle} {label}: {old} -> {new}{unit}")
    for key, value in a['options'].items():
        other = b['options'][key]
        if value != other:
            lines.append(f"{key}: {value} -> {other}")
    if a['model'] != b['model']:
        lines.append("Vehicle model data changed as well. Check the model "
                     "before attributing a difference to the setup.")
    return lines or ["Same setup and vehicle data."]


class SetupComparison(_Comparison):
    """Keep setup and run together, and show only matched model responses."""

    def __init__(self, handlers, fields):
        super().__init__()
        self._fields = fields
        self._logs = QtCore.QFileSystemWatcher(self)
        self._logs.fileChanged.connect(handlers['log_changed'])
        self.keep, self.apply = {}, {}
        for slot in ('A', 'B'):
            keep = QtWidgets.QPushButton(f"Keep as {slot}")
            keep.clicked.connect(lambda _, k=slot: handlers['keep_run'](k))
            apply = QtWidgets.QPushButton(f"Apply {slot}")
            apply.clicked.connect(lambda _, k=slot: handlers['apply_run'](k))
            self.keep[slot], self.apply[slot] = keep, apply
            self.controls.addWidget(keep)
            self.controls.addWidget(apply)
        self.controls.addWidget(QtWidgets.QLabel("Model response"))
        self.controls.addWidget(self.channel, 1)
        self.channel.currentIndexChanged.connect(self._draw)
        self._responses = {}
        self._notes = []

    def show_runs(self, store, stem):
        """List the saved inputs and compare the two complete runs."""
        valid = store.can_pin(stem)
        latest = store.get(stem)
        paths = {latest['path']} if valid else set()
        self._notes = []
        self._settings = []
        if not valid:
            if store.stale(stem):
                self._notes.append(f"Inputs changed: {store.describe(stem)}")
            if latest and latest.get('stop_reason'):
                self._notes.append(f"Partial replay: {latest['stop_reason']}")
            elif latest and latest.get('clipped'):
                self._notes.append("Replay window clipped. Select a window "
                                   "within the available data.")
            self._notes.append("Calculate motion with the current inputs to "
                               "keep a complete replay.")
        saved = {}
        for slot in ('A', 'B'):
            info = store.summary(stem, slot)
            self.keep[slot].setEnabled(valid)
            self.apply[slot].setEnabled(info is not None)
            if info is None:
                self._notes.append(f"{slot}: empty")
                continue
            paths.add(info['path'])
            saved[slot] = info['inputs']
            self._settings.extend(self._summary(slot, info))
            self._notes.append(f"{slot}: {os.path.basename(info['path'])} "
                               f"from {info['start']:.3f} s for "
                               f"{info['duration']:.3f} s")
            if info['lift_time'] is not None:
                self._notes.append(f"{slot}: model wheel unloaded at "
                                   f"{info['lift_time']:.3f} s")
            if info['grip_warning']:
                self._notes.append(f"{slot}: {info['grip_warning']}")
            if info['unsteered']:
                self._notes.append(f"{slot}: {info['unsteered']}")
        watched = set(self._logs.files())
        for path in watched - paths:
            self._logs.removePath(path)
        for path in paths - watched:
            self._logs.addPath(path)
        current = self.channel.currentData()
        self._responses = {}
        with QtCore.QSignalBlocker(self.channel):
            self.channel.clear()
            try:
                self._responses = store.responses(stem)
            except ValueError as exc:
                self._clear("\n".join([*self._notes, str(exc),
                                       "Use the same log and window.",
                                       *self._settings]))
                return
            for key, (a, _, _) in self._responses.items():
                self.channel.addItem(a.label, key)
            index = self.channel.findData(current)
            self.channel.setCurrentIndex(max(0, index))
        self._notes.extend(_settings_changes(saved['A'], saved['B'],
                                             self._fields))
        self._draw()

    def _summary(self, slot, info):
        inputs = info['inputs']
        options = inputs['options']
        lines = ["", f"Setup {slot} (saved in memory)",
                 f"Front brake share: {100 * options['brake_bias']:.9g}%",
                 f"Front drive share: {100 * options['drive_split']:.9g}%",
                 f"Assumed mu: {inputs['mu']:.3g}"]
        if options['rigid_tire']:
            lines.append("Rigid tire approximation: vertical stiffness and "
                         f"damping x {inputs['tire_factor']:g}.")
        for axle, values in inputs['setups'].items():
            for key, value in values.items():
                label, unit = self._fields[key][:2]
                lines.append(f"{axle} {label}: {value:g}{unit}")
        if info['steer_ratio'] is not None:
            lines.append(f"Steering ratio: {info['steer_ratio']:g}")
        if info['speed'] is not None:
            source = inputs['sources'].get('speed', 'assumed')
            lines.append(f"Support speed: {info['speed']:.2f} m/s "
                         f"({source or 'source unknown'})")
        for key in ('longitudinal_acc', 'lateral_acc', 'steering'):
            if key in inputs['sources']:
                source = inputs['sources'][key] or 'source unknown'
                lines.append(f"{_channels.DRIVER_CHANNELS[key][0]}: {source}")
        lines.extend(str(s) for s in inputs['model'].get('assumptions', []))
        lines.extend(info['notes'])
        return lines

    def _draw(self):
        key = self.channel.currentData()
        if key is None:
            return
        a, b, diff = self._responses[key]
        self.plot.set_xlabel("Time [s]")
        self.delta.set_xlabel("Time [s]")
        self.plot.set_title("Model")
        self.plot.set_ylabel(a.label)
        self.plot.set_curves([("A", a.time, a.values, COLORS[0], False),
                              ("B", b.time, b.values, COLORS[1], True)])
        self.delta.show()
        self.delta.set_title("B - A")
        self.delta.set_ylabel(a.unit)
        self.delta.set_curves([("", diff.time, diff.values, COLORS[1], False)])
        self._units("s", a.unit, ("B - A", a.unit))
        lines = [("Same driving input. Model estimates only; lap time and "
                  "grip limit unknown."), *self._notes, "", a.label]
        for name, channel in (("A", a), ("B", b), ("B - A", diff)):
            y = channel.values
            lines.append(f"{name}: {y.min():+.4g} to {y.max():+.4g} "
                         f"{channel.unit}")
        peak = np.argmax(np.abs(diff.values))
        lines.append(f"Largest change {diff.values[peak]:+.4g} {diff.unit} "
                     f"at {diff.time[peak]:.3f} s.")
        lines.append("Body angles and travel are relative to each run's "
                     "starting equilibrium.")
        self.details.setPlainText("\n".join([*lines, *self._settings]))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
