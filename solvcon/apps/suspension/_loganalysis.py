# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Cross-interval statistics and open-loop driving response panels."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ._channels import DEG, GRAVITY, WHEELS, Channel, replay_channels
from ._corner import (
    PHASE_RULES,
    PHASES,
    RESPONSE_RULES,
    Phase,
    corner_phases,
    derivative,
    runs,
    turn_bounds,
    yaw_response,
)

__all__ = ['AnalysisPanel', 'GGPanel']

_CONTACT = 50.0  # N, near-lift threshold for reporting only
_LOAD_RULE = (
    "Right minus left at each axle. Front share = front / (front + rear); "
    "only with |lateral acceleration| >= 0.05 g, total transfer aligned "
    "with the turn and at least 1% of total normal load. "
    "Utilization is unavailable at <= 50 N normal load or zero capacity."
)
_STATS = ("Minimum", "Maximum", "Mean", "RMS", "Peak-to-peak")
_LAYERS = {"A": (28, 104, 190), "B": (194, 87, 26), "Log": (104, 111, 123)}
_PHASE_COLORS = {
    "Turn-in": (142, 86, 187), "Mid-corner / apex": (36, 121, 184),
    "Corner exit": (185, 123, 22),
}


def specific_force(result):
    """Body specific force in g, with the same gravity terms as Compare."""
    roll, pitch = result['roll'], result['pitch']
    return np.column_stack((
        result['ay'] + 9.81 * np.sin(roll) * np.cos(pitch),
        result['ax'] - 9.81 * np.sin(pitch),
    )) / GRAVITY


def _sample_time(time, index, start_us):
    text = f"{time[index]:.3f} s"
    if start_us is not None:
        text += f" (CAN {start_us / 1e6 + time[index]:.6f} s)"
    return text


def _channels(result):
    time = result['time']
    channels = replay_channels(dict(result, roll0=0.0, pitch0=0.0))

    def add(key, label, unit, values):
        channels[key] = Channel(key, "Analysis", f"{label} [{unit}]", unit,
                                time, values, False)

    lateral, longitudinal = specific_force(result).T
    add('specific_y', "Left specific force", "g", lateral)
    add('specific_x', "Forward specific force", "g", longitudinal)
    for key, label, unit, scale in (
        ('yaw_rate', "Yaw angular acceleration", "deg/s^2", DEG),
        ('roll', "Euler roll derivative", "deg/s", DEG),
        ('pitch', "Euler pitch derivative", "deg/s", DEG),
        ('ay', "Body lateral jerk", "m/s^3", 1),
    ):
        add(f'd_{key}', label, unit, scale * derivative(result[key], time))

    loads = result['loads']
    front = loads[:, 1] - loads[:, 0]
    rear = loads[:, 3] - loads[:, 2]
    total = front + rear
    valid = ((abs(result['ay']) >= 0.05 * GRAVITY)
             & (np.sign(result['ay']) * total >= 0.01 * loads.sum(axis=1))
             & (total != 0))
    share = np.divide(100 * front, total, out=np.full_like(total, np.nan),
                      where=valid)
    add('front_transfer', "Front axle load difference (FR-FL)", "kN",
        front / 1000)
    add('rear_transfer', "Rear axle load difference (RR-RL)", "kN",
        rear / 1000)
    add('front_share', "Front share of signed load transfer", "%", share)
    for column, wheel in enumerate(WHEELS):
        name = wheel.lower()
        load = loads[:, column]
        capacity = result['capacity'][:, column]
        add(f'capacity_{name}', f"Capacity {wheel}", "kN", capacity / 1e3)
        add(f'near_lift_{name}', f"Near lift {wheel} (Fz <= 50 N)", "%",
            100.0 * (load <= _CONTACT))
        add(f'd_travel_{name}', f"Suspension travel velocity {wheel}", "mm/s",
            1e3 * derivative(result['travel'][:, column], time))
        channel = channels[f'use_{name}']
        channels[channel.key] = channel._replace(
            values=np.where((load > _CONTACT) & (capacity > 0),
                            channel.values, np.nan))
    for key, label in (('wheel_mean', "Mean"), ('wheel_min', "Minimum"),
                       ('wheel_max', "Maximum")):
        if key in result:
            add(key, f"{label} four-wheel speed", "km/h", result[key])
    return {key: channel for key, channel in channels.items()
            if not channel.logged}


def _stats(values):
    valid = values[np.isfinite(values)]
    if not valid.size:
        return (None,) * len(_STATS)
    low, high = valid.min(), valid.max()
    return low, high, valid.mean(), np.sqrt(np.mean(valid ** 2)), high - low


def _text(value):
    return "--" if value is None or not np.isfinite(value) else f"{value:.4g}"


class AnalysisPanel(QWidget):
    """Statistics on selected samples, retaining original phase detections."""

    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._index = self._peak = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.interval = QComboBox()
        self.interval.currentIndexChanged.connect(self._choose_interval)
        self.interval.setToolTip(PHASE_RULES)
        form.addRow("Interval", self.interval)
        edit = QHBoxLayout()
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for widget, label in ((self.start, "Start"), (self.end, "End")):
            widget.setAccessibleName(f"{label} segment time")
            widget.setDecimals(3)
            widget.setSuffix(" s")
            widget.setSingleStep(0.003)
            edit.addWidget(widget)
        self.apply = QPushButton("Apply")
        self.apply.clicked.connect(self._edit_interval)
        self.reset = QPushButton("Restore detection")
        self.reset.clicked.connect(self._restore_interval)
        edit.addWidget(self.apply)
        edit.addWidget(self.reset)
        form.addRow("Bounds", edit)
        self.channel = QComboBox()
        self.channel.currentIndexChanged.connect(self._refresh_stats)
        self.channel.setToolTip(_LOAD_RULE)
        form.addRow("Channel", self.channel)
        layout.addLayout(form)
        self.current = QLabel()
        self.current.setWordWrap(True)
        layout.addWidget(self.current)
        self.stats = QTableWidget(len(_STATS), 4)
        self.stats.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.stats.setHorizontalHeaderLabels(("A", "B", "B-A", "Log"))
        self.stats.setVerticalHeaderLabels(_STATS)
        self.stats.horizontalHeader().setStretchLastSection(True)
        self.stats.setToolTip(
            "Full-rate sample statistics. Overlap is counted once in pooled "
            "ranges. B-A uses paired samples.")
        layout.addWidget(self.stats)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.peak = QPushButton("Seek to max |B-A|")
        self.peak.clicked.connect(lambda: self.seek.emit(self._peak))
        layout.addWidget(self.peak)
        self.response = QLabel()
        self.response.setWordWrap(True)
        self.response.setToolTip(RESPONSE_RULES)
        layout.addWidget(self.response)
        note = QLabel("Open-loop response proxies. Steering inputs and "
                      "corrections come from the replayed driver; driving "
                      "feel needs driver feedback and closed-loop tests.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.clear()

    def set_results(self, a, b, measured, start_us):
        self._a, self._b = a, b
        self._time = a['time']
        self._start_us = start_us
        self._detected = corner_phases(a)
        self._revisions = [[] for phase in self._detected]
        self._custom = Phase("Custom", 0, len(self._time) - 1)
        a_channels, b_channels = _channels(a), _channels(b)
        self._channels = {key: (chan, b_channels[key])
                          for key, chan in a_channels.items()
                          if key in b_channels}
        self._measured = {}
        for key, values in (measured or {}).items():
            values = np.asarray(values, dtype='float64')
            if key in self._channels and values.shape == self._time.shape:
                self._measured[key] = values
        self._index = 0
        for bound in (self.start, self.end):
            bound.setRange(self._time[0], self._time[-1])
        with QSignalBlocker(self.interval), QSignalBlocker(self.channel):
            self.interval.clear()
            self.interval.addItem("Whole segment")
            self.interval.addItem("Custom interval", "Custom")
            for name in PHASES:
                matching = [i for i, p in enumerate(self._detected)
                            if p.name == name]
                if len(matching) > 1:
                    self.interval.addItem(f"{name}: all intervals", name)
                for number, i in enumerate(matching, 1):
                    self.interval.addItem(f"{name} {number}", i)
            self.channel.clear()
            for key, (channel, _) in self._channels.items():
                self.channel.addItem(f"{channel.group}: {channel.label}", key)
            self.channel.setCurrentIndex(self.channel.findData('yaw_rate'))
        self.interval.setEnabled(True)
        self.channel.setEnabled(True)
        self._choose_interval()

    def clear(self):
        self._a = self._b = None
        self._time = np.array([], dtype='float64')
        self._start_us = self._index = self._peak = None
        self._detected, self._revisions = [], []
        self._custom = Phase("Custom", 0, 0)
        self._channels, self._measured = {}, {}
        self._mask = np.array([], dtype='bool')
        for combo in (self.interval, self.channel):
            with QSignalBlocker(combo):
                combo.clear()
            combo.setEnabled(False)
        self._set_bounds(0, 0, False)
        self.interval.setToolTip(PHASE_RULES)
        self.reset.setEnabled(False)
        self.peak.setEnabled(False)
        self.current.clear()
        self.stats.clearContents()
        self.summary.setText("No comparison loaded")
        self.response.clear()

    def set_index(self, i):
        if not len(self._time):
            return
        self._index = max(0, min(int(i), len(self._time) - 1))
        key = self.channel.currentData()
        left, right = self._channels[key]
        a, b = left.values[self._index], right.values[self._index]
        text = f"A {_text(a)} | B {_text(b)} | B-A {_text(b - a)}"
        if key in self._measured:
            text += f" | Log {_text(self._measured[key][self._index])}"
        stamp = _sample_time(self._time, self._index, self._start_us)
        self.current.setText(f"{stamp}: {text} [{left.unit}]")

    def _phase(self, i):
        versions = self._revisions[i]
        return versions[-1] if versions else self._detected[i]

    def _set_bounds(self, first, last, editable):
        for bound, value in ((self.start, first), (self.end, last)):
            bound.setValue(value)
            bound.setEnabled(editable)
        self.apply.setEnabled(editable)

    def _choose_interval(self):
        choice = self.interval.currentData()
        mask = np.zeros(len(self._time), dtype='bool')
        if choice is None:
            mask[:] = True
        elif choice == "Custom":
            mask[self._custom.first:self._custom.last + 1] = True
        else:
            numbers = [choice] if isinstance(choice, int) else [
                i for i, phase in enumerate(self._detected)
                if phase.name == choice]
            for i in numbers:
                phase = self._phase(i)
                mask[phase.first:phase.last + 1] = True
        self._mask = mask
        indices = np.flatnonzero(mask)
        phase_choice = isinstance(choice, int)
        self._set_bounds(self._time[indices[0]], self._time[indices[-1]],
                         phase_choice or choice == "Custom")
        changed = (phase_choice
                   and self._phase(choice) != self._detected[choice])
        self.reset.setEnabled(changed)
        tooltip = PHASE_RULES
        if phase_choice:
            versions = [self._detected[choice], *self._revisions[choice]]
            edits = "; ".join(
                f"{self._time[p.first]:.3f} to {self._time[p.last]:.3f}"
                for p in versions)
            tooltip += "\nDetected, then edits (segment seconds): " + edits
        self.interval.setToolTip(tooltip)
        self._refresh_stats()
        self._refresh_response()

    def _edit_interval(self):
        choice = self.interval.currentData()
        start, end = sorted((self.start.value(), self.end.value()))
        first = int(np.argmin(abs(self._time - start)))
        last = int(np.argmin(abs(self._time - end)))
        if choice == "Custom":
            self._custom = Phase("Custom", first, last)
        else:
            phase = self._phase(choice)._replace(first=first, last=last)
            self._revisions[choice].append(phase)
        self._choose_interval()

    def _restore_interval(self):
        choice = self.interval.currentData()
        self._revisions[choice].append(self._detected[choice])
        self._choose_interval()

    def _refresh_stats(self):
        key = self.channel.currentData()
        result = self._a
        if key is None or result is None:
            return
        left, right = self._channels[key]
        a, b = left.values, right.values
        delta = b - a
        measured = self._measured.get(key)
        if measured is None:
            measured = np.full(len(a), np.nan, dtype='float64')
        columns = [_stats(values[self._mask])
                   for values in (a, b, delta, measured)]
        for column, values in enumerate(columns):
            for row, value in enumerate(values):
                self.stats.setItem(row, column, QTableWidgetItem(_text(value)))
        for column, values in enumerate((a, b, delta, measured)):
            count = np.count_nonzero(self._mask & np.isfinite(values))
            header = self.stats.horizontalHeaderItem(column)
            if header is not None:
                header.setToolTip(
                    f"{count} valid samples out of {self._mask.sum()}")
        rms_a, rms_b = columns[0][3], columns[1][3]
        rms_change = None
        if rms_a is not None and rms_b is not None:
            rms_change = rms_b - rms_a
        unit = left.unit
        duration = sum(self._time[last] - self._time[first]
                       for first, last in runs(self._mask))
        text = (f"{self._mask.sum()} selected samples, {duration:.3f} s | "
                f"RMS(B) - RMS(A): {_text(rms_change)} {unit} | "
                f"RMS(B-A): {_text(columns[2][3])} {unit}")
        paired = np.flatnonzero(self._mask & np.isfinite(delta))
        self._peak = None
        if paired.size:
            i = int(paired[abs(delta[paired]).argmax()])
            self._peak = i
            stamp = _sample_time(self._time, i, self._start_us)
            x, y = result['position'][i, :2] - result['position'][0, :2]
            text += (f"\nMax |B-A|: {abs(delta[i]):.4g} {unit} at {stamp}; "
                     f"A position ({x:.3f}, {y:.3f}) m from start.")
            if abs(a[i]) > 1e-6:
                text += f" Change: {100 * delta[i] / abs(a[i]):+.3g}% of |A|."
        self.summary.setText(text)
        self.peak.setEnabled(self._peak is not None)
        self.set_index(self._index)

    def _refresh_response(self):
        a, b = self._a, self._b
        if a is None or b is None:
            return
        time = self._time
        steer = a['steer']
        onsets = [self._phase(i).first for i, phase in
                  enumerate(self._detected) if phase.name == "Turn-in"
                  and self._mask[self._phase(i).first]]
        yaw = {"A": a['yaw_rate'], "B": b['yaw_rate']}
        if 'yaw_rate' in self._measured:
            yaw["Log"] = self._measured['yaw_rate'] / DEG
        bounds = [(i, turn_bounds(a, i)) for i in onsets]
        rows = []
        for name, values in yaw.items():
            reports = [yaw_response(time, steer, values, i, end)
                       for i, end in bounds]
            fields = []
            for key, label, unit in (
                ('delay', "delay", "s"), ('rise', "90% reached", "s"),
                ('settling', "settling", "s"), ('overshoot', "overshoot", "%"),
            ):
                valid = [r[key] for r in reports if key in r]
                value = _text(np.median(valid)) if valid else "--"
                fields.append(f"{label} {value} {unit} ({len(valid)})")
            rows.append(f"{name}: " + ", ".join(fields))
        travel, reversals = 0.0, 0
        for first, last in runs(self._mask):
            adjustment = np.diff(steer[first:last + 1])
            travel += DEG * abs(adjustment).sum()
            direction = np.sign(adjustment[adjustment != 0])
            reversals += np.count_nonzero(np.diff(direction))
        self.response.setText(
            f"Yaw response: median (valid count), {len(onsets)} turn-ins in "
            "selection; response window ends at steering release.\n"
            + "\n".join(rows)
            + f"\nIssued steering: {travel:.3g} deg total movement, "
              f"{reversals} sample-to-sample direction reversals.")


def _hull(points):
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.asarray(points, dtype='float64').reshape(-1, 2)

    def chain(points):
        edge = []
        for x, y in points:
            while len(edge) >= 2:
                ax, ay = edge[-2]
                bx, by = edge[-1]
                if (bx - ax) * (y - ay) > (by - ay) * (x - ax):
                    break
                edge.pop()
            edge.append((x, y))
        return edge[:-1]

    return np.asarray(chain(points) + chain(reversed(points)), dtype='float64')


class _Scatter(QWidget):
    selected = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 220)
        self.setAccessibleName("Body specific force scatter")
        self.setToolTip("Click to seek, or drag a box to select times.")
        self.phase_colors = False
        self.set_data({}, ())

    def set_data(self, data, phases):
        self.data = data
        self.phases = phases
        self.hulls = {
            name: _hull(values[np.isfinite(values).all(axis=1)])
            for name, values in data.items()
        }
        peaks = (abs(edge).max() for edge in self.hulls.values() if edge.size)
        self.extent = max(0.25, max(peaks, default=0.0))
        self.index = 0
        self.selection = np.array([], dtype='int64')
        self._anchor = self._drag = None
        self.update()

    def _screen(self, values):
        center = self.rect().center()
        width = min(self.width() - 36, self.height() - 34)
        scale = width / (2.16 * self.extent)
        return np.array([center.x(), center.y()], dtype='float64') + (
            values * [scale, -scale])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(self.palette().text().color())
        e = self.extent
        for axis in (((-e, 0), (e, 0)), ((0, -e), (0, e))):
            start, end = self._screen(np.asarray(axis, dtype='float64'))
            painter.drawLine(QPointF(*start), QPointF(*end))
        painter.drawText(QPointF(self.width() - 77, self.height() / 2 - 6),
                         "+left")
        painter.drawText(9, 16, f"+forward   Axes: +/-{e:.3g} g")
        for name, values in self.data.items():
            color = QColor(*_LAYERS[name])
            outline = QPolygonF([QPointF(*xy)
                                 for xy in self._screen(self.hulls[name])])
            painter.setPen(color)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(outline)
            stride = max(1, len(values) // 1500)
            indices = np.arange(0, len(values), stride, dtype='int64')
            indices = indices[np.isfinite(values[indices]).all(axis=1)]
            groups = self.phases[indices] if self.phase_colors else (
                np.full(indices.size, "", dtype='U1'))
            points = self._screen(values)
            for group in np.unique(groups):
                tint = QColor(*_PHASE_COLORS[group]) if group else color
                painter.setPen(tint)
                painter.drawPoints(QPolygonF([
                    QPointF(*xy) for xy in points[indices[groups == group]]
                ]))
            if self.selection.size:
                selected = self.selection[::max(1, self.selection.size
                                                // 1500)]
                painter.setPen(self.palette().text().color())
                painter.drawPoints(QPolygonF([
                    QPointF(*points[i]) for i in selected
                    if np.isfinite(points[i]).all()
                ]))
            current = points[self.index]
            if np.isfinite(current).all():
                painter.setPen(self.palette().text().color())
                painter.setBrush(color)
                painter.drawEllipse(QPointF(*current), 4, 4)
        if self._drag is not None:
            painter.setPen(self.palette().text().color())
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self._drag)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.data:
            self._anchor = event.position()

    def mouseMoveEvent(self, event):
        if self._anchor is not None:
            self._drag = QRectF(self._anchor, event.position()).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._anchor is None:
            return
        end = event.position()
        rect = QRectF(self._anchor, end).normalized()
        self._anchor = self._drag = None
        points = self._screen(np.stack(tuple(self.data.values())))
        if (rect.width() ** 2 + rect.height() ** 2) <= 25:
            dist = np.sum((points - [end.x(), end.y()]) ** 2, axis=2)
            dist[~np.isfinite(dist)] = np.inf
            _, index = np.unravel_index(dist.argmin(), dist.shape)
            selected = [index] if dist.min() <= 100 else []
            self.selection = np.asarray(selected, dtype='int64')
        else:
            inside = ((points[:, :, 0] >= rect.left())
                      & (points[:, :, 0] <= rect.right())
                      & (points[:, :, 1] >= rect.top())
                      & (points[:, :, 1] <= rect.bottom()))
            self.selection = np.flatnonzero(inside.any(axis=0))
        self.selected.emit(self.selection)
        self.update()


class GGPanel(QWidget):
    """Synchronised model and log specific force distribution."""

    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        note = QLabel("Body specific force [g]: lateral (+left), longitudinal "
                      "(+forward). Model gravity terms match Compare; log "
                      "uses aligned IMU channels. Outlines show achieved "
                      "distribution, not tire limits.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self._phase = QCheckBox("Color by detected corner phase")
        self._phase.setToolTip(
            "Purple: turn-in; blue: mid-corner; gold: exit. "
            "Outlines and current points retain their source colors.")
        self._phase.toggled.connect(self._color_phases)
        layout.addWidget(self._phase)
        self._scatter = _Scatter()
        self._scatter.selected.connect(self._selected)
        layout.addWidget(self._scatter, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.current = QLabel()
        self.current.setWordWrap(True)
        layout.addWidget(self.current)
        self.selection = QLabel()
        self.selection.setWordWrap(True)
        layout.addWidget(self.selection)
        self.clear()

    def set_results(self, a, b, measured, start_us):
        self._time = a['time']
        self._start_us = start_us
        data = {"A": specific_force(a), "B": specific_force(b)}
        measured = measured or {}
        lat = np.asarray(measured.get('specific_y'), dtype='float64')
        lon = np.asarray(measured.get('specific_x'), dtype='float64')
        if lat.shape == lon.shape == self._time.shape:
            points = np.column_stack((lat, lon))
            if np.isfinite(points).all(axis=1).any():
                data["Log"] = points
        phases = np.full(len(self._time), '', dtype='U20')
        for phase in corner_phases(a):
            if phase.name in _PHASE_COLORS:
                phases[phase.first:phase.last + 1] = phase.name
        self._scatter.set_data(data, phases)
        peaks = []
        for name, points in data.items():
            valid = points[np.isfinite(points).all(axis=1)]
            x, y = abs(valid).max(axis=0)
            total = np.hypot(*valid.T).max()
            color = QColor(*_LAYERS[name]).name()
            peaks.append(f'<b style="color:{color}">{name}</b> '
                         f'{x:.3g} / {y:.3g} / {total:.3g}')
        self.summary.setText("Max |lat| / |long| / combined [g]: "
                             + " &nbsp;|&nbsp; ".join(peaks))
        self.selection.clear()
        self._phase.setEnabled(True)
        self.set_index(0)

    def clear(self):
        self._time = np.array([], dtype='float64')
        self._start_us = None
        self._scatter.set_data({}, ())
        self._phase.setEnabled(False)
        self.summary.setText("No comparison loaded")
        self.current.clear()
        self.selection.clear()

    def set_index(self, i):
        if not len(self._time):
            return
        index = max(0, min(int(i), len(self._time) - 1))
        self._scatter.index = index
        self._scatter.update()
        values = []
        for name, points in self._scatter.data.items():
            x, y = points[index]
            if np.isfinite([x, y]).all():
                values.append(f"{name} {x:+.3g}, {y:+.3g}")
        self.current.setText(_sample_time(self._time, index, self._start_us)
                             + " | " + " | ".join(values))

    def _color_phases(self, enabled):
        self._scatter.phase_colors = enabled
        self._scatter.update()

    def _selected(self, indices):
        self.selection.clear()
        if indices.size:
            first, last = int(indices[0]), int(indices[-1])
            self.selection.setText(
                f"{len(indices)} selected; first {self._time[first]:.3f} s, "
                f"last {self._time[last]:.3f} s")
            self.seek.emit(first)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
