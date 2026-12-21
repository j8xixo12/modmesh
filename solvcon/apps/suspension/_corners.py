# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Nonmodal GPS gate editor for a snapshot of the Driving selection."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ... import pilot
from ...multibody.suspension import corners, racechrono as rc
from . import _plots

__all__ = ['open_corners']

CLOCK_TOL = 1e-9  # seconds


def _inputs(lap, stamp):
    """Sample adjacent log rows only. Pedal transitions use the log clock."""
    time, data = lap['time'], lap['data']
    right = time.searchsorted(stamp - CLOCK_TOL)
    exact = right < len(time) and time[right] <= stamp + CLOCK_TOL
    left = right if exact else right - 1
    covered = (left >= 0 and right < len(time) and
               not rc.time_gaps(time[left:right + 1]).any())

    def value(key):
        if not covered:
            return '--'
        a, b = data[key][left], data[key][right]
        if not (np.isfinite(a) and np.isfinite(b)):
            return '--'
        if key.endswith('_pos'):
            if not (0 <= a <= 100 and 0 <= b <= 100):
                return '--'
            return f"{a:.1f}%"
        if key == 'speed' and min(a, b) < 0:
            return '--'
        if not exact:
            a += (b - a) * (stamp - time[left]) / (time[right] - time[left])
        if key == 'speed':
            return f"{a:.1f} m/s"
        return f"{np.degrees(a):+.1f} deg" + ('/s' if key == 'z_rate' else '')

    lines = []
    for group in ((('steering', 'Wheel'), ('z_rate', 'Device Z')),
                  (('accelerator_pos', 'Accel pedal'), ('brake_pos', 'Brake')),
                  (('throttle_pos', 'Throttle'), ('drift_angle', 'Drift'))):
        parts = [f"{label} {value(key)}"
                 for key, label in group if key in data]
        if parts:
            lines.append('   '.join(parts))
    return value('speed') if 'speed' in data else '', lines


def _gate_gaps(session, indices, rows):
    """Screen elapsed gaps using fixes outside each gate's accuracy band."""
    ref = session.ref
    accuracy = {n: session._accuracy(n) for n in rows}
    bounds = {n: {} for n in rows}
    for gate, index in zip(corners.GATES, indices):
        a, b = session.endpoints(index)
        dx, dy = (b - a) / (2 * corners.HALF_WIDTH)
        for n, row in rows.items():
            along = (session.paths[n] - a) @ (dy, -dx)
            t = session.times[n]
            before = t[(t < row[gate]) & (along < -accuracy[n])]
            after = t[(t > row[gate]) & (along > accuracy[n])]
            if len(before) and len(after):
                bounds[n][gate] = before[-1], after[0]

    gaps = {}
    for gate in ('Apex', 'Exit'):
        intervals = {}
        for n, times in bounds.items():
            if gate in times and 'Entry' in times:
                intervals[n] = (times[gate][0] - times['Entry'][1],
                                times[gate][1] - times['Entry'][0])
        if ref not in intervals:
            continue
        low, high = intervals[ref]
        for n, (start, end) in intervals.items():
            if start > high or end < low:
                base = rows[ref][gate] - rows[ref]['Entry']
                gaps[n, gate] = rows[n][gate] - rows[n]['Entry'] - base
    return gaps, all(np.isfinite(v) for v in accuracy.values())


class _Map(_plots.KCPlot):
    equal_axes = True
    picked = QtCore.Signal(int)

    def __init__(self, session):
        super().__init__(f"Solid: ref {session.ref} | Dashed: compared laps",
                         "East (m)",
                         "North (m)")
        self.session = session
        self.path = session.paths[session.ref]
        self.indices = []
        self.positions = {}
        self.colors: dict[int, tuple[int, int, int]] = {
            session.ref: _plots.CURRENT_COLOR}
        for i, n in enumerate(n for n in session.laps if n != session.ref):
            color = QtGui.QColor.fromHsv((24 + 137 * i) % 360, 215, 185)
            self.colors[n] = color.red(), color.green(), color.blue()

    def overlay(self, numbers):
        shown = list(dict.fromkeys([self.session.ref, *numbers]))
        labels = [f"Lap {n}" for n in shown]
        if list(self.labels()) == labels:
            return
        view = self.limits() if not self.model.auto_view else None
        self.set_curves([(label, *self.session.paths[n].T, self.colors[n],
                          n != self.session.ref)
                         for n, label in zip(shown, labels)])
        if view is not None:
            self.model.set_view_limits(view)
            self.refresh()

    def focus_segment(self, rows):
        points = [self.session.endpoints(i) for i in self.indices]
        for n, row in rows.items():
            t = self.session.times[n]
            points.append(self.session.paths[n][
                (t >= row['Entry']) & (t <= row['Exit'])])
        xy = np.vstack(points)
        pad = np.maximum(np.ptp(xy, axis=0) * .12, 4.)
        left, bottom = xy.min(axis=0) - pad
        right, top = xy.max(axis=0) + pad
        limits = pilot.PlotLimits2d(left, right, bottom, top)
        self.model.set_view_limits(limits)
        self.refresh()

    def _draw_legend(self, painter, rect):
        # The lap list doubles as the legend, leaving the gates visible.
        pass

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.RightButton:
            return super().mousePressEvent(event)
        pos = event.position()
        if self.limits() and self._lineplot_rect().contains(pos.toPoint()):
            distance = np.linalg.norm(self.path - self._to_data(pos), axis=1)
            self.picked.emit(int(distance.argmin()))

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.limits() is None:
            return
        rect = self._lineplot_rect()
        project = self._mapper(rect)
        with QtGui.QPainter(self) as painter:
            painter.setClipRect(rect)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            ink = self.palette().windowText().color()
            background = self.palette().window().color()
            painter.setPen(QtGui.QPen(ink, 2))
            for label, index in zip(corners.GATES, self.indices):
                if index is None:
                    continue
                point = project(*self.path[index])
                painter.drawEllipse(point, 4., 4.)
                anchor = point
                try:
                    a, b = self.session.endpoints(index)
                except ValueError:
                    pass
                else:
                    anchor = project(*b)
                    painter.drawLine(project(*a), anchor)
                box = self.fontMetrics().boundingRect(label).adjusted(
                    -3, -2, 3, 2)
                box.moveCenter(anchor.toPoint())
                right = rect.right() - box.width()
                bottom = rect.bottom() - box.height()
                box.moveLeft(max(rect.left(), min(box.left(), right)))
                box.moveTop(max(rect.top(), min(box.top(), bottom)))
                if rect.contains(point.toPoint()):
                    painter.fillRect(box, background)
                    painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter,
                                     label)
            painter.setPen(QtGui.QPen(background, 1.5))
            for n, xy in self.positions.items():
                color = _plots.display_color(self.colors[n], self.palette())
                painter.setBrush(color)
                radius = 8. if n == self.session.ref else 5.
                painter.drawEllipse(project(*xy), radius, radius)


class _Editor(QtWidgets.QDialog):
    def __init__(self, parent, log, ref, speed):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Corners and consistency | Ref {ref}")
        layout = QtWidgets.QVBoxLayout(self)
        try:
            self.session = corners.Session(log, ref, speed)
        except (ValueError, IndexError) as exc:
            layout.addWidget(QtWidgets.QLabel(str(exc)))
            return
        self.resize(1100, 850)
        self.saved = {}
        self.names = QtWidgets.QComboBox()
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("New corner name")
        add = QtWidgets.QPushButton("Add")
        add.clicked.connect(self._add)
        self.names.currentTextChanged.connect(self._load)
        self.gate = QtWidgets.QComboBox()
        self.gate.addItems(corners.GATES)
        row = QtWidgets.QHBoxLayout()
        for widget in (self.names, self.name, add, self.gate):
            row.addWidget(widget)
        layout.addLayout(row)
        layout.addWidget(QtWidgets.QLabel(
            "Right-click to place or move the selected gate. Wheel: zoom. "
            "Drag: pan. Check only clean laps (omit pit, warm-up, traffic)."))
        row = QtWidgets.QHBoxLayout()
        self.map = _Map(self.session)
        self.map.picked.connect(self._place)
        row.addWidget(self.map, 3)
        self.laps = QtWidgets.QListWidget()
        self.laps.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.laps.setMinimumWidth(self.laps.fontMetrics().horizontalAdvance(
            "Wheel +1080.0 deg   Device Z +360.0 deg/s") + 60)
        self.items = {}
        for number in self.session.laps:
            item = QtWidgets.QListWidgetItem(f"Lap {number}", self.laps)
            self.items[number] = item
            color = _plots.display_color(self.map.colors[number],
                                         self.map.palette())
            item.setForeground(color)
            item.setCheckState(QtCore.Qt.CheckState.Unchecked)
        for number, reason in self.session.excluded.items():
            item = QtWidgets.QListWidgetItem(f"{number}: {reason}", self.laps)
            item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
        self.laps.itemChanged.connect(self._refresh)
        row.addWidget(self.laps, 1)
        layout.addLayout(row, 3)
        row = QtWidgets.QHBoxLayout()
        self.focus = QtWidgets.QPushButton("Fit corner")
        self.focus.clicked.connect(lambda: self.map.focus_segment(self.rows))
        full = QtWidgets.QPushButton("Full map")
        full.clicked.connect(self.map.reset_view)
        self.play = QtWidgets.QPushButton("Play")
        self.play.clicked.connect(self._toggle)
        self.rate = QtWidgets.QComboBox()
        self.rate.setAccessibleName("Playback speed")
        for rate in (1., .5, .25, .1):
            self.rate.addItem(f"{rate:g}x", rate)
        self.rate.currentIndexChanged.connect(self._change_rate)
        self.progress = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.progress.setSingleStep(50)
        self.progress.setPageStep(500)
        self.progress.setAccessibleName("Elapsed time from entry (ms)")
        self.progress.valueChanged.connect(self._seek)
        self.progress.actionTriggered.connect(self._pause)
        self.progress.sliderPressed.connect(self._pause)
        self.elapsed = QtWidgets.QLabel()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.clock = QtCore.QElapsedTimer()
        for widget in (self.focus, full, self.play, self.rate, self.progress,
                       self.elapsed):
            row.addWidget(widget)
        layout.addLayout(row)
        self.warning = QtWidgets.QLabel()
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 2)
        notes = QtWidgets.QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setMaximumHeight(100)
        driver = self.session.driver
        notes.setPlainText(
            f"GPS crossings within {corners.HALF_WIDTH:g} m. "
            "Gates: lap seconds. "
            "Replay: logged signs and wheel zero. Device Z may differ from "
            "vehicle yaw. Angles and rates interpolated; pedal and throttle "
            "positions held until next sample. -- means unavailable. "
            "Pedals: first >0% or release transition, seconds after entry. "
            "Trail proxy: brake on with |logged steering| >=5 deg before "
            "apex. Corrections: reversal pairs >=3 deg. Check logged ax "
            "sign and steering zero. MAD: median absolute deviation. "
            "Blank: unavailable. Line: positive left of ref, shown only "
            "above combined GPS accuracy. Line range: separation remaining "
            "after subtracting both GPS accuracy estimates.\n"
            f"Position: {self.session.source or 'unknown'}; "
            f"speed index: {driver['speed_index']}; "
            + ', '.join(f"{k}: {v or 'unknown'}"
                        for k, v in driver['sources'].items()))
        layout.addWidget(notes)
        self.name.setText("Turn 1")
        self._add()

    def _add(self):
        name = self.name.text().strip()
        if not name:
            return
        if name not in self.saved:
            self.saved[name] = [None] * 3
            self.names.addItem(name)
        self.names.setCurrentText(name)
        self.name.clear()

    def _load(self, name):
        self.map.indices = self.saved[name]
        self.gate.setCurrentIndex(0)
        self._refresh()

    def _place(self, index):
        slot = self.gate.currentIndex()
        self.map.indices[slot] = index
        self.gate.setCurrentIndex(min(slot + 1, 2))
        self._refresh()

    def _pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def _toggle(self):
        if self.timer.isActive():
            self._pause()
            return
        if self.progress.value() == self.progress.maximum():
            self.progress.setValue(0)
        self.start_ms = self.progress.value()
        self.clock.start()
        self.timer.start()
        self.play.setText("Pause")

    def _change_rate(self):
        if self.timer.isActive():
            self.start_ms = self.progress.value()
            self.clock.restart()

    def _tick(self):
        delta = round(self.clock.elapsed() * self.rate.currentData())
        self.progress.setValue(self.start_ms + delta)

    def _seek(self, value):
        if value == self.progress.maximum():
            self._pause()
        seconds = value / 1000
        end = self.progress.maximum() / 1000
        self.elapsed.setText(f"Entry +{seconds:.3f} / {end:.3f} s")
        ref = self.session.ref
        self.map.positions.clear()
        with QtCore.QSignalBlocker(self.laps):
            for n, item in self.items.items():
                label = f"Lap {n}" + (" (ref)" if n == ref else "")
                if n in self.rows:
                    row = self.rows[n]
                    stamp = row['Entry'] + seconds
                    if stamp + CLOCK_TOL >= row['Exit']:
                        stamp = row['Exit']
                    t = self.session.times[n]
                    self.map.positions[n] = tuple(
                        np.interp(stamp, t, axis)
                        for axis in self.session.paths[n].T)
                    if stamp >= row['Exit']:
                        label += "  Exit"
                    elif stamp + CLOCK_TOL >= row['Apex']:
                        label += "  Apex to exit"
                    else:
                        label += "  To apex"
                    speed, lines = _inputs(self.session.laps[n], stamp)
                    if speed:
                        label += f"  Speed {speed}"
                    label += (f"\nEntry {row['Entry']:.2f}   Now {stamp:.2f}"
                              f"   Exit {row['Exit']:.2f} s")
                    for line in lines:
                        label += '\n' + line
                    if (n, 'Apex') in self.gaps or (n, 'Exit') in self.gaps:
                        comparison = " "
                        base = self.rows[ref]
                        for gate in ('Exit', 'Apex'):
                            a = row[gate] - row['Entry']
                            b = base[gate] - base['Entry']
                            if seconds + CLOCK_TOL >= max(a, b):
                                gap = self.gaps.get((n, gate))
                                if gap is not None:
                                    comparison = f"{gate} vs ref ~{gap:+.2f} s"
                                break
                        label += '\n' + comparison
                item.setText(label)
        self.map.update()

    def _replay(self, rows):
        self._pause()
        self.rows = rows
        self.gaps = {}
        known = False
        if rows:
            self.gaps, known = _gate_gaps(self.session, self.map.indices, rows)
        duration = max((r['Segment (s)'] for r in rows.values()), default=0.)
        template = f"Entry +{duration:.3f} / {duration:.3f} s"
        self.elapsed.setFixedWidth(
            self.elapsed.fontMetrics().horizontalAdvance(template) + 8)
        for widget in (self.focus, self.play, self.rate, self.progress,
                       self.elapsed):
            widget.setEnabled(bool(rows))
        with QtCore.QSignalBlocker(self.progress):
            self.progress.setRange(0, max(1, int(np.ceil(duration * 1000))))
            self.progress.setValue(0)
        self._seek(0)
        warning = ("GPS lines and timing are approximate. Drift and sampling "
                   "can mimic differences.")
        if rows:
            warning += (" Equal time from entry; interpolated dots stop at "
                        "exit. Last shared gate: + slower; overlapping GPS "
                        "timing ranges hidden.")
            if not known:
                warning += " Missing GPS accuracy: affected gaps hidden."
        self.warning.setText(warning)

    def _refresh(self):
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        indices = self.map.indices
        times = self.session.times[self.session.ref]
        text = ', '.join(f"{name}: {times[i]:.3f} s" if i is not None
                         else f"{name}: ?" for name, i in
                         zip(corners.GATES, indices))
        self.status.setText(text)
        numbers = [n for n, item in self.items.items()
                   if item.checkState() == QtCore.Qt.CheckState.Checked]
        if None in indices:
            self.map.overlay(numbers)
            self._replay({})
            return
        try:
            out = self.session.compare(indices, numbers)
        except ValueError as exc:
            self.status.setText(f"{text}. {exc}")
            self.map.overlay(numbers)
            self._replay({})
            return
        errors = [f"Lap {n}: {msg}" for n, msg in out['excluded'].items()]
        if not numbers:
            errors.append("Check laps to compare")
        self.status.setText('. '.join([text, *errors]))
        rows = out['rows']
        ref = self.session.ref
        replay = rows if ref in rows else {
            **self.session.compare(indices, [ref])['rows'], **rows}
        self.map.overlay(replay)
        self._replay(replay)
        keys = dict.fromkeys(k for row in rows.values() for k in row)
        keys.update(dict.fromkeys(out['line_range']))
        labels = [f"Lap {n}" for n in rows]
        labels.extend(["N", "Median", "MAD", "Line range (m)"])
        self.table.setColumnCount(len(labels))
        self.table.setRowCount(len(keys))
        self.table.setHorizontalHeaderLabels(labels)
        self.table.setVerticalHeaderLabels(list(keys))
        for i, key in enumerate(keys):
            values = [r.get(key) for r in rows.values()]
            values.extend(out['spread'].get(key, (None,) * 3))
            values.append(out['line_range'].get(key))
            for j, value in enumerate(values):
                if value is not None:
                    item = QtWidgets.QTableWidgetItem(f"{value:.3f}")
                    self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()


def open_corners(parent, log, ref, speed):
    """Show a snapshot using the recorded lap number and speed index."""
    dialog = _Editor(parent, log, ref, speed)
    dialog.show()
    return dialog


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
