# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Compare an open-loop MBS run with a recorded reference lap window."""

import copy

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ... import multibody
from ...multibody.suspension import free_driving
from . import _motion, _plots
from ._comparison import _trace

__all__ = ['open_free_driving']

_ERRORS = (ValueError, RuntimeError, ArithmeticError, LookupError,
           TypeError, AttributeError)


def open_free_driving(parent, log, ref, speed, vehicle, mgr=None, shell=None):
    """Show a nonmodal setup snapshot for lap number ref and speed index."""
    dialog = _Dialog(parent)
    try:
        lap = free_driving.reference_lap(log, ref, speed)
        dialog.configure(lap, ref, copy.deepcopy(vehicle), mgr, shell)
    except _ERRORS as exc:
        dialog.status.setText(f"Cannot open free driving: {exc}")
    dialog.show()
    return dialog


class _Path(_plots.KCPlot):
    """Time is independent of either coordinate on a looping path."""

    seeked = QtCore.Signal(float)
    equal_axes = True

    def __init__(self):
        super().__init__("World path", "Forward (m)", "Left (m)")
        self.clocks = {}
        self.seconds = None
        self.setToolTip("Right-click near a path to seek. "
                        "At a crossing, use the time plots.")

    def mousePressEvent(self, event):
        if (event.button() != QtCore.Qt.MouseButton.RightButton
                or not self.clocks):
            return super().mousePressEvent(event)
        x, y = self._to_data(event.position())
        nearest = []
        for label, t in self.clocks.items():
            px, py = self._arrays[label]
            squared = (px - x)**2 + (py - y)**2
            i = np.argmin(squared)
            nearest.append((squared[i], t[i]))
        self.seeked.emit(min(nearest)[1])
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.seconds is None or self.limits() is None:
            return
        rect = self._lineplot_rect()
        transform = self._mapper(rect)
        with QtGui.QPainter(self) as painter:
            painter.setClipRect(rect)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(QtGui.QPen(self.palette().window().color(), 2))
            for i, (label, t) in enumerate(self.clocks.items()):
                x, y = (np.interp(self.seconds, t, v)
                        for v in self._arrays[label])
                painter.setBrush(self._series_color(self.model.series(i)))
                painter.drawEllipse(transform(x, y), 6, 6)


class _TimePlot(_plots.ReplayPlot):
    _draw_legend = _plots.KCPlot._draw_legend


class _Dialog(QtWidgets.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Free driving")
        available = self.screen().availableGeometry()
        self.resize(min(1260, available.width() - 32),
                    min(814, available.height() - 70))
        self.layout_box = QtWidgets.QVBoxLayout(self)
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.layout_box.addWidget(self.status)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._advance)
        self.job = None
        self.finished.connect(self._stop)

    def configure(self, lap, ref, vehicle, mgr, shell):
        self.lap, self.vehicle = lap, vehicle
        length = int((lap['time'][-1] + 1e-9) * 1000) / 1000
        if length < 0.01:
            raise ValueError("Reference lap too short")
        self.setWindowTitle(f"Free driving | Lap {ref} ({length:g} s) | "
                            f"Setup at opening: {vehicle.name}")
        self.pages = QtWidgets.QTabWidget()
        self.layout_box.addWidget(self.pages, 1)
        setup = QtWidgets.QWidget()
        settings = QtWidgets.QVBoxLayout(setup)
        self.pages.addTab(setup, "Lap and setup")
        self.controls = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.controls)
        settings.addWidget(self.controls)

        def field(index, label, low, high, value):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(low, high)
            spin.setValue(value)
            spin.setSingleStep(0.1)
            spin.valueChanged.connect(self._clear)
            row, col = divmod(index, 3)
            grid.addWidget(QtWidgets.QLabel(label), row, 2 * col)
            grid.addWidget(spin, row, 2 * col + 1)
            return spin

        self.start = field(0, "Lap start (s)", 0, length, 0)
        limit = min(free_driving.MAX_DURATION, length)
        self.duration = field(1, "Duration (s)", 0.01, limit, 4)
        self.zero = field(2, "Logged zero (deg)", -720, 720, 0)
        ratio = vehicle.steer_ratio
        label = "Steer ratio" if ratio else "Assumed ratio"
        self.ratio = field(3, label, 0.1, 200, ratio or 15)
        self.drive = field(4, "Rear drive Fx/Fz", 0, 2, 0.5)
        self.brake = field(5, "All brakes -Fx/Fz", 0, 2, 0.8)
        self.invert = QtWidgets.QCheckBox("Logged positive is right")
        check = lap.get('steering_check')
        if check is not None and abs(check) > .5:
            direction = "right" if check < 0 else "left"
            self.invert.setText("Logged positive is right "
                                f"(GPS suggests {direction}; verify)")
        self.invert.toggled.connect(self._clear)
        grid.addWidget(self.invert, 2, 0, 1, 3)
        buttons = QtWidgets.QHBoxLayout()
        self.full_lap = QtWidgets.QPushButton("Full lap")
        self.full_lap.clicked.connect(
            lambda: self._select_window(0, self.duration.maximum()))
        self.full_lap.setEnabled(length <= free_driving.MAX_DURATION)
        self.full_lap.setAutoDefault(False)
        buttons.addWidget(self.full_lap)
        self.run = QtWidgets.QPushButton("Run")
        self.run.clicked.connect(self._run)
        self.cancel = QtWidgets.QPushButton("Stop")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._stop)
        buttons.addWidget(self.run)
        buttons.addWidget(self.cancel)
        settings.addLayout(buttons)
        settings.addWidget(QtWidgets.QLabel(
            "Click to set start. Shift+drag to select a window. "
            "Wheel to zoom. Double-click to reset the view."))
        self.preview = []
        for key, title, unit, scale in (
                ('speed', "Recorded speed", "km/h", 3.6),
                ('steering', "Logged steering wheel", "deg", 180 / np.pi)):
            if key not in lap['data']:
                continue
            plot = _plots.ReplayPlot(title, "Lap time (s)", unit)
            x, y = _trace(lap['time'], lap['time'], lap['data'][key])
            plot.set_curves([("", x, y * scale, _plots.CURRENT_COLOR, False)])
            plot.selection_enabled = True
            plot.seeked.connect(self._select_start)
            plot.selected.connect(self._select_window)
            settings.addWidget(plot, 1)
            self.preview.append(plot)
        for plot in self.preview:
            plot.share_time(self.preview)
        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(95)
        settings.addWidget(self.notes)

        data = QtWidgets.QWidget()
        plots = QtWidgets.QGridLayout(data)
        self.player = _motion.MotionPlayer()
        self.pages.addTab(self.player, "Motion and tires")
        self.pages.addTab(data, "Path and inputs")
        if mgr is not None:
            self.player.enable_3d(mgr, shell)
        self.player.time_changed.connect(self._sync)
        self.path = _Path()
        self.path.seeked.connect(self.player.seek)
        self.speed = _TimePlot("Speed", "Time (s)", "m/s")
        self.wheel = _TimePlot("Wheel (+left)", "Time (s)", "deg")
        self.pedals = _TimePlot("Pedals", "Time (s)", "%")
        self.traces = (self.speed, self.wheel, self.pedals)
        plots.addWidget(self.path, 0, 0, 3, 1)
        for row, plot in enumerate(self.traces):
            plots.addWidget(plot, row, 1)
            plot.share_time(self.traces)
            plot.selection_enabled = True
            plot.seeked.connect(self.player.seek)
            plot.selected.connect(self._focus)
            plot.setToolTip("Click or drag to seek. Shift+drag to zoom. "
                            "Ctrl+drag to pan. Double-click to reset.")
        self.inspection = QtWidgets.QLabel()
        self.inspection.setWordWrap(True)
        plots.addWidget(self.inspection, 3, 0, 1, 2)
        self._clear()

    def _select_start(self, start):
        last = self.start.maximum() - self.duration.value()
        self.start.setValue(min(start, last))

    def _select_window(self, start, end):
        start = max(0., min(start, self.start.maximum() - .01))
        self.start.setValue(start)
        self.duration.setValue(min(end, self.start.maximum()) - start)
        self._highlight()

    def _highlight(self):
        t = self.start.value()
        for plot in self.preview:
            plot.interval = t, t + self.duration.value()
            plot.update()

    def _focus(self, start, end):
        for plot in self.traces:
            plot.interval = None
            if end > start:
                plot._follow_time(False, start, end)
            plot.update()

    def _clear(self):
        self.player.clear()
        self.path.clocks.clear()
        self.path.seconds = None
        self._highlight()
        self.pages.setCurrentIndex(0)
        self.pages.setTabEnabled(1, False)
        self.pages.setTabEnabled(2, False)
        for plot in (self.path, *self.traces):
            plot.set_cursor(None)
            plot.set_curves([])
        self.status.setText("Choose a straight start. Check steering sign, "
                            "zero and gains. Unvalidated; no lap prediction.")
        self._notes(self.lap['notes'])

    def _sync(self, seconds):
        self.path.seconds = seconds
        self.path.update()
        for plot in self.traces:
            plot.set_cursor(seconds)
        self.inspection.setText(
            f"Lap {self.start.value() + seconds:.3f} s   |   "
            f"Run {seconds:.3f} s   |   Right-click a path or drag on a "
            "trace to seek. Open Motion and tires for this sample.")

    def _notes(self, notes):
        source = self.lap['sources']['speed']
        self.notes.setPlainText(
            f"Initial speed only: {source or 'unnamed source'} "
            f"(index {self.lap['speed_index']}). Flat road, straight start, "
            "linear rack gain, open loop. No powertrain, ABS or drag.\n"
            "Pedal fractions scale force requests. GPS aligned by initial "
            "0.25 s chord; sensor offsets and steering zero can cause drift."
            "\n" + "\n".join(notes))

    def _run(self):
        self._clear()
        try:
            self.record = free_driving.window(
                self.lap, self.start.value(), self.duration.value(),
                zero=np.radians(self.zero.value()),
                sign=-1 if self.invert.isChecked() else 1)
            self._notes(self.record['notes'])
            inputs = self.record['inputs']
            self.job = free_driving.steps(
                multibody, self.vehicle, **inputs, ratio=self.ratio.value(),
                keep_partial=True,
                drive_gain=self.drive.value(), brake_gain=self.brake.value())
            for widget in (*self.preview, self.controls, self.run,
                           self.full_lap):
                widget.setEnabled(False)
            self.cancel.setEnabled(True)
            self.status.setText("Building vehicle...")
            self.timer.start(1)
        except _ERRORS as exc:
            self._stop()
            self.status.setText(str(exc))

    def _stop(self):
        self.timer.stop()
        if self.job is not None:
            self.job.close()
            self.job = None
            for widget in (*self.preview, self.controls, self.run):
                widget.setEnabled(True)
            self.full_lap.setEnabled(
                self.start.maximum() <= free_driving.MAX_DURATION)
            self.cancel.setEnabled(False)
            self.status.setText("Stopped")

    def _advance(self):
        if self.job is None:
            return
        try:
            progress, result = next(self.job)
            if result is None:
                self.status.setText(f"Simulating: {progress:.0%}")
                return
            self._stop()
            self._compare(result)
        except _ERRORS as exc:
            self._stop()
            self._clear()
            self.status.setText(f"Simulation failed: {exc}")

    def _compare(self, result):
        model, log = _plots.CURRENT_COLOR, _plots.PREVIOUS_COLOR
        stop = result.get('stop_reason')
        if stop:
            self.record = free_driving.trim_record(
                self.record, result['time'][-1])
        record = self.record
        inputs = record['inputs']
        time = inputs['time']
        data = self.lap['data']
        record['logged'] = (self.lap['time'] - self.start.value(), data)
        record['assumed'] = {
            'drive': not {'accelerator_pos', 'throttle_pos'} & data.keys(),
            'brake': 'brake_pos' not in data,
        }
        self.wheel.set_curves([
            ("Adjusted", time, np.degrees(inputs['steering']), model, False)])
        self.pedals.set_curves([
            (k.title() + (" (assumed)" if record['assumed'][k] else ""),
             time, 100 * inputs[k], color, k == 'brake')
            for k, color in (('drive', model), ('brake', log))])
        self.speed.set_curves([
            ("MBS", result['time'], result['speed'], model, False),
            ("Log", time, record['speed'], log, True)])
        errors = free_driving.comparison(record, result)
        delta = errors['speed_error'][-1]
        text = (f"Final speed MBS - log: {delta:+.2f} m/s. "
                f"RMS: {errors['speed_rms']:.2f} m/s. ")
        curves: list = [("MBS", result['x'], result['y'], model, False)]
        self.path.clocks['MBS'] = result['time']
        if 'x' in record:
            self.path.clocks['GPS'] = time
            curves.append(("GPS", record['x'], record['y'], log, True))
            gap = errors['separation'][-1]
            text += (f"Endpoint separation: {gap:.2f} m. "
                     f"Path RMS: {errors['position_rms']:.2f} m.")
        else:
            text += "GPS unavailable; see notes."
        self.path.set_curves(curves)
        self.player.set_run(result, record, self.vehicle)
        self.pages.setTabEnabled(1, True)
        self.pages.setTabEnabled(2, True)
        self.pages.setCurrentWidget(self.player)
        if stop:
            text = (f"Partial run to {time[-1]:.3f} s. {stop}. "
                    f"Errors on this interval only. {text}")
            self.player.set_time(time[-1])
        if result['minimum_load'].min() <= 0:
            text += " Warning: zero model wheel load."
        if any("conflicts with GPS" in n for n in record['notes']):
            text += " Check steering sign: GPS suggests the opposite."
        if any("assuming zero" in n for n in record['notes']):
            text += " Missing pedal input assumed zero."
        self.status.setText(text + " Unvalidated; no lap prediction.")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
