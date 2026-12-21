# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Retain a tuned vehicle and compare one setup change at a time."""

import copy

import numpy as np
from PySide6 import QtCore, QtWidgets

from ... import multibody
from ...multibody.suspension import tuning, virtual_tests
from . import _comparison, _plots
from ._channels import WHEELS

__all__ = ['open_tests']

_DYNAMIC = {
    'yaw_rate': ('Yaw rate', 'rad/s'),
    'speed': ('Speed', 'm/s'),
    'vertical_speed': ('CG vertical speed', 'm/s'),
}


def _values(result, key):
    if key in WHEELS:
        return result['loads'][:, WHEELS.index(key)]
    if key == 'roll':
        return np.degrees(result[key])
    return result[key]


def open_tests(parent, vehicle):
    """Show a nonmodal dialog with A fixed to the setup at opening."""
    dialog = _Dialog(parent, copy.deepcopy(vehicle))
    dialog.show()
    return dialog


class _Dialog(QtWidgets.QDialog):
    def __init__(self, parent, vehicle):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Virtual tests | A at opening: " + vehicle.name)
        self.resize(840, 620)
        self.vehicle = vehicle
        self.job = None
        self.results = {}
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._advance)
        self.finished.connect(self._stop)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.controls)
        layout.addWidget(self.controls)
        self.case = QtWidgets.QComboBox()
        self.case.addItems(list(virtual_tests.CASES))
        self.field = QtWidgets.QComboBox()
        for axle in ('front', 'rear'):
            base = tuning.baseline(getattr(vehicle, axle))
            for key, label, unit in tuning.FIELDS:
                if key in base:
                    self.field.addItem(f"{axle} {label} ({unit})",
                                       (axle, key, base[key]))
        self.value = QtWidgets.QDoubleSpinBox()
        self.original = QtWidgets.QLabel()
        self.run_a = QtWidgets.QPushButton("Run A")
        self.run_b = QtWidgets.QPushButton("Compare B")
        grid.addWidget(self.case, 0, 0, 1, 3)
        grid.addWidget(self.run_a, 0, 3)
        for i, widget in enumerate((self.field, self.original,
                                    self.value, self.run_b)):
            grid.addWidget(widget, 1, i)
        self.stop = QtWidgets.QPushButton("Stop")
        self.stop.setEnabled(False)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.stop)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Response"))
        self.response = QtWidgets.QComboBox()
        row.addWidget(self.response)
        self.peak = QtWidgets.QLabel()
        row.addWidget(self.peak, 1)
        layout.addLayout(row)
        self.plot = _comparison._Overlay()
        self.plot.set_xlabel("Time (s)")
        self.plot.inspected.connect(self._inspect)
        layout.addWidget(self.plot, 2)
        self.readout = QtWidgets.QLabel()
        layout.addWidget(self.readout)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        layout.addWidget(self.report, 1)
        self.case.currentIndexChanged.connect(self._reset)
        self.response.currentIndexChanged.connect(self._display)
        self.field.currentIndexChanged.connect(self._field)
        self.value.valueChanged.connect(self._edit)
        self.run_a.clicked.connect(lambda: self._start('A'))
        self.run_b.clicked.connect(lambda: self._start('B'))
        self.stop.clicked.connect(self._stop)
        self._reset()
        self._field()

    def _field(self):
        axle, key, value = self.field.currentData()
        clicks = key.endswith('_clicks')
        bounds = tuning.click_range(getattr(self.vehicle, axle)) if clicks \
            else (-100 if key == 'ride_height' else 0, 1e6)
        if bounds is None:
            raise ValueError(f"No click range for {axle} {key}")
        self.value.setDecimals(0 if clicks else 6)
        self.value.setRange(*bounds)
        self.original.setText(f"A: {value:g}   B:")
        self.value.setValue(value)
        self._edit()

    def _reset(self):
        case = self.case.currentText()
        self.circle = case == 'Steady circle'
        self.plot.setVisible(not self.circle)
        with QtCore.QSignalBlocker(self.response):
            self.response.clear()
            if not self.circle:
                for key, (name, unit) in _DYNAMIC.items():
                    self.response.addItem(f"{name} ({unit})", (key, unit))
            self.response.addItem("Roll (deg)", ('roll', 'deg'))
            for wheel in WHEELS:
                self.response.addItem(f"{wheel} normal load (N)",
                                      (wheel, 'N'))
            default = {'Straight braking': 'speed',
                       'Road disturbance': 'vertical_speed'}.get(case)
            if default:
                self.response.setCurrentIndex(list(_DYNAMIC).index(default))
        self.results.clear()
        self._edit()

    def _edit(self):
        self.results.pop('B', None)
        self.run_b.setEnabled('A' in self.results)
        text = ("Change one setting and compare B." if self.results
                else "Run A to retain a baseline.")
        self.status.setText(text)
        self._display()

    def _start(self, label):
        if label == 'A':
            self.results.clear()
        self._edit()
        self.label = label
        self.controls.setEnabled(False)
        self.stop.setEnabled(True)
        self.timer.start(1)

    def _stop(self):
        self.timer.stop()
        self.job = None
        self.controls.setEnabled(True)
        self.stop.setEnabled(False)
        self.status.setText("Stopped")

    def _advance(self):
        if not self.timer.isActive():
            return
        try:
            if self.job is None:
                vm = self.vehicle
                if self.label == 'B':
                    axle, key, _ = self.field.currentData()
                    vm = vm.with_setup(**{axle: {key: self.value.value()}})
                self.job = virtual_tests.steps(multibody, vm,
                                               self.case.currentText())
            progress, result = next(self.job)
            if result is None:
                self.status.setText(f"{self.label}: {progress:.0%}")
                return
            self._stop()
            self.results[self.label] = result
            self.run_b.setEnabled(True)
            self.status.setText(f"{self.label} complete")
            self._display()
        except (ValueError, RuntimeError, ArithmeticError, LookupError,
                TypeError, AttributeError) as exc:
            self._stop()
            self.results.pop(self.label, None)
            self._edit()
            self.status.setText(f"Test failed: {exc}")

    def _position(self, i):
        unit = "m/s^2" if self.circle else "s"
        return f"{self.axis[i]:g} {unit}"

    def _sample(self, i):
        fields = [self._position(i)]
        for label, values in self.values.items():
            fields.append(f"{label}: {values[i]:.7g} {self.unit}")
        if self.delta is not None:
            fields.append(f"B - A: {self.delta[i]:+.6g} {self.unit}")
        return "    |    ".join(fields)

    def _inspect(self, x):
        if self.circle or not self.values:
            return
        if x is None or not self.axis[0] <= x <= self.axis[-1]:
            self.plot.set_cursor(None)
            self.readout.setText("Hover for nearest sample. Wheel: zoom. "
                                 "Drag: pan. Double click: reset.")
            return
        i = np.argmin(abs(self.axis - x))
        self.plot.set_cursor(float(self.axis[i]))
        self.readout.setText(self._sample(i))

    def _display(self):
        case = self.case.currentText()
        key, self.unit = self.response.currentData()
        self.plot.set_ylabel(self.unit)
        self.plot.set_cursor(None)
        self.peak.clear()
        self.readout.clear()
        self.values = {}
        self.delta = None
        lines = [virtual_tests.CASES[case]]
        curves = []
        for label, r in self.results.items():
            axis = r['ay' if self.circle else 'time']
            if label == 'A':
                lines = [r['definition']]
                self.axis = axis
            elif not np.array_equal(self.axis, axis):
                raise ValueError("A and B sample positions differ")
            y = self.values[label] = _values(r, key)
            lines.append(f"{label}: {r['limits']}")
            loads = r['loads']
            lines.append(f"Peak |roll| {np.degrees(abs(r['roll']).max()):.3f}"
                         f" deg. Minimum wheel load {loads.min():.1f} N.")
            if 'time' not in r:
                for ay, row in zip(r['ay'], loads):
                    text = ', '.join(f"{v:.1f}" for v in row)
                    lines.append(f"{ay:g} m/s^2 FL/FR/RL/RR (N): {text}")
                continue
            color = (_plots.PREVIOUS_COLOR if label == 'A'
                     else _plots.CURRENT_COLOR)
            curves.append((label, axis, y, color, label == 'A'))
            lines.append(f"{self.response.currentText()}: "
                         f"{y.min():.7g} to {y.max():.7g}."
                         f" Final speed {r['speed'][-1]:.3f} m/s.")
        self.plot.set_curves(curves)
        if 'B' in self.values:
            self.delta = self.values['B'] - self.values['A']
            i = np.argmax(abs(self.delta))
            self.peak.setText(f"Peak |B - A|: {abs(self.delta[i]):.6g} "
                              f"{self.unit} at {self._position(i)}")
        if self.circle and self.values:
            self.readout.setText('\n'.join(
                self._sample(i) for i in range(len(self.axis))))
        else:
            self._inspect(None)
        self.report.setPlainText('\n'.join(lines))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
