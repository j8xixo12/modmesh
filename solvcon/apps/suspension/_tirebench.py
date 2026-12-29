# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Steady, single-contact native tire comparison."""

import math

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from tracklab import tirerig

from . import _plots


class _TirePlot(_plots.KCPlot):
    def __init__(self, *args):
        super().__init__(*args)
        self.cursor_values = {}

    def marker(self, label):
        if self.cursor is None:
            return None
        return self.cursor_values.get(label)

    def force_text(self, label, reference):
        force = self.cursor_values[label]
        text = f'{round(force)} N'
        if reference is not None:
            change = force - self.cursor_values[reference]
            text += f' ({round(change):+d})'
        return text


class TireBench(QWidget):
    """Compare the tire specs returned by ``specs(front)``."""

    _colors = (
        (31, 95, 168), (194, 87, 26), (42, 140, 75),
        (150, 75, 160), (160, 135, 20), (35, 145, 155),
    )

    def __init__(self, specs, parent=None):
        super().__init__(parent)
        self._specs = specs
        self.axle = QComboBox()
        self.axle.addItems(['Front', 'Rear'])
        self.sweep = QComboBox()
        self.sweep.addItems(['Longitudinal', 'Lateral'])
        self.load = self._spin(100, 10000, 2050, 100, ' N')
        self.camber = self._spin(-15, 15, 0, 0.5, ' deg')
        self.speed = self._spin(2.51, 100, 10, 1, ' m/s')
        self.kappa = self._spin(-1, 1, 0, 0.02, '', 3)
        self.angle = self._spin(-15, 15, 0, 0.5, ' deg')
        self.cursor = self._spin(-1, 1, 0, 0.02, '', 3)
        self.heat_rig = QComboBox()
        self.heat_manual = QCheckBox('Manual')
        self.heat_reset = QPushButton('Reset')
        self.heat_values = [
            self._spin(-100, 300, 25, 5, '', 1),
            self._spin(-100, 300, 25, 5, '', 1),
            self._spin(-100, 300, 25, 5, '', 1),
            self._spin(0, 1, 0, 0.05, '', 2),
        ]
        for spin, label in zip(self.heat_values,
                               ('Tread C', 'Carcass C', 'Gas C', 'Wear')):
            spin.setPrefix(label + ' ')
        self._heat_overrides = {}
        self._heat_readings = {}

        form = QFormLayout()
        self._form = form
        form.addRow('Axle', self.axle)
        form.addRow('Sweep', self.sweep)
        form.addRow('Normal load', self.load)
        form.addRow('Camber', self.camber)
        form.addRow('Speed', self.speed)
        form.addRow('Fixed kappa', self.kappa)
        form.addRow('Fixed angle', self.angle)
        form.addRow('Cursor', self.cursor)
        self.heat_box = QWidget()
        heat_layout = QVBoxLayout(self.heat_box)
        heat_layout.setContentsMargins(0, 0, 0, 0)
        heat_row = QHBoxLayout()
        for item in (self.heat_rig, self.heat_manual, self.heat_reset):
            heat_row.addWidget(item)
        heat_layout.addLayout(heat_row)
        values_row = QGridLayout()
        for index, spin in enumerate(self.heat_values):
            spin.setMinimumWidth(spin.sizeHint().width())
            values_row.addWidget(spin, index // 2, index % 2)
        heat_layout.addLayout(values_row)
        form.addRow('Held heat', self.heat_box)
        self.heat_note = QLabel('Held inputs; no heating during sweep.')
        self.heat_note.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        control_widget = QWidget()
        controls = QVBoxLayout(control_widget)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addLayout(form)
        controls.addWidget(self.heat_note)
        controls.addWidget(self.summary)
        controls.addStretch()
        self.control_scroll = QScrollArea()
        self.control_scroll.setFrameShape(QScrollArea.NoFrame)
        self.control_scroll.setWidgetResizable(True)
        self.control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.control_scroll.setWidget(control_widget)
        self.control_scroll.setMinimumWidth(control_widget.sizeHint().width()
                                            + 24)

        self.fx_plot = _TirePlot('Longitudinal force', 'Kappa', 'Fx (N)')
        self.fy_plot = _TirePlot('Lateral force', 'Kappa', 'Fy (N)')
        plots = QVBoxLayout()
        plots.addWidget(self.fx_plot)
        plots.addWidget(self.fy_plot)
        body = QHBoxLayout()
        body.addWidget(self.control_scroll, 1)
        body.addLayout(plots, 3)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            'Steady native rig: one contact, forward speed > 2.5 m/s.'))
        layout.addLayout(body)

        self.axle.currentIndexChanged.connect(self.reload)
        self.sweep.currentIndexChanged.connect(self._sweep_changed)
        for control in (self.load, self.camber, self.speed,
                        self.kappa, self.angle):
            control.valueChanged.connect(self._update_curves)
        self.cursor.valueChanged.connect(self._update_summary)
        self.heat_rig.currentIndexChanged.connect(self._select_heat)
        self.heat_manual.toggled.connect(self._change_heat)
        self.heat_reset.clicked.connect(self._reset_heat)
        for spin in self.heat_values:
            spin.valueChanged.connect(self._change_heat)
        self.reload()

    @staticmethod
    def _spin(low, high, value, step, suffix, decimals=2):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setKeyboardTracking(False)
        return spin

    def reload(self):
        """Refresh the tire specs for the selected axle."""
        try:
            self._tires = dict(self._specs(self.axle.currentIndex() == 0))
        except Exception as exc:
            self._tires = {}
            self._sync_heat()
            self._clear(str(exc))
            return
        self._sync_heat()
        self._update_curves()

    def _sync_heat(self):
        selected = self.heat_rig.currentText()
        labels = [label for label, spec in self._tires.items()
                  if spec.get('thermal')]
        self._heat_overrides = {
            label: state for label, state in self._heat_overrides.items()
            if label in labels
        }
        self.heat_rig.blockSignals(True)
        self.heat_rig.clear()
        self.heat_rig.addItems(labels)
        if selected in labels:
            self.heat_rig.setCurrentText(selected)
        self.heat_rig.blockSignals(False)
        self._form.setRowVisible(self.heat_box, bool(labels))
        self.heat_note.setVisible(bool(labels))
        self._select_heat()

    def _select_heat(self):
        label = self.heat_rig.currentText()
        spec = self._tires.get(label, {})
        initial = spec.get('tire_c', 25.0)
        state = self._heat_overrides.get(label, (initial, initial, initial, 0))
        self.heat_manual.blockSignals(True)
        self.heat_manual.setChecked(label in self._heat_overrides)
        self.heat_manual.blockSignals(False)
        for spin, value in zip(self.heat_values, state):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
            spin.setEnabled(label in self._heat_overrides)
        self.heat_reset.setEnabled(label in self._heat_overrides)

    def _change_heat(self):
        label = self.heat_rig.currentText()
        if not label:
            return
        if self.heat_manual.isChecked():
            self._heat_overrides[label] = tuple(
                spin.value() for spin in self.heat_values)
        else:
            self._heat_overrides.pop(label, None)
        self._select_heat()
        self._update_curves()

    def _reset_heat(self):
        self._heat_overrides.pop(self.heat_rig.currentText(), None)
        self._select_heat()
        self._update_curves()

    def _sweep_changed(self):
        lateral = self.sweep.currentIndex() == 1
        self.kappa.setEnabled(lateral)
        self.angle.setEnabled(not lateral)
        self.cursor.blockSignals(True)
        self.cursor.setRange(-15 if lateral else -1, 15 if lateral else 1)
        self.cursor.setValue(0)
        self.cursor.setSuffix(' deg' if lateral else '')
        self.cursor.blockSignals(False)
        self._update_curves()

    def _clear(self, message):
        self._heat_readings = {}
        self._cursor_specs = {}
        self.fx_plot.cursor_values = {}
        self.fy_plot.cursor_values = {}
        self.fx_plot.set_curves([])
        self.fy_plot.set_curves([])
        self.summary.setText(message)

    def _update_curves(self):
        lateral = self.sweep.currentIndex() == 1
        self.kappa.setEnabled(lateral)
        self.angle.setEnabled(not lateral)
        xlabel = 'Slip angle (deg)' if lateral else 'Kappa'
        self.fx_plot.set_xlabel(xlabel)
        self.fy_plot.set_xlabel(xlabel)
        bounds = (-15, 15) if lateral else (-1, 1)
        xs = np.linspace(*bounds, 61, dtype='float64')
        fx, fy = [], []
        cursor_specs = {}
        self._heat_readings = {}
        try:
            for index, (label, spec) in enumerate(self._tires.items()):
                spec = dict(spec)
                if label in self._heat_overrides and spec.get('thermal'):
                    spec['heat_state'] = self._heat_overrides[label]
                camber = math.radians(self.camber.value())
                height = tirerig._height(spec, camber, self.load.value())
                cursor_specs[label] = (spec, camber, height)
                points = [self._point(spec, camber, height, x, lateral)
                          for x in xs]
                if spec.get('thermal'):
                    self._heat_readings[label] = (
                        points[0]['tire_kpa'], points[0]['grip_factor'])
                color = self._colors[index % len(self._colors)]
                fx.append((label, xs, [p['fx_n'] for p in points],
                           color, False))
                fy.append((label, xs, [p['fy_n'] for p in points],
                           color, False))
            self.fx_plot.set_curves(fx)
            self.fy_plot.set_curves(fy)
            self._cursor_specs = cursor_specs
            self._update_summary()
        except Exception as exc:
            self._clear('Tire bench failed: ' + str(exc))

    def _point(self, spec, camber, height, x, lateral):
        return tirerig._point(
            spec, speed=self.speed.value(), load=self.load.value(),
            camber=camber, height=height,
            kappa=self.kappa.value() if lateral else x,
            angle=math.radians(x if lateral else self.angle.value()))

    def _update_summary(self):
        x = self.cursor.value()
        labels = self.fx_plot.labels()
        if not labels:
            self.summary.setText('No tire specs available.')
            return
        lateral = self.sweep.currentIndex() == 1
        try:
            points = {
                label: self._point(spec, camber, height, x, lateral)
                for label, (spec, camber, height) in self._cursor_specs.items()
            }
        except Exception as exc:
            self._clear('Tire bench failed: ' + str(exc))
            return
        self.fx_plot.cursor_values = {
            label: point['fx_n'] for label, point in points.items()}
        self.fy_plot.cursor_values = {
            label: point['fy_n'] for label, point in points.items()}
        self.fx_plot.set_cursor(x)
        self.fy_plot.set_cursor(x)
        reference = labels[0] if len(labels) > 1 else None
        lines = ['Cursor: differences vs ' + reference if reference is not None
                 else 'Forces at cursor']
        for label in labels:
            fx = self.fx_plot.force_text(label, reference)
            fy = self.fy_plot.force_text(label, reference)
            lines.append(f'{label}: Fx {fx}, Fy {fy}')
            if label in self._heat_readings:
                pressure, grip = self._heat_readings[label]
                lines.append(f'  {pressure:.1f} kPa gauge, grip {grip:.3f}')
        self.summary.setText('\n'.join(lines))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
