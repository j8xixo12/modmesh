# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Embeddable prescribed-height vertical tire experiment."""

import math

from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QScrollArea, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from . import _footprint, _plots


class VerticalBench(QWidget):
    """Compare station and single-point forces using the first tire spec."""

    def __init__(self, specs, parent=None):
        super().__init__(parent)
        self._specs = specs
        self.axle = QComboBox()
        self.axle.addItems(['Front', 'Rear'])
        self.case = QComboBox()
        self.case.addItems(['Equal bump', 'Outer-only bump'])
        self.bump_height = self._spin(0, 50, 12, 1, ' mm', 1)
        self.speed = self._spin(1, 100, 10, 1, ' m/s', 1)
        self.step = self._spin(0.1, 20, 3, 0.1, ' ms', 1)
        self.outer_radius_reduction = self._spin(0, 100, 0, 1, ' mm', 1)
        self.outer_radius_reduction.setToolTip(
            'Hypothetical reduction of one outer station radius, '
            'not tire data.')
        self.mode = QComboBox()
        self.mode.addItems(['Mode 0: all stations', 'Mode 2: centre only'])
        self.mode2_load = QLineEdit()
        self.mode2_shape = QLineEdit()
        self.mode2_speed = QLineEdit()
        self.mode2_reduction = QLineEdit()
        self.mode2_inputs = (self.mode2_load, self.mode2_shape,
                             self.mode2_speed, self.mode2_reduction)
        for widget in self.mode2_inputs:
            widget.setPlaceholderText('Required for mode 2')
            widget.setMinimumWidth(150)
        form = QFormLayout()
        for label, widget in [('Axle', self.axle), ('Bump', self.case),
                              ('Bump height', self.bump_height),
                              ('Speed', self.speed), ('Time step', self.step),
                              ('Hypothetical outer reduction',
                               self.outer_radius_reduction),
                              ('Damping', self.mode),
                              ('Unknown load (N)', self.mode2_load),
                              ('Unknown shape', self.mode2_shape),
                              ('Unknown speed (m/s)', self.mode2_speed),
                              ('Unknown reduction', self.mode2_reduction)]:
            form.addRow(label, widget)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        control_widget = QWidget()
        controls = QVBoxLayout(control_widget)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addLayout(form)
        controls.addWidget(self.summary)
        controls.addStretch()
        self.control_scroll = QScrollArea()
        self.control_scroll.setFrameShape(QScrollArea.NoFrame)
        self.control_scroll.setWidgetResizable(True)
        self.control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.control_scroll.setWidget(control_widget)
        self.control_scroll.setMinimumWidth(control_widget.sizeHint().width()
                                            + 24)
        self.force_plot = _plots.KCPlot('Vertical force', 'Time (s)', 'Fz (N)')
        self.radius_plot = _plots.KCPlot('Equivalent radius', 'Time (s)',
                                         'Radius (m)')
        plots = QVBoxLayout()
        plots.addWidget(self.force_plot)
        plots.addWidget(self.radius_plot)
        body = QHBoxLayout()
        body.addWidget(self.control_scroll, 1)
        body.addLayout(plots, 3)
        layout = QVBoxLayout(self)
        note = QLabel('Prescribed-height synthetic test, not game fidelity or '
                      'the whole-car 3/9-patch law.')
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addLayout(body)
        self.axle.currentIndexChanged.connect(self.reload)
        self.case.currentIndexChanged.connect(self._update)
        self.mode.currentIndexChanged.connect(self._update)
        for control in self.mode2_inputs:
            control.textChanged.connect(self._update)
        for control in (self.bump_height, self.speed, self.step,
                        self.outer_radius_reduction):
            control.valueChanged.connect(self._update)
        self.reload()

    @staticmethod
    def _spin(low, high, value, step, suffix, decimals):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setKeyboardTracking(False)
        return spin

    def reload(self):
        """Refresh the first tire for the selected axle."""
        try:
            tires = dict(self._specs(self.axle.currentIndex() == 0))
            self._tire = next(iter(tires.items()), None)
            self._update()
        except Exception as exc:
            self._tire = None
            self._clear(str(exc))

    def _clear(self, message):
        self.force_plot.set_curves([])
        self.radius_plot.set_curves([])
        self.summary.setText(message)

    def _update(self):
        for control in self.mode2_inputs:
            control.setEnabled(self.mode.currentIndex() == 1)
        try:
            if not self._tire:
                self._clear('No tire specs available.')
                return
            label, spec = self._tire
            radius = float(spec['radius'])
            mode = 2 if self.mode.currentIndex() else 0
            extra = {}
            if mode == 2:
                try:
                    values = [float(w.text()) for w in self.mode2_inputs]
                except ValueError:
                    self._clear('Mode 2: enter all four unknown inputs.')
                    return
                extra = dict(zip(('mode2_load', 'mode2_shape', 'mode2_speed',
                                  'mode2_reduction'), values))
            p = _footprint.Parameters(radius, float(spec['stiffness']),
                                      float(spec['damping']), 0.75 * radius,
                                      **extra)
            self.outer_radius_reduction.setMaximum(
                min(100.0, math.floor((p.radius - p.rim_radius) * 10000)
                    / 10))
            rows = _footprint.history(
                p, self.bump_height.value() / 1000, self.speed.value(),
                self.step.value() / 1000, self.case.currentIndex() == 1,
                mode=mode,
                outer_radius_reduction=self.outer_radius_reduction.value()
                / 1000)
            ts = [r[0] for r in rows]
            three = [r[1] for r in rows]
            one = [r[2] for r in rows]
            blue, orange, gray = (31, 95, 168), (194, 87, 26), (90, 90, 90)
            self.force_plot.set_curves([
                ('3 stations: raw sum', ts, [r['total'] for r in three],
                 gray, True),
                ('3 stations: equivalent', ts, [r['load'] for r in three],
                 blue, False),
                ('Single point', ts, [r['load'] for r in one], orange, False),
            ])
            self.radius_plot.set_curves([
                ('3 stations: loaded', ts, [r['radius_loaded'] for r in three],
                 blue, False),
                ('3 stations: effective rolling', ts,
                 [r['reff'] for r in three], blue, True),
                ('Single point: loaded', ts, [r['radius_loaded'] for r in one],
                 orange, False),
                ('Single point: effective rolling', ts,
                 [r['reff'] for r in one], orange, True),
            ])
            peak = max(three, key=lambda r: r['load'])
            single_peak = max(one, key=lambda r: r['load'])
            sampling = ''
            if self.step.value() / 1000 > 1.2 / self.speed.value() / 4:
                sampling = ('\nWarning: fewer than 4 time steps per bump; '
                            'sampling is too coarse to resolve the bump.')
            self.summary.setText(
                f'{label}\nRadius {radius * 1000:.1f} mm; '
                f'K {p.stiffness:.0f} N/m; C {p.damping:.0f} N s/m\n'
                f'3-point peak {peak["load"]:.0f} N, '
                f'single {single_peak["load"]:.0f} N\n'
                f'At 3-point peak: deflections '
                f'{", ".join(f"{x * 1000:.2f}" for x in peak["deflections"])}'
                f' mm; equivalent {peak["compression"] * 1000:.2f} mm\n'
                f'Rim contribution {peak["rim_load"]:.1f} N; '
                f'synthetic rim radius {p.rim_radius * 1000:.1f} mm.\n'
                'Raw sum > 10 N: divide by 3; otherwise use sum. '
                'Assumptions: rim stiffness 400000 N/m, damping scale 20; '
                'single point uses mode 0.' + sampling)
        except Exception as exc:
            self._clear('Vertical bench failed: ' + str(exc))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
