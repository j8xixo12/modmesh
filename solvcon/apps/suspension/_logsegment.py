# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Pick a RaceChrono interval and edit only the second suspension."""

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QVBoxLayout, QWidget,
)

from tracklab import calibrated, logdriver, vehicle
from tracklab.tools.alignment_fields import AlignmentFields
from tracklab.tools.rate_field import RateField

from . import _plots, _window


class SuspensionRates(QGroupBox):
    changed = Signal()

    def __init__(self):
        super().__init__('B  |  Suspension')
        layout = QVBoxLayout(self)
        layout.setSpacing(3)
        rates = QWidget()
        grid = QGridLayout(rates)
        grid.setContentsMargins(4, 3, 4, 3)
        grid.setVerticalSpacing(3)
        self.fields = {}
        self._values = {}
        for i, header in enumerate(('Rate', 'A', 'B / A', 'B')):
            grid.addWidget(QLabel(f'<b>{header}</b>'), 0, i)
        base = vehicle.vehicle_model(calibrated.MODEL.profile)
        for axle, model in (('front', base.front), ('rear', base.rear)):
            for key, name, source in (
                ('spring', 'spring [N/mm]', model.spring_k / 1000),
                ('damper', 'damper [N s/mm]', model.spring_c / 1000),
                ('bar', 'bar [N m/rad]', model.arb['k']),
            ):
                row = grid.rowCount()
                label = QLabel(f'{axle.title()} {name}')
                factor = RateField(f'{axle}_{key}')
                factor.setToolTip(
                    'Positive spring rate. Preload keeps the same ride height.'
                    if key == 'spring' else
                    'Set to 0% to disable this coefficient.')
                value = QLabel()
                for col, control in enumerate(
                        (label, QLabel(f'{source:.2f}'), factor, value)):
                    grid.addWidget(control, row, col)
                self.fields[f'{axle}_{key}'] = factor
                self._values[factor] = source, value
                factor.valueChanged.connect(self._update)
        self.alignment = AlignmentFields(vehicle.Suspension())
        self.alignment.set_baseline(base)
        self.alignment.changed.connect(self.changed)
        self.edits = QTabWidget()
        self.edits.addTab(rates, 'Rates')
        self.edits.addTab(self.alignment, 'Alignment')
        layout.addWidget(self.edits)
        self.reset = QPushButton('Match A')
        self.example = QPushButton('Rear bar +25%')
        self.reset.clicked.connect(lambda: self._preset(100))
        self.example.clicked.connect(lambda: self._preset(125))
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset)
        buttons.addWidget(self.example)
        layout.addLayout(buttons)
        self._update()

    def _preset(self, bar):
        for key, spin in self.fields.items():
            with QSignalBlocker(spin):
                spin.setValue(bar if key == 'rear_bar' else 100)
        self.alignment.set_suspension(vehicle.Suspension())
        self._update()

    def _update(self):
        for spin, (base, value) in self._values.items():
            rate = base * spin.factor()
            value.setText(f'{rate:.2f}' if 1 <= rate < 1e5
                          else f'{rate:.4g}')
        self.changed.emit()

    def rates(self):
        return vehicle.Suspension(**{key: field.factor()
                                     for key, field in self.fields.items()},
                                  **self.alignment.values())

    def description(self):
        edits = [f'{key.replace("_", " ")} {field.value():.15g}%'
                 for key, field in self.fields.items() if field.value() != 100]
        edits.extend(self.alignment.description())
        return ', '.join(edits) if edits else 'matches A'


class SegmentPage(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.log = None
        self.segment = None
        self.bounds = (0.0, 0.0)
        self._shown = (0.0, 0.0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        self.lap = QComboBox()
        self.lap.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.lap.setToolTip(
            'Choose a lap, then Shift+drag to shorten the selection. '
            'Whole log expands the view without changing the selection.')
        self.start = _window._spin(0, 1e5, 0, ' s', decimals=6, step=0.1)
        self.length = _window._spin(0, 3600, 0, ' s', decimals=6)
        self.restore = QPushButton('Use log selection')
        self.focus = QPushButton('Zoom to selection')
        for widget in (QLabel('Range'), self.lap, QLabel('CAN from'),
                       self.start, QLabel('For'), self.length, self.restore,
                       self.focus):
            controls.addWidget(widget)
        controls.addStretch()
        self.run = QPushButton('Run A/B')
        self.run.setProperty('primary', True)
        self.run.setEnabled(False)
        controls.addWidget(self.run)
        layout.addLayout(controls)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        body = QHBoxLayout()
        charts = QVBoxLayout()
        charts.addWidget(QLabel(
            '<b>Shift+drag</b> to select up to 60 s. Click to inspect. '
            'Scroll to zoom, Ctrl+drag to pan.'))
        self.hand = _plots.ReplayPlot(
            'Handwheel  |  left positive', 'CAN time [s]', 'deg')
        self.pedals = _plots.ReplayPlot(
            'Accelerator (solid)  /  brake (dashed)', 'CAN time [s]', '%')
        self.plots = (self.hand, self.pedals)
        for plot in self.plots:
            plot.setMinimumWidth(350)
            plot.share_time(self.plots)
            plot.selection_enabled = True
            plot.selected.connect(self._select)
            plot.seeked.connect(self._inspect)
            charts.addWidget(plot, 1)
        self.readout = QLabel()
        self.readout.setWordWrap(True)
        charts.addWidget(self.readout)
        body.addLayout(charts, 1)
        side = QVBoxLayout()
        self.suspension = SuspensionRates()
        self.suspension.changed.connect(self.changed)
        side.addWidget(self.suspension)
        side.addStretch()
        body.addLayout(side)
        layout.addLayout(body, 1)
        hint = QLabel(
            'Flat, dry road. Start on a straight with the clutch engaged. '
            'A corner entry may use up to 12 s of earlier controls. '
            'The first 180 ms can include launch transients. '
            'GPS and measured responses are visual references only. '
            'Springs must be positive. Dampers and bars can be 0%. '
            'Extreme rates may give unreliable results.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.start.valueChanged.connect(self._manual)
        self.length.valueChanged.connect(self._manual)
        self.lap.currentIndexChanged.connect(self._pick_lap)
        self.focus.clicked.connect(self._zoom)
        self.restore.clicked.connect(self._restore)

    def clear_log(self):
        self.log = self.segment = None
        self._shown = (0.0, 0.0)
        self.setEnabled(False)
        self.run.setEnabled(False)
        self.restore.setToolTip('')
        self.lap.clear()
        self.readout.clear()
        self.summary.clear()
        for plot in self.plots:
            plot.set_curves([])
            plot.set_cursor(None)
            plot.interval = None

    def set_log(self, log, start, length, origin):
        self.log = log
        self.bounds = log.bounds(start, length)
        self.restore.setEnabled(origin is not None)
        with QSignalBlocker(self.lap):
            self.lap.clear()
            self.lap.addItem('Whole log', (0, len(log.clock)))
            laps = log.data.get('lap_number')
            if laps is not None:
                limits = np.flatnonzero(np.diff(laps) != 0) + 1
                for lo, hi in zip(np.r_[0, limits], np.r_[limits, len(laps)]):
                    if hi - lo < 2 or not np.isfinite(laps[lo]):
                        continue
                    self.lap.addItem(f'Lap {laps[lo]:g}', (int(lo), int(hi)))
        if origin is None:
            self.restore.setToolTip('The selection belongs to another CSV.')
            self._set_times(0, 0)
            self._preview()
        else:
            self.restore.setToolTip(
                f'{origin}: {start:.6f} s + {length:.6f} s.\n'
                f'CAN time: {self.bounds[0]:.6f} s + {self.bounds[1]:.6f} s.\n'
                'Only the time bounds are interpolated. A 60 s selection '
                'stays within the 60 s limit after clock conversion.')
            self._restore()

    def _pick_lap(self, index):
        if self.log is None or index < 0:
            return
        if index:
            first, last = self._lap_bounds()
            self._set_times(first, last - first)
        self._preview()

    def _lap_bounds(self):
        if self.log is None:
            return 0.0, 0.0
        lo, hi = self.lap.currentData()
        clock = self.log.clock
        return clock[lo] / 1e6, clock[hi - 1] / 1e6

    def _restore(self):
        start, length = self.bounds
        self._set_times(start, length)
        self._zoom()

    def _zoom(self):
        if self.log is None:
            return
        start = self.start.value()
        end = start + self.length.value()
        for i in range(1, self.lap.count()):
            lo, hi = self.lap.itemData(i)
            if (self.log.clock[lo] <= round(start * 1e6)
                    and round(end * 1e6) <= self.log.clock[hi - 1]):
                with QSignalBlocker(self.lap):
                    self.lap.setCurrentIndex(i)
                break
        else:
            with QSignalBlocker(self.lap):
                self.lap.setCurrentIndex(0)
        margin = max(0.5, self.length.value() / 5)
        self._preview(bounds=(start - margin, end + margin))

    def _preview(self, bounds=None):
        if self.log is None:
            return
        clock, data = self.log.clock, self.log.data
        lo, hi = self.lap.currentData()
        if bounds is not None:
            times = np.array(bounds, dtype='float64') * 1e6
            start, end = clock.searchsorted(times)
            start, end = max(start, lo), min(end, hi)
            if end - start >= 2:
                lo, hi = start, end
        selected = slice(lo, hi)
        times = clock[selected] / 1e6
        angle = calibrated.HAND_ZERO_DEG - data['steering_angle'][selected]
        self.hand.set_curves([
            ('Handwheel', times, angle, _plots.CURRENT_COLOR, False)])
        self.pedals.set_curves([
            ('Accelerator', times, data['accelerator_pos'][selected].copy(),
             (0, 119, 105), False),
            ('Brake', times, data['brake_pos'][selected].copy(),
             _plots.PREVIOUS_COLOR, True)])
        self._shown = times[0], times[-1]
        self._inspect(self.start.value())

    def _inspect(self, seconds):
        if self.log is None:
            return
        clock, data = self.log.clock, self.log.data
        seconds = np.clip(seconds, *self._shown)
        i = max(0, clock.searchsorted(round(seconds * 1e6), 'right') - 1)
        t = clock[i] / 1e6
        for plot in self.plots:
            plot.set_cursor(t)
        self.readout.setText(
            f"CAN at {t:.6f} s   |   {data['speed'][i] * 3.6:.1f} km/h   |   "
            f"Gear signal {data['gear'][i]:.2f}   |   "
            f"Clutch pedal {data['clutch_pos'][i]:.1f}%")

    def _select(self, start, end):
        if self.log is not None:
            first, last = self._shown
            start = round(min(max(start, first), last), 6)
            end = round(min(max(end, first), last), 6)
            self._set_times(start, round(end - start, 6))
            self._inspect(start)

    def _manual(self):
        self._edited()
        start = self.start.value()
        if (start < self._shown[0]
                or round(start + self.length.value(), 6) > self._shown[1]):
            self._zoom()
        else:
            self._inspect(start)

    def _set_times(self, start, length):
        with QSignalBlocker(self.start), QSignalBlocker(self.length):
            self.start.setValue(start)
            self.length.setValue(length)
        self._edited()

    def _edited(self):
        if self.log is None:
            return
        self.changed.emit()
        start, length = self.start.value(), self.length.value()
        first, last = self._lap_bounds()
        if self.lap.currentIndex() and (
                start < first or round(start + length, 6) > last):
            self.lap.setCurrentIndex(0)
        for plot in self.plots:
            plot.interval = start, start + length
            plot.update()
        self.segment = None
        self.run.setEnabled(False)
        try:
            segment = logdriver.select(self.log, start, length)
        except (ValueError, OSError, RuntimeError) as exc:
            self.summary.setText(f'Cannot run: {exc}')
            return
        self.segment = segment
        self.run.setEnabled(True)
        tail = round((length - segment.duration) * 1e6)
        omitted = f' Last {tail / 1000:g} ms omitted.' if tail else ''
        self.summary.setText(
            f'<b>{segment.duration:.3f} s on the 6 ms grid</b>  |  '
            f'Pre-roll {segment.preroll:.3f} s  |  '
            f'Launch {3.6 * segment.speed:.1f} km/h, {segment.rpm:.0f} rpm. '
            f'Oldest control {segment.max_age_us / 1000:g} ms, '
            f'gear {segment.gear_age_us / 1000:g} ms.{omitted}')


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
