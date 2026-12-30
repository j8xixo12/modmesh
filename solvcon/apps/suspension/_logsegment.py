# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Pick a RaceChrono interval and preview the shared CAN clock."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from tracklab import calibrated, logdriver

from . import _logmap, _plots, _window
from ._logsetup import SuspensionRates


class _SelectionPlot(_plots.ReplayPlot):
    """Plain or Shift drag selects; a click still inspects the log."""

    def __init__(self, *args):
        super().__init__(*args)
        self._press = None
        self._fixed = None
        self._drag = None
        self.setToolTip('Drag to select, or drag an end to adjust. '
                        'Click: inspect. Ctrl+drag: pan. Wheel: zoom.')

    def mousePressEvent(self, event):
        if not self._on_curves(event) \
                or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return super().mousePressEvent(event)
        self._press = event.position()
        self._fixed = None
        if (self.interval is not None
                and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            rect = self._lineplot_rect()
            mapper = self._mapper(rect)
            distance, i = min(
                (abs(mapper(t, self.limits().ymin).x() - self._press.x()), i)
                for i, t in enumerate(self.interval))
            if distance <= 6:
                self._fixed = self.interval[1 - i]
        event.accept()

    def mouseMoveEvent(self, event):
        if self._press is None:
            return super().mouseMoveEvent(event)
        if abs(event.position().x() - self._press.x()) >= 4:
            self._drag = self._drag_bounds(event.position())
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._press is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        if abs(event.position().x() - self._press.x()) < 4:
            self.seeked.emit(self._to_data(event.position())[0])
        else:
            self.selected.emit(*self._drag_bounds(event.position()))
        self._press = self._fixed = self._drag = None
        self.update()
        event.accept()

    def _drag_bounds(self, position):
        start = (self._to_data(self._press)[0] if self._fixed is None
                 else self._fixed)
        end = self._to_data(position)[0]
        return tuple(sorted((start, end)))

    def paintEvent(self, event):
        super().paintEvent(event)
        limits = self.limits()
        interval = self._drag or self.interval
        if limits is None or interval is None:
            return
        rect = self._lineplot_rect()
        mapper = self._mapper(rect)
        painter = QPainter(self)
        painter.setClipRect(rect)
        painter.setPen(QPen(self.palette().highlight().color(), 2))
        painter.setBrush(self.palette().base())
        ends = [mapper(t, limits.ymin).x() for t in interval]
        if self._drag is not None:
            ink = self.palette().highlight().color()
            ink.setAlpha(55)
            painter.fillRect(QRectF(ends[0], rect.top(), ends[1] - ends[0],
                                    rect.height()), ink)
        for x in ends:
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawEllipse(QPointF(x, rect.top() + 7), 4, 4)


class SegmentPage(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.log = None
        self.segment = None
        self.bounds = (0.0, 0.0)
        self._shown = (0.0, 0.0)
        self.gps = _logmap.LogMap()
        self.gps.selected.connect(self._select_gps)
        self.gps.inspected.connect(self._inspect)
        self.gps.shown_time.connect(self._show_result_time)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(4)
        self.controls = QWidget()
        controls = QHBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.lap = QComboBox()
        self.lap.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.lap.setToolTip(
            'Choose a lap to select on GPS. Drag on a CAN plot to select. '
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
        layout.addWidget(self.controls)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        body = QHBoxLayout()
        charts = QVBoxLayout()
        charts.addWidget(QLabel(
            '<b>Drag</b> to select up to 60 s; drag either end to adjust. '
            'Click to inspect. '
            'Scroll to zoom, Ctrl+drag to pan.'))
        self.hand = _SelectionPlot(
            'Handwheel  |  left positive', 'CAN time [s]', 'deg')
        self.pedals = _SelectionPlot(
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
        self.setup_column = side
        self.suspension = SuspensionRates()
        self.suspension.changed.connect(self.gps.clear_results)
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
        self.gps.clear_log()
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
        self.gps.clear_results()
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
        self._show_gps()
        self._inspect(self.start.value())

    def _show_gps(self):
        bounds = self.lap.currentData()
        choose_lap = (self.lap.count() > 1 and not self.lap.currentIndex()
                      and (self.lap.count() > 2
                           or bounds != self.lap.itemData(1)))
        self.gps.set_lap(self.log, bounds, choose_lap=choose_lap)
        start = round(self.start.value() * 1e6)
        end = start + round(self.length.value() * 1e6)
        preroll = 0 if self.segment is None else self.segment.preroll
        self.gps.set_selection(start, end, start - round(preroll * 1e6))

    def _inspect(self, seconds):
        self._show_time(seconds, result=False)

    def _show_result_time(self, seconds):
        self._show_time(seconds, result=True)

    def _show_time(self, seconds, *, result):
        if self.log is None:
            return
        clock, data = self.log.clock, self.log.data
        if not result:
            seconds = np.clip(seconds, *self._shown)
        i = max(0, clock.searchsorted(round(seconds * 1e6), 'right') - 1)
        t = clock[i] / 1e6
        for plot in self.plots:
            plot.set_cursor(seconds if result else t)
        self.readout.setText(
            f"CAN at {t:.6f} s   |   {data['speed'][i] * 3.6:.1f} km/h   |   "
            f"Gear signal {data['gear'][i]:.2f}   |   "
            f"Clutch pedal {data['clutch_pos'][i]:.1f}%")
        if not result:
            self.gps.inspect_time(round(seconds * 1e6))

    def _select(self, start, end, bounds=None):
        if self.log is not None:
            first, last = self._shown if bounds is None else bounds
            start, end = np.around(np.clip([start, end], first, last), 6)
            if (start, round(end - start, 6)) == (
                    self.start.value(), self.length.value()):
                return
            self._set_times(start, round(end - start, 6))
            if start < self._shown[0] or end > self._shown[1]:
                margin = max(0.5, self.length.value() / 5)
                self._preview(bounds=(start - margin, end + margin))
            else:
                self._inspect(start)

    def _select_gps(self, start, end):
        self._select(start, end, self._lap_bounds())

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
        self.gps.clear_results()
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
            self._show_gps()
            return
        self.segment = segment
        self._show_gps()
        self.run.setEnabled(True)
        tail = round((length - segment.duration) * 1e6)
        omitted = f' Last {tail / 1000:g} ms omitted.' if tail else ''
        self.summary.setText(
            f'<b>{segment.duration:.3f} s on the 6 ms grid</b>  |  '
            f'Pre-roll {segment.preroll:.3f} s  |  '
            f'Estimated {(segment.duration + segment.preroll) * 8.5:.1f} s '
            f'(historical)  |  '
            f'{len(segment.controls)} control releases per setup  |  '
            f'Launch {3.6 * segment.speed:.1f} km/h, {segment.rpm:.0f} rpm. '
            f'Oldest control {segment.max_age_us / 1000:g} ms, '
            f'gear {segment.gear_age_us / 1000:g} ms.{omitted}')


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
