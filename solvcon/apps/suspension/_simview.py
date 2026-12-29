# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Read-only playback of a local simulation, separate from the log model."""

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QScrollArea, QVBoxLayout)

from ...pilot import visual
from . import _channels
from . import _timeline
from . import _window


def _four(prefix):
    return tuple(f'{prefix}_{wheel.lower()}' for wheel in _channels.WHEELS)


_PRESETS = {
    "Suspension": (("Normal load", _four('load')),
                   ("Travel (+ bump)", _four('travel')),
                   ("Friction used", _four('use'))),
    "Tire forces": (("Longitudinal force", _four('fx')),
                    ("Lateral force", _four('fy')),
                    ("Aligning torque", _four('mz'))),
    "Contact": (("Wheel speed", _four('omega')),
                ("Longitudinal slip speed", _four('sx')),
                ("Lateral slip speed", _four('sy'))),
    "Tire states": (("Longitudinal state", _four('slipx')),
                    ("Lateral state", _four('slipy')),
                    ("Friction used", _four('use'))),
    "Driver": (("Pedals and clutch", ('throttle', 'pedal', 'clutch')),
               ("Steering wheel", ('steering_wheel',)),
               ("Steering reaction", ('steering_torque',))),
    "Powertrain": (("Engine speed", ('rpm',)),
                   ("Drive torque", _four('drive')),
                   ("Brake torque", _four('brake'))),
    "Handling": (("Roll and pitch change", ('roll', 'pitch')),
                 ("Yaw rate", ('yaw_rate',)),
                 ("Acceleration", ('ax', 'ay'))),
}
_THERMAL_PRESETS = {
    "Tire thermal": (("Tread temperature", _four('tread_c')),
                     ("Carcass temperature", _four('carcass_c')),
                     ("Tire gauge pressure", _four('tire_kpa'))),
    "Gas, wear and grip": (("Gas temperature", _four('gas_c')),
                           ("Tire wear", _four('tire_wear')),
                           ("Grip factor", _four('grip_factor'))),
}
_PRECISION = {'gas_c': 4, 'carcass_c': 3, 'tire_kpa': 4,
              'tire_wear': 5, 'grip_factor': 5}
_POSE = ('rpy', 'position', 'centers', 'heading', 'travel', 'fz')
_ROWS = (("Fx [kN]", 'fx', 0.001), ("Fy [kN]", 'fy', 0.001),
         ("Wheel [rad/s]", 'omega', 1.0), ("Use [%]", 'utilization', 100.0))


class SimulationWindow(QDialog):
    """Keep plots, wheel readings and the body pose on a single sample."""

    def __init__(self, result, name, parent=None, *, embedded=False,
                 can_start_us=None):
        super().__init__(parent, Qt.Widget if embedded else Qt.Dialog)
        if embedded:
            self.setWindowFlags(Qt.Widget)
        if not embedded:
            self.setAttribute(Qt.WA_DeleteOnClose)
        self.embedded = embedded
        self.setWindowTitle(f"TrackLab | {name}")
        self.setStyleSheet(visual.WORKSPACE_STYLE)
        self.result = result
        self._can_start_us = can_start_us
        self.timeline = _timeline.Timeline(result['time'])
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.finished.connect(lambda _: self.timer.stop())
        handlers = dict(animate=self._play, frame=self._frame, rate=self._rate,
                        seek=self._seek, interval=self._interval)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        title = ("<b>MX-5 simulation</b> | Lihpao | 3 ms"
                 if can_start_us is not None
                 else "<b>TrackLab</b> | Synthetic chassis | 3 ms")
        row.addWidget(QLabel(title))
        self.summary = QLabel()
        self.summary.setAlignment(Qt.AlignCenter)
        row.addWidget(self.summary, 1)
        row.addWidget(QLabel("Plots"))
        self.preset = QComboBox()
        self.preset.addItems(list(_PRESETS))
        if 'tread_c' in result:
            self.preset.addItems(list(_THERMAL_PRESETS))
        self.preset.setToolTip("Replace the current plots with a preset")
        self.preset.textActivated.connect(self._set_plots)
        row.addWidget(self.preset)
        layout.addLayout(row)
        body = QHBoxLayout()
        left = QVBoxLayout()
        self.chassis = visual.ChassisView(_channels.WHEELS)
        if embedded:
            self.chassis.scene.setMinimumHeight(150)
        left.addWidget(self.chassis, 1)
        readouts = self._readouts()
        if embedded:
            self.readout_scroll = QScrollArea()
            self.readout_scroll.setWidgetResizable(True)
            self.readout_scroll.setWidget(readouts)
            self.readout_scroll.setMinimumHeight(60)
            left.addWidget(self.readout_scroll)
        else:
            left.addWidget(readouts)
        body.addLayout(left, 2)
        self.plots = _window.ReplayPlots(handlers, chosen_title="Simulation")
        self.plots.show_channels(_channels.replay_channels(result))
        self._set_plots(self.preset.currentText())
        body.addWidget(self.plots, 3)
        layout.addLayout(body, 1)
        self.bar = _window.TimelineBar(handlers)
        self.bar.label.setToolTip(
            "Times on the plots and slider are relative to the first sample.")
        layout.addWidget(self.bar)
        self.bar.set_count(self.timeline.count)
        self._shortcuts = [
            QShortcut(QKeySequence(key), self, func) for key, func in (
                (Qt.Key_Space, self.bar.play.toggle),
                (Qt.Key_Left, lambda: self._frame(self.timeline.index - 1)),
                (Qt.Key_Right, lambda: self._frame(self.timeline.index + 1)),
            )
        ]
        for shortcut in self._shortcuts:
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._show_sample()
        self.resize(1200, 720)

    def _readouts(self):
        box = QFrame()
        box.setFrameShape(QFrame.StyledPanel)
        grid = QGridLayout(box)
        self.readings = {}
        for col, name in enumerate(_channels.WHEELS, 1):
            grid.addWidget(QLabel(name), 0, col, Qt.AlignRight)
        self._rows = list(_ROWS)
        if 'tread_c' in self.result:
            self._rows.extend((
                ("Tread [deg C]", 'tread_c', 1.0),
                ("Carcass [deg C]", 'carcass_c', 1.0),
                ("Gas [deg C]", 'gas_c', 1.0),
                ("Tire gauge [kPa]", 'tire_kpa', 1.0),
                ("Wear [%]", 'tire_wear', 100.0),
                ("Grip factor [1]", 'grip_factor', 1.0),
            ))
        for row, (name, key, _) in enumerate(self._rows, 1):
            grid.addWidget(QLabel(name), row, 0)
            self.readings[key] = []
            for col in range(1, 5):
                label = QLabel()
                label.setAlignment(Qt.AlignRight)
                label.setMinimumWidth(label.fontMetrics().horizontalAdvance(
                    "-000.00"))
                self.readings[key].append(label)
                grid.addWidget(label, row, col)
        box.setToolTip(
            "Use = tire force magnitude / available friction. "
            "Airborne wheels have no contact. Tire states are normalized "
            "elastic deflections; slip speeds are in m/s.")
        return box

    def _set_plots(self, name):
        panels = self.plots.panels
        choices = _PRESETS.get(name) or _THERMAL_PRESETS[name]
        while len(panels) > len(choices):
            self.plots.remove(panels[-1])
        for index, (title, keys) in enumerate(choices):
            if index < len(panels):
                panels[index].set_keys(keys, title)
            else:
                self.plots.add(keys, title)

    def _show_sample(self):
        out = self.result
        index = self.timeline.index
        seconds = self.timeline.times[index]
        self.bar.set_index(index)
        if self._can_start_us is None:
            self.bar.label.setText(
                f"{seconds:.3f} / {self.timeline.times[-1]:.3f} s   "
                f"{index + 1} of {self.timeline.count}   "
                f"Start {out['start_s']:.3f} s")
        else:
            self.bar.label.setText(
                self.timeline.sample_label(self._can_start_us))
        self.plots.show_time(seconds)
        self.chassis.set_snapshot({key: out[key][index] for key in _POSE})
        self.summary.setText(
            f"{out['vehicle_speed'][index] * 3.6:.1f} km/h   |   "
            f"{out['rpm'][index]:.0f} rpm   |   "
            f"Gear {out['gear'][index]:g}   |   "
            f"Handwheel {out['steer'][index] * _channels.DEG:+.1f} deg")
        for _, key, factor in self._rows:
            for column, label in enumerate(self.readings[key]):
                value = out[key][index, column] * factor
                if key == 'utilization' and out['fz'][index, column] <= 0.0:
                    label.setText("Lift")
                else:
                    label.setText(f"{value:.{_PRECISION.get(key, 2)}f}")

    def _frame(self, index):
        self.timeline.seek_index(index)
        self._last_tick = time.monotonic()
        self._show_sample()

    def _seek(self, seconds):
        self._frame(self.timeline.nearest(seconds))

    def _interval(self, interval):
        clock = self.timeline
        if interval is None:
            clock.clear_interval()
        else:
            clock.set_interval(*interval)
        self.bar.set_range(clock.first, clock.last, clock.index)
        self.bar.full.setEnabled(not clock.whole())
        self.plots.show_interval(None if clock.whole() else clock.interval())
        self._last_tick = time.monotonic()
        self._show_sample()

    def _rate(self, rate):
        if self.timer.isActive():
            self._tick()
        self.timeline.rate = float(rate)

    def _play(self, on):
        if on:
            self._last_tick = time.monotonic()
            self.timer.start(16)
        else:
            self.timer.stop()

    def hideEvent(self, event):
        self.bar.play.setChecked(False)
        self.timer.stop()
        super().hideEvent(event)

    def reject(self):
        if self.embedded:
            self.bar.play.setChecked(False)
        else:
            super().reject()

    def _tick(self):
        now = time.monotonic()
        self.timeline.advance(now - self._last_tick)
        self._last_tick = now
        self._show_sample()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
