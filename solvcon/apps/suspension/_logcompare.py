# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Embedded open-loop comparison of two replays of the same segment."""

import numpy as np
from PySide6.QtCore import QElapsedTimer, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider,
    QVBoxLayout, QWidget,
)

from ._channelplot import PLOT_HEIGHT_MIN
from ._channels import Channel, DEG, GRAVITY, replay_channels
from ._logchannels import ChannelManager, WheelPanel, statistics
from ._pathplot import PathPlot
from ._plots import PREVIOUS_COLOR, ReplayPlot, display_color
from ._timeline import Timeline


_A_COLOR = (28, 104, 190)
_B_COLOR = PREVIOUS_COLOR
_LOG_COLOR = (104, 111, 123)
_DELTA_COLOR = (124, 74, 164)
_MEASURED_KEYS = ('speed', 'rpm', 'yaw_rate', 'specific_x', 'specific_y',
                  'steering_wheel', 'throttle', 'pedal', 'clutch', 'gear')
_WHEEL_STATS = ('wheel_mean', 'wheel_min', 'wheel_max')
_OVERVIEW = ('speed', 'yaw_rate', 'roll', 'pitch', 'heave', 'yaw',
             'roll_rate', 'pitch_rate', 'specific_x', 'specific_y', 'ax',
             'ay', 'path_x', 'path_y', *_WHEEL_STATS)


def _format_separation(distance):
    if 0 < distance < 0.01:
        return f"{distance * 1000:.3g} mm"
    return f"{distance:.3f} m"


def _compare_channels(result, path, initial_yaw):
    channels = replay_channels(dict(result, roll0=0.0, pitch0=0.0))
    if 'capacity' in result and 'fz' in result:
        for column, wheel in enumerate(('fl', 'fr', 'rl', 'rr')):
            key = f'use_{wheel}'
            if key in channels:
                valid = ((result['capacity'][:, column] > 0)
                         & (result['fz'][:, column] > 50))
                channels[key] = channels[key]._replace(
                    values=np.where(valid, channels[key].values, np.nan))
    channels['speed'] = channels['speed']._replace(
        label="forward speed [km/h]")
    roll = result['roll']
    pitch = result['pitch']
    # Anchor both traces to A's starting heading before unwrapping.
    yaw = np.unwrap(np.r_[initial_yaw, result['rpy'][:, 2]])[1:]
    channels['yaw'] = Channel(
        'yaw', "Body", "unwrapped yaw [deg]", "deg", result['time'],
        yaw * DEG, False)
    channels['heave'] = Channel(
        'heave', "Body", "heave from A start [mm]", "mm", result['time'],
        path[:, 2] * 1000, False)
    for key, label, values in (
        ('specific_x', "forward specific force [g]",
         (result['ax'] - 9.81 * np.sin(pitch)) / GRAVITY),
        ('specific_y', "left specific force [g]",
         (result['ay'] + 9.81 * np.sin(roll) * np.cos(pitch)) / GRAVITY),
    ):
        channels[key] = Channel(
            key, "Specific force", label, "g", result['time'], values, False)
    for key, stat in zip(_WHEEL_STATS, ("Mean", "Min", "Max")):
        if key in result:
            channels[key] = Channel(
                key, "Wheel speed (nominal rolling radius for model)",
                f"{stat} of four wheels [km/h]", "km/h", result['time'],
                np.asarray(result[key], dtype='float64'), False)
    for key, axis, values in zip(('path_x', 'path_y'), ('x', 'y'),
                                 path[:, :2].T):
        channels[key] = Channel(
            key, "Chassis position", f"{axis} from A origin [m]", "m",
            result['time'], values, False)
    return channels


class _SegmentPlot(ReplayPlot):
    pass


class _PeakButton(QPushButton):
    def __init__(self, title, jump):
        super().__init__(title)
        self.clicked.connect(lambda: jump(self.index))
        self.clear()

    def clear(self):
        self.index = 0
        self.setEnabled(False)
        self.setToolTip("")

    def set_series(self, time, values, unit):
        finite = np.isfinite(values)
        if not finite.any():
            self.clear()
            return
        self.index = int(np.argmax(np.where(finite, np.abs(values), -1)))
        value = values[self.index]
        self.setEnabled(bool(value))
        self.setToolTip(
            f"Fit plots and jump to {time[self.index]:.3f} s "
            f"({value:.4g} {unit}). First maximum over the segment."
            if value else "A and B match throughout the segment.")


class _ChannelPanel(QFrame):
    def __init__(self, seek, jump, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._channels = {}
        self._measured = {}
        self._values = ()
        self._choice = None
        self._interval = None
        self.layers = {'Log': True, 'A': True, 'B': True}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(2)
        controls = QHBoxLayout()
        self.channel = QComboBox()
        self.channel.setAccessibleName("Comparison channel")
        self.channel.currentIndexChanged.connect(self._plot_channel)
        self.delta = QCheckBox("Plot B-A")
        self.delta.toggled.connect(self._plot_channel)
        self.reset_interval = QPushButton("Full range")
        self.reset_interval.clicked.connect(self._reset_interval)
        controls.addWidget(self.channel, 1)
        controls.addWidget(self.delta)
        controls.addWidget(self.reset_interval)
        layout.addLayout(controls)
        self.plot = _SegmentPlot("", "Segment time [s]", "")
        self.plot.setMinimumHeight(PLOT_HEIGHT_MIN)
        self.plot.setToolTip("Click or drag to scrub. Shift+drag selects "
                             "statistics. Ctrl+drag to pan. "
                             "Scroll to zoom; double-click to fit.")
        self.plot.seeked.connect(seek)
        self.plot.selected.connect(self._select_interval)
        layout.addWidget(self.plot, 1)
        self.readout = QLabel()
        self.peak = _PeakButton("Go to max |B-A|", jump)
        bottom = QHBoxLayout()
        bottom.addWidget(self.readout, 1)
        bottom.addWidget(self.peak)
        layout.addLayout(bottom)
        self.stats = QLabel()
        self.stats.setToolTip("Shift+drag a plot to select a statistics "
                              "range.")
        self.stats.hide()

    def set_channels(self, channels, measured, preferred):
        self._channels = channels
        self._measured = measured
        self._interval = None
        self.plot.interval = None
        with QSignalBlocker(self.channel):
            self.channel.clear()
            for key, (a, _) in channels.items():
                self.channel.addItem(f"{a.group}: {a.label}", key)
            if channels:
                choice = (self._choice if self._choice in channels
                          else preferred)
                self.channel.setCurrentIndex(self.channel.findData(choice))
        self.channel.setEnabled(bool(channels))
        self.delta.setEnabled(bool(channels))
        self.plot.selection_enabled = bool(channels)
        self.plot.set_cursor(None)
        self._plot_channel()

    def _plot_channel(self):
        key = self.channel.currentData()
        if key is None:
            self._values = ()
            self.plot.set_ylabel("")
            self.plot.set_curves([])
            self.readout.setText("No channel selected")
            self.stats.clear()
            self.peak.clear()
            return

        self._choice = key
        a, b = self._channels[key]
        difference = b.values - a.values
        self.peak.set_series(a.time, difference, a.unit)
        if self.peak.isEnabled() and 'path_x' in self._channels:
            i = self.peak.index
            x, y = (self._channels[k] for k in ('path_x', 'path_y'))
            position = '; '.join(
                f'{name} ({cx.values[i]:.3f}, {cy.values[i]:.3f}) m'
                for name, cx, cy in zip('AB', x, y))
            self.peak.setToolTip(self.peak.toolTip() + ' ' + position)
        self._values = (a.values, b.values, difference)
        log = self._measured.get(key)
        if log is not None:
            self._values += (log,)
        if self.delta.isChecked():
            curves = [("B-A", a.time, difference, _DELTA_COLOR, False)]
        else:
            curves = []
            if self.layers['A']:
                curves.append(("A", a.time, a.values, _A_COLOR, False))
            if self.layers['B']:
                curves.append(("B", a.time, b.values, _B_COLOR, True))
            if log is not None and self.layers['Log']:
                curves.insert(0, ("Log", a.time, log, _LOG_COLOR, False))
        mask = np.ones(len(a.time), dtype='bool')
        if self._interval is not None:
            mask = ((a.time >= self._interval[0]) &
                    (a.time <= self._interval[1]))
        stats = statistics(a.time[mask], a.values[mask], b.values[mask])
        if stats is None:
            self.stats.setText("Statistics: no valid paired samples")
        else:
            parts = []
            for label, values in (('A', stats['a']), ('B', stats['b']),
                                  ('B-A', stats['difference'])):
                parts.append(
                    f"{label}: min {values['min']:.4g}, "
                    f"max {values['max']:.4g}, mean {values['mean']:.4g}, "
                    f"RMS {values['rms']:.4g}, "
                    f"peak-to-peak {values['peak_to_peak']:.4g}")
            parts.append(f"max |B-A| {stats['max_abs_difference']:.4g} "
                         f"at {stats['time']:.3f} s; RMS(B)-RMS(A) "
                         f"{stats['rms_difference']:.4g}")
            scope = "Selection" if self._interval else "Full range"
            self.stats.setText(
                f"{scope}: max |B-A| {stats['max_abs_difference']:.4g} "
                f"at {stats['time']:.3f} s")
            self.stats.setToolTip(" | ".join(parts))
            self.readout.setToolTip(self.stats.text() + ": " +
                                    self.stats.toolTip())
        self.plot.set_ylabel(a.unit)
        self.plot.set_curves(curves)
        if self.plot.cursor is not None:
            self.set_sample(int(a.time.searchsorted(self.plot.cursor)))

    def _select_interval(self, start, end):
        self._interval = (start, end)
        self.plot.interval = self._interval
        self.plot.update()
        self._plot_channel()

    def _reset_interval(self):
        self._interval = None
        self.plot.interval = None
        self.plot.update()
        self._plot_channel()

    def set_sample(self, index):
        a, _ = self._channels[self.channel.currentData()]
        self.plot.set_cursor(float(a.time[index]))
        labels = ("A", "B", "B-A", "Log")
        values = "   |   ".join(
            f"{label} --" if not np.isfinite(series[index])
            else f"{label} {series[index]:+.4g}" if label == "B-A"
            else f"{label} {series[index]:.4g}"
            for label, series in zip(labels, self._values))
        self.readout.setText(f"{values}  [{a.unit}]")


class CompareView(QWidget):
    """Compare verified model results on the common segment clock."""

    sample_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timeline = Timeline()
        self._clock = QElapsedTimer()
        self._timer = QTimer(self, interval=16)
        self._timer.timeout.connect(self._tick)
        self._a = None
        self._start_us = None
        self._distance = None
        self._distance_end = ""
        self.channel_manager = ChannelManager(self)
        self.channel_manager.hide()
        self.channel_manager.add_requested.connect(self._add_channels)
        self.channel_manager.layers_changed.connect(self._set_layers)
        self.wheel_panel = WheelPanel(self)
        self.wheel_panel.hide()
        self._all_channels = {}
        self._measured = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(3)
        title = QHBoxLayout()
        self._legend = QLabel()
        self._legend.setWordWrap(True)
        title.addWidget(self._legend, 1)
        for label, widget in (("Channels", self.channel_manager),
                              ("Wheels", self.wheel_panel)):
            button = QPushButton(label)
            button.setCheckable(True)
            button.toggled.connect(widget.setVisible)
            title.addWidget(button)
            if widget is self.wheel_panel:
                self.wheels_button = button
        self.inspect_a = QPushButton("Inspect A wheels")
        self.inspect_b = QPushButton("Inspect B wheels")
        for button in (self.inspect_a, self.inspect_b):
            button.clicked.connect(self.stop)
            title.addWidget(button)
        layout.addLayout(title)

        body = QHBoxLayout()
        path_column = QVBoxLayout()
        self.path = PathPlot()
        self.path.seek.connect(self.set_index)
        path_column.addWidget(self.path, 1)
        self.peaks = QLabel()
        self.peaks.setWordWrap(True)
        self.peaks.setToolTip(
            "Largest absolute angle for each car over the selected segment. "
            "The peaks can occur at different times.")
        self.body_motion = QPushButton("Roll / pitch")
        self.body_motion.setToolTip(
            "Show A and B together at the current time on both plots.")
        self.body_motion.clicked.connect(self._show_body_motion)
        motion = QHBoxLayout()
        motion.addWidget(self.peaks, 1)
        motion.addWidget(self.body_motion)
        path_column.addLayout(motion)
        self.distance = QLabel()
        self.distance.setWordWrap(True)
        self.distance.setToolTip(
            "Horizontal distance between the cars at the same time.")
        self.max_gap = _PeakButton("Go to max gap", self._jump)
        separation = QHBoxLayout()
        separation.addWidget(self.distance, 1)
        separation.addWidget(self.max_gap)
        path_column.addLayout(separation)
        body.addLayout(path_column, 4)
        plots = QVBoxLayout()
        self._plots_layout = plots
        plots.setSpacing(4)
        self.panels = tuple(_ChannelPanel(self._seek_time, self._jump)
                            for _ in range(2))
        for panel in self.panels:
            panel.plot.share_time([other.plot for other in self.panels])
            plots.addWidget(panel, 1)
        body.addLayout(plots, 5)
        layout.addLayout(body, 1)
        extras = QHBoxLayout()
        self.extras = extras
        extras.addWidget(self.channel_manager)
        extras.addWidget(self.wheel_panel)
        layout.addLayout(extras)

        self.inputs = QLabel()
        self.inputs.setWordWrap(True)
        layout.addWidget(self.inputs)
        timeline = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Comparison sample")
        self.slider.valueChanged.connect(self.set_index)
        self._time_label = QLabel()
        timeline.addWidget(self.play)
        timeline.addWidget(self.slider, 1)
        timeline.addWidget(self._time_label)
        layout.addLayout(timeline)
        self.clear()

    @property
    def index(self):
        """The visible sample index (zero with no results)."""
        return self._timeline.index

    def set_results(self, a, b, gps=None, measured=None, *, start_us=None):
        """Load aligned model results and optional visual log overlays.

        Model positions are in metres. GPS is already in the comparison
        frame at A's origin; measured channels use display units.
        Optional wheel_mean, wheel_min and wheel_max are already in km/h.
        ``start_us`` is the selected CAN time, excluding the pre-roll.
        """
        origin = a['position'][0]
        path_a = a['position'] - origin
        path_b = b['position'] - origin
        distance = np.hypot(*(path_b[:, :2] - path_a[:, :2]).T)
        initial_yaw = a['rpy'][0, 2]
        channels_a = _compare_channels(a, path_a, initial_yaw)
        channels_b = _compare_channels(b, path_b, initial_yaw)
        channels = {key: (one, channels_b[key])
                    for key, one in channels_a.items()
                    if key in channels_b and not one.logged}
        overview = {key: channels[key] for key in _OVERVIEW if key in channels}
        measured_keys = _MEASURED_KEYS + tuple(
            key for key in _WHEEL_STATS if key in channels)
        log = {key: np.asarray(values, dtype='float64') for key, values in
               (measured or {}).items() if key in measured_keys}

        self.path.set_paths(path_a[:, :2], path_b[:, :2], gps)
        self.stop()
        self._a = a
        self._start_us = start_us
        self._distance = distance
        angles = []
        for key in ('roll', 'pitch'):
            left, right = (np.max(np.abs(c.values)) for c in channels[key])
            angles.append(f"{key.title()} {left:.4g} / {right:.4g}")
        self.peaks.setText("Absolute peaks (A / B) [deg]<br>"
                           + "  |  ".join(angles))
        self.max_gap.set_series(a['time'], distance, 'm')
        peak = self.max_gap.index
        self._distance_end = (
            f"End {_format_separation(distance[-1])}"
            f"  |  Max {_format_separation(distance[peak])}")
        if distance[peak]:
            self._distance_end += f" at {a['time'][peak]:.3f} s"
            self.max_gap.setToolTip(self.max_gap.toolTip() + (
                f" (A x {path_a[peak, 0]:.3g}, y {path_a[peak, 1]:.3g} m;"
                f" B x {path_b[peak, 0]:.3g}, y {path_b[peak, 1]:.3g} m)"))
        self._timeline.set_times(a['time'])
        self._configure_controls()
        self._populate_panels(overview | channels, log)
        self._all_channels = overview | channels
        self._measured = log
        self.channel_manager.set_channels(self._all_channels, log)
        self.wheel_panel.set_channels(self._all_channels)
        self._show_legend(gps is not None, bool(log))
        self._show_sample()

    def clear(self):
        """Stop playback and remove the comparison and overlays."""
        self.stop()
        self._a = None
        self._start_us = None
        self._distance = None
        self._distance_end = ""
        self.peaks.clear()
        self.max_gap.clear()
        self._timeline.set_times(())
        self.path.clear()
        self._configure_controls()
        self._populate_panels({}, {})
        self._all_channels = {}
        self._measured = {}
        self.channel_manager.set_channels({})
        self.wheel_panel.set_channels({})
        self._show_legend(False, False)
        self.distance.setText("No comparison loaded")
        self.inputs.setText("Issued inputs: --")
        self._time_label.setText("-- s")

    def _configure_controls(self):
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, self._timeline.last)
            self.slider.setValue(0)
        for widget in (self.inspect_a, self.inspect_b, self.body_motion,
                       self.slider, self.play):
            widget.setEnabled(self._timeline.count > 1)

    def _show_body_motion(self):
        self.stop()
        for panel, key in zip(self.panels, ('roll', 'pitch')):
            panel.delta.setChecked(False)
            panel.channel.setCurrentIndex(panel.channel.findData(key))
            panel.plot.reset_view()
        self._show_sample()

    def _populate_panels(self, channels, log):
        for index, panel in enumerate(self.panels):
            preferred = ('speed', 'yaw_rate')[min(index, 1)]
            panel.set_channels(channels, log, preferred)

    def _add_channels(self, keys):
        for key in keys:
            if key not in self._all_channels:
                continue
            panel = _ChannelPanel(self._seek_time, self._jump)
            self.panels += (panel,)
            for other in self.panels:
                other.plot.share_time([item.plot for item in self.panels])
            self._plots_layout.addWidget(panel, 1)
            panel.layers = {name: box.isChecked() for name, box in
                            self.channel_manager.layers.items()}
            panel.set_channels(self._all_channels, self._measured, key)
            panel.set_sample(self.index)

    def _set_layers(self):
        layers = {name: box.isChecked() for name, box in
                  self.channel_manager.layers.items()}
        for panel in self.panels:
            panel.layers = layers
            panel._plot_channel()

    def _show_legend(self, gps, log):
        palette = self.palette()
        items = [("A baseline (solid)", _A_COLOR),
                 ("B modified (dashed)", _B_COLOR)]
        if gps or log:
            source = "GPS path / measured log" if gps and log else (
                "GPS path" if gps else "Measured log")
            items.append((source, _LOG_COLOR))
        items.append(("B-A difference", _DELTA_COLOR))
        legend = " &nbsp;|&nbsp; ".join(
            f'<b style="color:{display_color(color, palette).name()}">'
            f'{name}</b>' for name, color in items)
        self._legend.setText("Open loop &nbsp;|&nbsp; " + legend)

    def set_index(self, i):
        """Pause and scrub to sample ``i``, clamped to the segment."""
        self.stop()
        if self._timeline.count:
            self._timeline.seek_index(i)
            self._show_sample()

    def _seek_time(self, seconds):
        self.set_index(self._timeline.nearest(seconds))

    def _jump(self, index):
        self.set_index(index)
        self.path.fit()
        for panel in self.panels:
            if not panel.plot.model.auto_view:
                panel.plot.reset_view()

    def _show_sample(self):
        a = self._a
        distance = self._distance
        if a is None or distance is None:
            return

        i = self.index
        self.path.set_index(i)
        for panel in self.panels:
            panel.set_sample(i)
        self.wheel_panel.set_sample(i)
        self.sample_changed.emit(i)
        with QSignalBlocker(self.slider):
            self.slider.setValue(i)
        self._time_label.setText(self._timeline.sample_label(self._start_us))
        self.distance.setText(
            f"<b>A-B separation: {_format_separation(distance[i])}</b><br>"
            f"{self._distance_end}")

        steer, throttle, brake, clutch, gear = (
            a[key][i]
            for key in ('steer', 'throttle', 'brake', 'clutch', 'gear')
        )
        if i == 0 and a['time'][i] == 0 and not any(
            (steer, throttle, brake, clutch, gear)
        ):
            self.inputs.setText(
                "Pre-command launch snapshot (no inputs issued)")
        else:
            self.inputs.setText(
                f"A and B inputs (preceding interval): "
                f"Handwheel {steer * DEG:+.1f} deg"
                f"  |  Throttle {throttle:.0%}  |  Brake {brake:.0%}"
                f"  |  Clutch engagement {clutch:.0%}  |  Gear {gear:g}")

    def _play(self, on):
        if not on or not self.isVisible() or not self._timeline.count:
            self.stop()
            return
        if self.index == self._timeline.last:
            self._timeline.seek_index(0)
            self._show_sample()
        self.play.setText("Pause")
        self._play_start = self._timeline.time
        self._clock.start()
        self._timer.start()

    def _tick(self):
        seconds = self._play_start + self._clock.nsecsElapsed() * 1e-9
        index = self.index
        self._timeline.seek(seconds)
        if index != self.index:
            self._show_sample()
        if seconds >= self._timeline.times[-1]:
            self.stop()

    def stop(self):
        """Pause playback at the visible sample."""
        self._timer.stop()
        with QSignalBlocker(self.play):
            self.play.setChecked(False)
        self.play.setText("Play")
        self._timeline.seek_index(self.index)

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
