# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The analysis panel of the suspension app: the vehicle analyses, the
timeline of their 3D frames, and the messages.

Every control reports through a callback the app sets, and every readout is
filled by the app from the session, so the panel holds no result.
"""

import os

import numpy as np
from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPlainTextEdit, QProgressBar,
                               QPushButton,
                               QScrollArea, QSlider, QSpinBox,
                               QTabWidget, QToolButton, QVBoxLayout,
                               QWidget)

from ...pilot import visual
from ...pilot.panel import ElidedLabel

from . import _channelplot
from . import _channels
from . import _panel
from . import _plots
from . import _session
from . import _timeline
from . import _trackview

__all__ = [
    'AnalysisPanel',
    'FIELD_HELP',
    'REPLAY_PAGE',
]

#: The setup fields in words: what the part is and what a change does.
FIELD_HELP = {
    'spring_rate': "coil spring rate at the spring (N/mm).  The wheel rate "
                   "is this times the motion ratio squared.  Stiffer: "
                   "higher ride frequency, less roll and pitch, less "
                   "mechanical grip on bumps.",
    'ride_height': "ride height change (mm, + raises the corner) of a "
                   "full-length adjustable coilover; the geometry moves "
                   "along its K&C curves.",
    'bump_stop_gap': "wheel travel from static to the bump stop (mm).",
    'damper_bump': "damper low-speed bump slope at the shaft (N.s/mm): "
                   "the force per shaft speed below the knee of the "
                   "force-velocity curve; the whole bump side scales "
                   "with it.  Controls body motion in compression.",
    'damper_rebound': "damper low-speed rebound slope at the shaft "
                      "(N.s/mm); the whole rebound side scales with it.  "
                      "Controls the body rising and the wheel drop.",
    'bump_clicks': "bump click of a damper with a measured click map; a "
                   "click is the dyno curve of that damper at that click.",
    'rebound_clicks': "rebound click of a damper with a measured click "
                      "map.",
    'arb_rate': "anti-roll bar torsion rate (N m/deg of bar twist).  "
                "Stiffer: less roll, more load transfer on that axle (the "
                "front: more understeer).",
    'tire_rate': "tire vertical rate (N/mm), set by the pressure.",
}


def _spin(lo, hi, value, suffix, decimals=1, step=1.0):
    spin = QDoubleSpinBox()
    spin.setRange(lo, hi)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    return spin


def _clear_grid(grid):
    """Remove and delete every widget of a grid layout; a removed widget is
    hidden at once (the deletion waits for the event loop)."""
    while grid.count():
        item = grid.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            # Keep the Qt owner until deletion, even if the dock closes first.
            widget.deleteLater()


def _button(text, func):
    button = QPushButton(text)
    button.clicked.connect(lambda: func())
    return button


def scrollable(widget):
    """Put ``widget`` in a scroll area: it scrolls where it is higher
    than its place, and fills its place where it is not."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setWidget(widget)
    return scroll


def framed(widget):
    """``widget`` in a frame: a plot with an edge to tell it from the next
    one."""
    frame = QFrame()
    frame.setFrameShape(QFrame.StyledPanel)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(1, 1, 1, 1)
    layout.addWidget(widget)
    return frame


#: The index of the task page that shows the replay result; the setup page
#: before it shows none.
REPLAY_PAGE = 1


class TimelineBar(QWidget):
    """The time of the 3D frames of the result in sight: Play, the rate, a
    slider over the frames, and the part that plays.  It stays below the
    plots of every task page."""

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setEnabled(False)
        self.play.setToolTip("Play the 3D frames at the speed driven "
                             "(Space).  The arrow keys step a frame.")
        self.play.toggled.connect(self._on_play)
        self._animate = handlers['animate']
        self.rate = QComboBox()
        for rate in _timeline.RATES:
            self.rate.addItem(f"{rate:g}x", rate)
        self.rate.setCurrentIndex(self.rate.findData(1.0))
        self.rate.currentIndexChanged.connect(
            lambda _: handlers['rate'](self.rate.currentData()))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(lambda v: handlers['frame'](v))
        self.label = QLabel("")
        self.label.setMinimumWidth(220)
        self.full = _button("Whole result",
                            lambda: handlers['interval'](None))
        self.full.setToolTip("Play all of the result again, not a part.")
        self.full.setEnabled(False)
        for widget in (self.play, self.rate):
            row.addWidget(widget)
        row.addWidget(self.slider, 1)
        row.addWidget(self.label)
        row.addWidget(self.full)

    def _on_play(self, on):
        self.play.setText("Pause" if on else "Play")
        self._animate(on)

    def set_count(self, count, index=0):
        """Take ``count`` frames and show frame ``index``."""
        self.set_range(0, max(0, count - 1), index)
        self.slider.setEnabled(count > 1)
        self.play.setEnabled(count > 1)
        if count <= 1:
            self.play.setChecked(False)

    def set_range(self, first, last, index):
        """The frames the slider moves over, and the one shown; no frame
        is reported."""
        self.slider.blockSignals(True)
        self.slider.setRange(first, last)
        self.slider.setValue(index)
        self.slider.blockSignals(False)

    def stop(self):
        """Show Play again; no change is reported."""
        self.play.blockSignals(True)
        self.play.setChecked(False)
        self.play.blockSignals(False)
        self.play.setText("Play")

    def set_index(self, index):
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)


class ResultSummary(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.details = QToolButton()
        self.details.setText("Details")
        self.details.setCheckable(True)
        self.details.toggled.connect(lambda _: self._render())
        self._text = ""
        self._short = ""

    def setText(self, text, summary=None):
        self._text = text
        self._short = summary if summary is not None else text.split('. ')[0]
        self.details.setChecked(False)
        self._render()

    def text(self):
        return self._text

    def _render(self):
        self.details.setVisible(self._short != self._text)
        super().setText(self._text if self.details.isChecked()
                        else self._short)


class _CarOutline(QWidget):
    """Plan view with a schematic center of gravity."""

    def sizeHint(self):
        return QSize(96, 168)

    def paintEvent(self, event):
        size = self.sizeHint()
        scale = min(self.width() / size.width(), self.height() / size.height())
        dark = self.palette().window().color().lightness() < 128
        body = QColor("#647e93" if dark else "#aec3d3")
        glass = QColor("#263c50" if dark else "#526c81")
        tires = QColor("#a1abb4" if dark else "#39434d")

        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.translate(self.width() / 2, self.height() / 2)
            painter.scale(scale, scale)
            painter.setPen(Qt.NoPen)
            painter.setBrush(tires)
            for x in (-47, 35):
                for y in (-65, 37):
                    painter.drawRoundedRect(x, y, 12, 28, 4, 4)

            hull = QPainterPath()
            hull.moveTo(0, -83)
            hull.cubicTo(31, -83, 38, -76, 38, -48)
            hull.cubicTo(38, -26, 32, -17, 32, 1)
            hull.cubicTo(32, 22, 39, 31, 39, 50)
            hull.cubicTo(39, 80, 36, 83, 0, 83)
            hull.cubicTo(-36, 83, -39, 80, -39, 50)
            hull.cubicTo(-39, 31, -32, 22, -32, 1)
            hull.cubicTo(-32, -17, -38, -26, -38, -48)
            hull.cubicTo(-38, -76, -31, -83, 0, -83)
            painter.fillPath(hull, body)

            windows = QPainterPath()
            windows.moveTo(-29, -40)
            windows.quadTo(0, -54, 29, -40)
            windows.lineTo(22, -14)
            windows.quadTo(0, -20, -22, -14)
            windows.closeSubpath()
            windows.moveTo(-22, 28)
            windows.quadTo(0, 33, 22, 28)
            windows.lineTo(28, 49)
            windows.quadTo(0, 58, -28, 49)
            painter.fillPath(windows, glass)

            painter.resetTransform()
            painter.setPen(self.palette().windowText().color())
            painter.drawText(self.rect(), Qt.AlignCenter, "CG")


class WheelLoads(QWidget):
    """Wheel loads at the cursor on a common scale for the full run."""

    def __init__(self):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(6, 2, 6, 2)
        grid.setVerticalSpacing(2)
        grid.addWidget(QLabel("FRONT"), 0, 0, 1, 3, Qt.AlignCenter)
        grid.addWidget(QLabel("REAR"), 3, 0, 1, 3, Qt.AlignCenter)
        car = _CarOutline()
        car.setToolTip("Center of gravity (schematic)")
        car.setMinimumWidth(58)
        car.setMaximumSize(car.sizeHint())
        grid.addWidget(car, 1, 1, 2, 1)
        self.labels = {}
        self.bars = {}
        for i, wheel in enumerate(_channels.WHEELS):
            key = 'load_' + wheel.lower()
            color = QColor(*_channelplot.COLORS[key]).name()
            column = QVBoxLayout()
            name = QLabel(f"<b>{wheel}</b>")
            name.setAlignment(Qt.AlignCenter)
            label = self.labels[key] = QLabel("--")
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumWidth(label.fontMetrics().horizontalAdvance(
                "UNLOADED"))
            bar = self.bars[key] = QProgressBar()
            bar.setTextVisible(False)
            bar.setFixedHeight(9)
            bar.setStyleSheet(
                "QProgressBar { border: 0; background: palette(midlight); }"
                "QProgressBar::chunk { background: " + color + "; }")
            column.addStretch()
            column.addWidget(name)
            column.addWidget(label)
            column.addWidget(bar)
            column.addStretch()
            grid.addLayout(column, 1 + i // 2, 2 * (i % 2))
        for col in (0, 2):
            grid.setColumnStretch(col, 1)

    def set_scale(self, channels):
        """Use newtons for the integer range of every bar."""
        peak = max((np.max(c.values, initial=0, where=np.isfinite(c.values))
                    for key, c in channels.items() if key in self.bars),
                   default=0)
        for bar in self.bars.values():
            bar.setMaximum(max(1, round(1000 * peak)))

    def show_load(self, key, value):
        """Distinguish missing data from a wheel off the ground."""
        label = self.labels[key]
        missing = not np.isfinite(value)
        unloaded = not missing and value <= 0
        label.setText("--" if missing else "UNLOADED" if unloaded
                      else f"{value:.2f} kN")
        if unloaded != bool(label.styleSheet()):
            label.setStyleSheet("background: rgba(220, 120, 30, 90);"
                                if unloaded else "")
        self.bars[key].setValue(0 if missing else max(0, round(value * 1000)))


class Telemetry(QFrame):
    """Readouts at the cursor, in the same units as the plots."""

    def __init__(self):
        super().__init__()
        self.setObjectName("telemetry")
        self.wheel_loads = WheelLoads()
        self.setStyleSheet(
            "QFrame#telemetry { background: palette(alternate-base); "
            "border-radius: 4px; }")
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 3, 4, 3)
        self.values = {}
        for key in ('time', 'speed_log', 'roll', 'pitch', 'heave',
                    *('load_' + w.lower() for w in _channels.WHEELS)):
            label = QLabel()
            label.setAlignment(Qt.AlignCenter)
            self.values[key] = label
            row.addWidget(label, 1)
        self.hide()

    def show_time(self, time, channels):
        """Sample each channel on its own time axis."""
        if time is None or not channels:
            for key in self.wheel_loads.labels:
                self.wheel_loads.show_load(key, np.nan)
            self.hide()
            return
        self.values['time'].setText(f"Time <b>{time:.2f} s</b>")
        for key, label in self.values.items():
            if key == 'time':
                continue
            load = key.startswith('load_')
            name = key[-2:].upper() if load else key.split('_')[0].title()
            channel = channels.get(key)
            value = np.nan
            if channel is not None and len(channel.time):
                value = np.interp(time, channel.time, channel.values,
                                  left=np.nan, right=np.nan)
            if load:
                self.wheel_loads.show_load(key, value)
            if not np.isfinite(value):
                label.setText(f"{name} --")
                label.setStyleSheet("")
                continue
            if load and value <= 0:
                label.setText(f"<b>{name} UNLOADED</b>")
                label.setStyleSheet("background: rgba(220, 120, 30, 90);")
            else:
                if label.styleSheet():
                    label.setStyleSheet("")
                digits = 1 if key in ('speed_log', 'heave') else 2
                label.setText(f"{name} <b>{value:.{digits}f} "
                              f"{channel.unit}</b>")
        self.show()


class StaleBanner(QFrame):
    """The note of a task page that a result in sight was computed with
    other inputs than the ones set now, with a button to run it again.

    :ivar button: Runs the replay again.
    """

    def __init__(self, rerun, parent=None):
        super().__init__(parent)
        self.setObjectName("stale")
        self.setStyleSheet(
            "QFrame#stale { background: rgba(220, 150, 30, 35); "
            "border-left: 3px solid #d9a400; }")
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(6, 3, 6, 3)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self._row.addWidget(self.label, 1)
        self.button = _button("Run again: Log replay", rerun)
        self._row.addWidget(self.button)
        self.hide()

    def show_stale(self, text):
        """Show the changes in words that made the result stale; none
        hides the note."""
        self.label.setText(
            f"Log replay shows the result before a change ({text})."
            if text else "")
        self.setVisible(bool(text))


class ReplayPlots(QScrollArea):
    """Linked time plots shared by the driving log and simulation viewers."""

    MAX_PLOTS = 4
    ADDED_PLOT = ('travel_fl', 'travel_fr', 'travel_rl', 'travel_rr')

    def __init__(self, handlers, *, chosen_title=_channelplot.CHOSEN_TITLE):
        super().__init__()
        self._handlers = handlers
        self._chosen_title = chosen_title
        self.channels = {}
        self.panels = []
        self.time = None
        self._active = False
        self._interval = None
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumHeight(_channelplot.PLOT_HEIGHT_MIN + 32)
        stack = QWidget()
        self.setWidget(stack)
        self._stack = QVBoxLayout(stack)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._stack.setSpacing(2)
        foot = QWidget()
        row = QHBoxLayout(foot)
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel("Time [s]")
        label.setAlignment(Qt.AlignCenter)
        row.addWidget(label, 1)
        self.add_plot = QToolButton()
        self.add_plot.setText("Add plot")
        self.add_plot.setToolTip("Add a plot; choose its channels under Data.")
        self.add_plot.clicked.connect(lambda: self.add(self.ADDED_PLOT))
        self.add_plot.setEnabled(False)
        row.addWidget(self.add_plot)
        self._stack.addWidget(foot)

    def add(self, keys, title=None):
        if len(self.panels) >= self.MAX_PLOTS:
            return None
        panel = _channelplot.ChannelPlot(
            keys, title or self._chosen_title, chosen_title=self._chosen_title)
        panel.plot.seeked.connect(self._handlers['seek'])
        panel.plot.selected.connect(
            lambda start, end: self._handlers['interval']((start, end)))
        panel.removed.connect(lambda: self.remove(panel))
        self.panels.append(panel)
        self._stack.insertWidget(self._stack.count() - 1, panel, 1)
        panel.show_channels(self.channels)
        if self.panels[0] is not panel:
            panel.plot.follow(self.panels[0].plot)
        panel.plot.selection_enabled = self._active
        panel.plot.set_cursor(self.time)
        panel.plot.interval = self._interval
        self._link()
        return panel

    def remove(self, panel):
        if len(self.panels) < 2:
            return
        self.panels.remove(panel)
        self._stack.removeWidget(panel)
        panel.deleteLater()
        self._link()

    def _link(self):
        plots = [panel.plot for panel in self.panels]
        for panel in self.panels:
            panel.plot.share_time(plots)
            panel.remove.setEnabled(len(plots) > 1)
        self.add_plot.setEnabled(len(plots) < self.MAX_PLOTS)

    def show_channels(self, channels):
        self.channels = channels
        for panel in self.panels:
            panel.show_channels(channels)

    def show_time(self, time, active=True):
        self.time, self._active = time, active
        for panel in self.panels:
            panel.plot.selection_enabled = active
            panel.plot.set_cursor(time)

    def show_interval(self, interval):
        self._interval = interval
        for panel in self.panels:
            panel.plot.interval = interval
            panel.plot.update()


class VehicleTab(QWidget):
    """The full vehicle of a vehicle file (a bundled one, an opened one, or
    converted Assetto Corsa data): the setup of the vehicle and the replay
    of a driving log.

    A task page lays its plots out to the height it gets, and the timeline
    of the 3D frames stays below them.  The plots of a replay, whose count
    the user sets, scroll among themselves where they do not fit; the run
    inputs and the timeline never leave the window.
    """

    DEFAULT_BIAS_PERCENT = 65.0

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        self._handlers = handlers
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        row = QHBoxLayout()
        self.vehicle = QComboBox()
        # The name of a vehicle can be long; the list does not ask the
        # window for the width of the longest one.
        self.vehicle.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.vehicle.setMinimumContentsLength(16)
        row.addWidget(QLabel("Vehicle"))
        row.addWidget(self.vehicle, 1)
        self.vehicle.currentIndexChanged.connect(
            lambda _: handlers['vehicle_picked'](self.vehicle.currentData()))
        self.open_vehicle = _button("Open vehicle...",
                                    lambda: handlers['vehicle_open']())
        self.import_ac = _button("Import AC car...",
                                 lambda: handlers['vehicle_import']())
        self.import_ac.setToolTip(
            "Convert the data folder of an Assetto Corsa car (car.ini, "
            "suspensions.ini, tyres.ini, brakes.ini, drivetrain.ini) to a "
            "vehicle file and two corner files; the car then runs every "
            "analysis here, and the model tree edits its data.")
        row.addWidget(self.open_vehicle)
        row.addWidget(self.import_ac)
        self.open_simulation = _button(
            "Open simulation...", lambda: handlers['simulation_open']())
        self.open_simulation.setToolTip(
            "View a local TrackLab NPZ capture in a separate window. "
            "The selected vehicle and log stay as they are.")
        row.addWidget(self.open_simulation)
        #: The data assumptions of the vehicle file (converted data): the
        #: tooltip lists them and a click opens them in
        #: :attr:`notes_dialog`.  It is in the row of the vehicle, as the
        #: buttons of the panel are (:attr:`header`): a row of its own
        #: for each takes the height of the plots on a small screen, and
        #: so does the text in the panel.
        self.notes = QToolButton()
        self.notes.setAutoRaise(True)
        self.notes.setStyleSheet("text-decoration: underline dotted;")
        self.notes.hide()
        self.notes.clicked.connect(self.show_notes)
        self.notes_dialog = None
        self.notes_lines = []
        row.addWidget(self.notes)
        self.header = row
        self.cancel = _button("Cancel", lambda: handlers['vehicle_cancel']())
        self.cancel.setVisible(False)
        layout.addLayout(row)
        self.status = ResultSummary()
        self.status.setText("Choose an analysis and run it to see results.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        feedback = QHBoxLayout()
        feedback.addWidget(self.status, 1)
        feedback.addWidget(self.status.details)
        feedback.addWidget(self.cancel)
        self.mx5 = _button('MX-5 simulation',
                           lambda: handlers['simulation_workspace']())
        self.mx5.setToolTip(
            'Simulate the MX-5 research chassis, compare suspensions with '
            'fixed controls and inspect tire forces and temperatures.')
        feedback.addWidget(self.mx5)
        layout.addLayout(feedback)
        self.tasks = QTabWidget()
        self.banner = StaleBanner(lambda: self.log_run.click())
        task_layouts = []
        for it, title in enumerate(("Setup", "Log replay")):
            page = QWidget()
            task_layouts.append(QVBoxLayout(page))
            # The fields of the setup page may be more than the dock is
            # high; the pages with plots fit the dock.
            self.tasks.addTab(scrollable(page) if 0 == it else page, title)
        self.tasks.currentChanged.connect(handlers['task_changed'])
        setup, replay = task_layouts
        replay.setSpacing(4)
        replay.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.tasks, 1)
        self.replay = TimelineBar(handlers)
        self.full_replay = self.replay.full
        self.body_visible = QCheckBox("Show car body")
        self.body_visible.setChecked(True)
        self.body_visible.toggled.connect(handlers['vehicle_body'])
        self.replay.layout().addWidget(self.body_visible)
        layout.addWidget(self.replay)
        box = QGroupBox("Vehicle setup (front / rear axle)")
        self.setup_grid = QGridLayout(box)
        setup.addWidget(box)
        self.setup_spins = {}
        self.bias = _spin(0.0, 100.0, self.DEFAULT_BIAS_PERCENT, " % front",
                          decimals=1, step=1.0)
        self.drive = QComboBox()
        for label, split in _session.SuspensionSession.DRIVES:
            self.drive.addItem(label, split)
        self.rigid_tire = QCheckBox("rigid tires")
        self.rigid_tire.setToolTip(
            "Leave the tire deflection out: the wheels stay on the road at "
            "their radius, so the body moves on the springs, the bars, "
            "and the linkage alone.")
        box = QGroupBox("Vehicle options")
        row = QHBoxLayout(box)
        for label, widget in (("Brake bias", self.bias),
                              ("Drive", self.drive)):
            row.addWidget(QLabel(label))
            row.addWidget(widget)
        row.addWidget(self.rigid_tire)
        row.addStretch(1)
        setup.addWidget(box)
        setup.addStretch()
        # The log replay: the accelerations of a RaceChrono export drive
        # the body; the gyro of the log checks the body rates.
        row = QHBoxLayout()
        #: The log file of the replay (None: none chosen).
        self.log_path = None
        self.log_stat = None
        self.log_lap_stat = None
        self.log_label = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self.log_label.setTextFormat(Qt.TextFormat.PlainText)
        self.log_label.shortest = "Log: ...csv"
        self.log_label.set_full_text("Log: no log")
        self.log_open = _button("Open log...",
                                lambda: handlers['log_open']())
        self.log_lap = QComboBox()
        self.log_lap.hide()
        self.log_lap.currentIndexChanged.connect(self._select_lap)
        self.log_start = _spin(0.0, 1e5, 0.0, " s", decimals=3, step=1.0)
        self.log_length = _spin(0.001, 3600.0, 60.0, " s", decimals=3,
                                step=10.0)
        for spin in (self.log_start, self.log_length):
            spin.valueChanged.connect(self._manual_range)
        self.steer_ratio = _spin(0.0, 40.0, 0.0, "", decimals=2, step=0.5)
        self.steer_ratio.setSpecialValueText("not set")
        self.steer_ratio.setToolTip(
            "Calculate motion only. MX-5 A/B uses its own calibration. "
            "The replay turns the front wheels by the steering angle of the "
            "log divided by it.  It is a value of the vehicle file "
            "(Vehicle > vehicle data > steer_ratio in the model tree).")
        self.steer_ratio.valueChanged.connect(
            lambda value: handlers['steer_ratio'](value))
        self.gyro = QComboBox()
        for label, axes, signs in self.GYRO_MOUNTS:
            self.gyro.addItem(label, (axes, signs))
        self.gyro.setToolTip(
            "How the logging device sits in the car: which device axis is "
            "the vehicle x (forward), y (left), z (up).  The log does not "
            "say; the yaw axis is checked against the GPS.")
        self.invert_roll = QCheckBox("invert roll")
        self.invert_pitch = QCheckBox("invert pitch")
        self.log_run = _button(
            "Calculate motion", lambda: handlers['log_replay'](
                self.vehicle.currentData(), self.log_path, *self.log_bounds(),
                *self.gyro_mount(), self.bias.value() / 100.0,
                self.drive.currentData(), self.setups(),
                self.rigid_tire.isChecked()))
        self.log_run.setProperty('primary', True)
        self.log_run.setEnabled(False)
        self.log_ab = _button(
            "MX-5 A/B...", lambda: handlers['log_ab'](*self.log_bounds()))
        self.log_ab.setToolTip(
            "Compare suspensions on the calibrated Lihpao MX-5. Use this "
            "time range or Shift+drag a replay plot to select part of it. "
            "Requires RaceChrono CAN controls. The vehicle above is kept.")
        self.log_ab.setEnabled(False)
        self.log_options = QToolButton()
        self.log_options.setText("Device options")
        self.log_options.setCheckable(True)
        for widget in (self.log_label, self.log_open, self.log_lap,
                       QLabel("from"),
                       self.log_start, QLabel("for"), self.log_length,
                       QLabel("Steering ratio"), self.steer_ratio,
                       self.log_options):
            row.addWidget(widget)
        row.addStretch(1)
        row.addWidget(self.log_ab)
        row.addWidget(self.log_run)
        replay.addLayout(row)
        options = QWidget()
        row = QHBoxLayout(options)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (QLabel("Device orientation"), self.gyro,
                       self.invert_roll, self.invert_pitch):
            row.addWidget(widget)
        row.addStretch(1)
        options.hide()
        self.log_options.toggled.connect(options.setVisible)
        replay.addWidget(options)
        #: Why the replay will not steer the front wheels (hidden: it
        #: will).
        self.steer_note = QLabel(
            "Calculate motion: set the steering ratio to turn the wheels.")
        self.steer_note.setStyleSheet(
            "border-left: 3px solid #d9a400; padding-left: 6px;")
        self.steer_note.hide()
        self.tasks.setCornerWidget(self.steer_note)
        replay.addWidget(self.banner)
        self.telemetry = Telemetry()
        replay.addWidget(self.telemetry)
        # A run input changed: the results of the old inputs stay in
        # sight, and the app marks them.
        for spin in (self.bias, self.log_start, self.log_length):
            spin.valueChanged.connect(
                lambda _: handlers['vehicle_input_changed']())
        for combo in (self.drive, self.gyro):
            combo.currentIndexChanged.connect(
                lambda _: handlers['vehicle_input_changed']())
        for box in (self.invert_roll, self.invert_pitch, self.rigid_tire):
            box.toggled.connect(
                lambda _: handlers['vehicle_input_changed']())
        self.replay_scroll = ReplayPlots(handlers)
        self.replay_panels = self.replay_scroll.panels
        self.add_plot = self.replay_scroll.add_plot
        #: The grip circle of the replay, beside its plots over the
        #: time.
        self.grip_plot = _plots.GripCirclePlot()
        self.grip_plot.setMinimumSize(180, _channelplot.PLOT_HEIGHT_MIN)
        body = QHBoxLayout()
        body.addWidget(self.replay_scroll, 7)
        body.addWidget(framed(self.grip_plot), 3)
        body.addWidget(framed(self.telemetry.wheel_loads), 3)
        replay.addLayout(body, 1)
        #: The 3D map of the path of the log; the app docks it.  The log
        #: whose path it shows, and the start of the replayed part (s of
        #: the log).
        self.track_plot = _trackview.TrackView()
        self._track_path = None
        self._replay_on_map = False
        self.replay_start = 0.0

    #: Labels and spin settings of the vehicle setup fields.
    SETUP_FIELDS = {
        'spring_rate': ("spring rate", " N/mm", (1.0, 500.0), 5.0, 1),
        'arb_rate': ("anti-roll bar", " N m/deg", (0.0, 500.0), 2.0, 1),
        'ride_height': ("ride height", " mm", (-80.0, 60.0), 5.0, 1),
        'damper_bump': ("damper bump, low speed", " N.s/mm", (0.0, 50.0),
                        0.1, 2),
        'damper_rebound': ("damper rebound, low speed", " N.s/mm",
                           (0.0, 50.0), 0.1, 2),
        'bump_clicks': ("damper bump (measured map)", " clicks", (0, 64),
                        1, 0),
        'rebound_clicks': ("damper rebound (measured map)", " clicks",
                           (0, 64), 1, 0),
    }

    def set_running(self, on):
        """A background run: Cancel shows, and it is the only way to stop
        the run, so the run button waits."""
        self.cancel.setVisible(on)
        self.mx5.setEnabled(not on)
        self.log_run.setEnabled(not on and bool(self.log_path))
        self.log_ab.setEnabled(not on and bool(self.log_path))

    #: The mounts of the logging device: label, the device axes along the
    #: vehicle x, y, z, and their signs.
    GYRO_MOUNTS = (
        ("x forward, y left, z up (as logged)", ('x', 'y', 'z'),
         (1, 1, 1)),
        ("flat, top forward (x right, y forward, z up)", ('y', 'x', 'z'),
         (1, -1, 1)),
        ("upright, screen to the driver (x right, y up)", ('z', 'x', 'y'),
         (-1, -1, 1)),
    )

    def gyro_mount(self):
        """(device axes along the vehicle x, y, z; their signs) with the
        inversions."""
        axes, signs = self.gyro.currentData()
        signs = list(signs)
        if self.invert_roll.isChecked():
            signs[0] = -signs[0]
        if self.invert_pitch.isChecked():
            signs[1] = -signs[1]
        return tuple(axes), tuple(signs)

    def same_log(self, path, stamp):
        """Check whether a replay still belongs to the selected CSV."""
        return (self.log_path is not None and stamp is not None
                and self.log_stat is not None
                and os.path.abspath(path) == os.path.abspath(self.log_path)
                and os.path.samestat(stamp, self.log_stat)
                and stamp.st_ctime_ns == self.log_stat.st_ctime_ns
                and stamp.st_mtime_ns == self.log_stat.st_mtime_ns
                and stamp.st_size == self.log_stat.st_size)

    def set_log(self, path, stamp=None):
        """The log file of the replay."""
        self.log_path = path
        self.log_stat = stamp
        # The name of the file can be long: the label shows as much of
        # it as its width holds, and the tooltip all of it.
        name = os.path.basename(path) if path else "no log"
        self.log_label.set_full_text("Log: " + name)
        self.log_label.setToolTip(path or "")
        self.log_run.setEnabled(bool(path))
        self.log_ab.setEnabled(bool(path) and self.mx5.isEnabled())
        self.log_lap.clear()
        self.log_lap.hide()
        # The path of another log goes.
        self.track_plot.set_track(None)
        self._track_path = None
        self._replay_on_map = False

    def _select_lap(self):
        bounds = self.log_lap.currentData()
        if bounds is not None:
            # Reloading the lap menu leaves both time fields in place.
            self.log_lap_stat = self.log_stat
            for spin, value in zip((self.log_start, self.log_length), bounds):
                with QSignalBlocker(spin):
                    spin.setValue(value)
            self._handlers['vehicle_input_changed']()

    def _manual_range(self):
        self.log_lap_stat = None
        self.log_lap.setCurrentIndex(0)

    def log_bounds(self):
        """Prefer the full precision of the lap over the rounded controls."""
        return self.log_lap.currentData() or (self.log_start.value(),
                                              self.log_length.value())

    def show_track(self, out):
        """The GPS path of the chosen log
        (:meth:`SuspensionSession.log_track`), or why there is none."""
        self.log_lap.clear()
        laps = out.get('laps', [])
        self.log_lap.setVisible(bool(laps))
        if laps:
            self.log_lap.addItem("Custom")
            # The inclusive replay bounds need the unrounded sample times.
            for number, start, end in laps:
                self.log_lap.addItem(f"Lap {number}", (start, end - start))
        if out.get('completed'):
            self.track_plot.set_track(out)
            self._track_path = out['path']
        else:
            self.track_plot.set_track(None, f"No path: {out['message']}.")

    def mark_replay(self, out):
        """Mark the part of the path the replay ``out`` covers.  The map
        shows the path of the chosen log: a replay of another log marks
        nothing on it."""
        self._replay_on_map = (out is not None and self.same_log(
            out['path'], out.get('log_stat')))
        if not self._replay_on_map:
            self.track_plot.set_replay(None)
            return
        # A replay that ends before the path of its log is read brings it.
        if out.get('track') is not None and self._track_path is None:
            self.show_track(dict(out['track'], completed=True,
                                 path=out['path']))
        self.replay_start = float(out['start'])
        self.track_plot.set_replay(out)

    def show_steer_ratio(self, ratio):
        """The steering ratio of the vehicle file (None: it has none, and
        a replay will not steer)."""
        self.steer_ratio.blockSignals(True)
        self.steer_ratio.setValue(0.0 if ratio is None else float(ratio))
        self.steer_ratio.blockSignals(False)
        self.steer_note.setVisible(ratio is None)

    REPLAY_PLOTS_MAX = ReplayPlots.MAX_PLOTS
    ADDED_PLOT = ReplayPlots.ADDED_PLOT

    def add_replay_plot(self, keys, title=_channelplot.CHOSEN_TITLE):
        """Add a plot of the replay with the data ``keys``
        (:data:`._channels.CHANNELS`) under the last one; it shows the
        replay, the time, and the part that plays the others show.

        :return: the :class:`~._channelplot.ChannelPlot`
        """
        return self.replay_scroll.add(keys, title)

    def remove_replay_plot(self, panel):
        """Take the plot ``panel`` of the replay away; the last one
        stays."""
        self.replay_scroll.remove(panel)

    def show_replay(self, out):
        self.mark_replay(out)
        deg = _channels.DEG
        channels = _channels.replay_channels(out)
        self.replay_scroll.show_channels(channels)
        self.telemetry.wheel_loads.set_scale(channels)
        self.telemetry.show_time(self.replay_scroll.time, channels)
        if not self.replay_panels:
            for title, keys in _channels.default_plots(out):
                # A later log may lack the gyro channels of the first.
                if any(key.endswith('_rate_log') for key in keys):
                    title = "Log replay: body rates"
                self.add_replay_plot(keys, title)
        self.grip_plot.set_trace(out['time'],
                                 out['ax'] / _channels.GRAVITY,
                                 out['ay'] / _channels.GRAVITY)
        events = []
        if out.get('stop_reason'):
            events.append(f"Partial replay through {out['time'][-1]:.2f} s: "
                          f"{out['stop_reason']}")
        if out.get('lift_time') is not None:
            events.append(f"First wheel lift at {out['lift_time']:.2f} s")
        parts = []
        for key, label in (('roll_rate', "roll"), ('pitch_rate', "pitch")):
            c = out['comparison'].get(key)
            if c is None or key not in out['measured'] or not np.isfinite(
                    c['correlation']):
                continue
            parts.append(f"{label} rate: correlation {c['correlation']:+.2f}"
                         f", gain {c['gain']:.2f}, lag {c['lag']:+.2f} s, "
                         f"rms log {c['rms_measured'] * deg:.2f} deg/s, "
                         f"rms error {c['rms_error'] * deg:.2f} deg/s")
        roll = (out['roll'] - out['roll0']) * deg
        summary = " | ".join(events) or (
            f"Log replay of {len(out['log_time'])} samples "
            f"({out['time'][-1]:.1f} s from {out['start']:.1f} s)")
        self.status.setText(
            f"{summary}.  Model speed {out['speed'] * 3.6:.0f} km/h, "
            f"roll {roll.min():+.2f} to {roll.max():+.2f} deg.  "
            + ("Rigid tires.  " if out.get('rigid_tire') else "")
            + (f"Steered by the log (steering ratio {out['steer_ratio']:g}: "
               f"front wheels {out['wheel_angle'].min() * deg:+.1f} to "
               f"{out['wheel_angle'].max() * deg:+.1f} deg, rack "
               f"{out['rack'].min() * 1e3:+.1f} to "
               f"{out['rack'].max() * 1e3:+.1f} mm).  "
               if out.get('steered') else
               f"Not steered: {out.get('unsteered')}.  ")
            + ("; ".join(parts) if parts else
               "No gyro comparison available.")
            + (f"  {out['grip_warning']}" if out.get('grip_warning') else ""),
            summary)

    def apply_defaults(self, defaults):
        """Show the run inputs and the notes of a vehicle file
        (:meth:`SuspensionSession.vehicle_defaults`): its brake bias, its
        drive split as the first drive layout, and its assumptions."""
        widgets = (self.bias, self.drive)
        for widget in widgets:
            widget.blockSignals(True)
        bias = defaults.get('brake_bias')
        self.bias.setValue(self.DEFAULT_BIAS_PERCENT if bias is None
                           else 100.0 * float(bias))
        self.drive.clear()
        split = defaults.get('drive_split')
        if split is not None:
            self.drive.addItem(f"from the vehicle file ({100.0 * split:.0f} "
                               "% front)", float(split))
        for label, value in _session.SuspensionSession.DRIVES:
            self.drive.addItem(label, value)
        self.drive.setCurrentIndex(0)
        for widget in widgets:
            widget.blockSignals(False)
        notes = defaults.get('assumptions') or []
        self.notes.setText(
            f"Data assumptions ({len(notes)})" if notes else "")
        self.notes.setVisible(bool(notes))
        self.notes.setToolTip("\n".join(f"- {n}" for n in notes))
        self.notes_lines = [str(n) for n in notes]
        self._refresh_notes_dialog()

    def show_notes(self):
        """Open the data assumptions in a window of their own, or raise
        the open one."""
        if not self.notes_lines:
            return
        if self.notes_dialog is None:
            dialog = QDialog(self.notes.window())
            dialog.setWindowTitle("Data assumptions")
            dialog.resize(520, 320)
            edit = QPlainTextEdit()
            edit.setReadOnly(True)
            QVBoxLayout(dialog).addWidget(edit)
            dialog.edit = edit
            self.notes_dialog = dialog
        self._refresh_notes_dialog()
        self.notes_dialog.show()
        self.notes_dialog.raise_()
        self.notes_dialog.activateWindow()

    def _refresh_notes_dialog(self):
        if self.notes_dialog is None:
            return
        if self.notes_lines:
            self.notes_dialog.edit.setPlainText("\n".join(self.notes_lines))
        else:
            self.notes_dialog.close()

    def show_vehicle_setup(self, setups):
        """Lay out the setup fields of each axle (``{"front": {...},
        "rear": {...}}``)."""
        _clear_grid(self.setup_grid)
        self.setup_spins = {}
        keys = [k for k in self.SETUP_FIELDS
                if k in setups.get('front', {}) or k in setups.get('rear',
                                                                   {})]
        for col, text in enumerate(("", "front", "rear"), start=0):
            self.setup_grid.addWidget(QLabel(text), 0, col)
        for it, key in enumerate(keys, start=1):
            label, unit, (lo, hi), step, decimals = self.SETUP_FIELDS[key]
            name = QLabel(label)
            name.setToolTip(FIELD_HELP.get(key, ""))
            self.setup_grid.addWidget(name, it, 0)
            for col, axle_name in enumerate(("front", "rear"), start=1):
                if key not in setups.get(axle_name, {}):
                    continue
                value = setups[axle_name][key]
                if 'clicks' in unit:
                    spin = QSpinBox()
                    spin.setRange(int(lo), int(hi))
                    spin.setValue(int(round(value)))
                    spin.setSuffix(unit)
                else:
                    spin = _spin(lo, hi, value, unit, decimals=decimals,
                                 step=step)
                spin.setToolTip(FIELD_HELP.get(key, ""))
                spin.valueChanged.connect(
                    lambda _: self._handlers['vehicle_input_changed']())
                self.setup_grid.addWidget(spin, it, col)
                self.setup_spins[(axle_name, key)] = spin

    def clear_results(self, note=""):
        """Take every result out of sight: the status and the plots."""
        self.replay_scroll.show_channels({})
        self.grip_plot.set_trace(None, None, None)
        # The path is the log, not a result: it stays; the replayed part
        # of it goes.
        self.mark_replay(None)
        self.show_replay_time(None, False)
        self.status.setText(note)

    def show_replay_time(self, time, active=True):
        """Mark ``time`` (s of the replay) on the replay plots and on the
        map; None marks nothing.  ``active``: the timeline is the one of
        the replay, so the plots move it."""
        self.replay_scroll.show_time(time, active)
        self.telemetry.show_time(time, self.replay_scroll.channels)
        self.grip_plot.set_time(time)
        self.track_plot.set_cursor(
            self.replay_start + time
            if time is not None and self._replay_on_map else None)

    def show_interval(self, interval):
        """Mark the part of the replay that plays, ``(start, end)`` in s,
        or None for all of it."""
        self.replay_scroll.show_interval(interval)
        self.replay.full.setEnabled(interval is not None)

    def show_stale(self, text):
        """Mark the result as one of other inputs than the ones set, with
        the changes in words (empty: not marked)."""
        self.banner.show_stale(text)

    def inputs(self):
        """Every run input as shown, ``{key: (name in words, value in
        words)}``; the keys are the run
        inputs and ``setup/<axle>/<field>``."""
        def on(box):
            return "on" if box.isChecked() else "off"
        out = {
            'bias': ("brake bias", self.bias.text()),
            'drive': ("drive", self.drive.currentText()),
            'log': ("log", self.log_path or "none"),
            'log_start': ("replay start", self.log_start.text()),
            'log_length': ("replay length", self.log_length.text()),
            'gyro': ("device orientation", self.gyro.currentText()),
            'invert_roll': ("invert roll", on(self.invert_roll)),
            'invert_pitch': ("invert pitch", on(self.invert_pitch)),
            'rigid_tire': ("rigid tires", on(self.rigid_tire)),
        }
        for (axle_name, key), spin in self.setup_spins.items():
            out[f"setup/{axle_name}/{key}"] = (
                f"{axle_name} {self.SETUP_FIELDS[key][0]}", spin.text())
        return out

    #: The input widgets :meth:`input_state` keeps, by name.  The log, its
    #: part, and the mount of the logging device are of the log, not of
    #: the vehicle: they stay as they are when another vehicle is picked.
    STATE_WIDGETS = ('bias', 'drive')

    @staticmethod
    def _state_of(widget):
        if isinstance(widget, QComboBox):
            return widget.currentIndex()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        return widget.value()

    @staticmethod
    def _set_state_of(widget, value):
        widget.blockSignals(True)
        if isinstance(widget, QComboBox):
            widget.setCurrentIndex(value)
        elif isinstance(widget, QCheckBox):
            widget.setChecked(value)
        else:
            widget.setValue(value)
        widget.blockSignals(False)

    def input_state(self):
        """The run inputs of the picked vehicle, for :meth:`set_input_state`
        when the vehicle is picked again."""
        state = {name: self._state_of(getattr(self, name))
                 for name in self.STATE_WIDGETS}
        state['setups'] = {key: spin.value()
                           for key, spin in self.setup_spins.items()}
        return state

    def set_input_state(self, state):
        """Show the run inputs of :meth:`input_state` again; no change is
        reported."""
        for name in self.STATE_WIDGETS:
            self._set_state_of(getattr(self, name), state[name])
        for key, value in state['setups'].items():
            if key in self.setup_spins:
                self._set_state_of(self.setup_spins[key], value)

    def setups(self):
        """The vehicle setup the controls show."""
        out = {'front': {}, 'rear': {}}
        for (axle_name, key), spin in self.setup_spins.items():
            out[axle_name][key] = float(spin.value())
        return out

    def show_vehicles(self, rows):
        self.vehicle.blockSignals(True)
        self.vehicle.clear()
        for stem, name in rows:
            self.vehicle.addItem(name, stem)
        self.vehicle.blockSignals(False)


class AnalysisPanel(QWidget):
    """The vehicle analyses with a separate window for run messages.

    :param handlers: The app's callbacks by name (see
        :meth:`SuspensionApp._build_docks`).
    """

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        self.setStyleSheet(visual.WORKSPACE_STYLE)
        self.reset_layout = QPushButton("Reset workspace")
        self.messages = QToolButton()
        self.messages.setText("Messages (0)")
        self.vehicle = VehicleTab(handlers)
        # In the row of the vehicle, not in a row of their own.
        self.vehicle.header.addWidget(self.reset_layout)
        self.vehicle.header.addWidget(self.messages)
        layout.addWidget(self.vehicle)
        self.message_dialog = QDialog(self)
        self.message_dialog.setWindowTitle("Replay messages")
        self.message_dialog.resize(560, 360)
        self.warnings = _panel.WarningList()
        self.warnings.entries_changed.connect(self._show_message_count)
        box = QVBoxLayout(self.message_dialog)
        self.show_info = QCheckBox("Show information")
        self.show_info.toggled.connect(self.warnings.show_info)
        box.addWidget(self.show_info)
        box.addWidget(self.warnings)
        self.messages.clicked.connect(self.message_dialog.show)

    def _show_message_count(self, count, problems):
        text = f"Messages ({count})"
        if problems:
            text = f"Messages ({count}, {problems} to check)"
        self.messages.setStyleSheet("font-weight: bold;" if problems else "")
        self.show_info.setText(f"Show information ({count - problems})")
        self.show_info.setVisible(count > problems)
        self.messages.setText(text)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
