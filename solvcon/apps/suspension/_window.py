# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The analysis panel of the suspension app: the vehicle analyses beside the
messages.

Every control reports through a callback the app sets, and every readout is
filled by the app from the session, so the panel holds no result.
"""

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSlider, QSpinBox,
                               QSplitter, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from ...pilot import visual

from . import _panel
from . import _plots
from . import _session

__all__ = [
    'AnalysisPanel',
    'FIELD_HELP',
    'scrollable',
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
            widget.setParent(None)
            widget.deleteLater()


def _button(text, func):
    button = QPushButton(text)
    button.clicked.connect(lambda: func())
    return button


#: plots and tables further: short enough for a laptop dock, tall enough
#: that a plot stays readable.
PAGE_MIN_HEIGHT = 420


def scrollable(widget, min_height=PAGE_MIN_HEIGHT):
    """Put ``widget`` in a scroll area: a short dock scrolls the content
    instead of squeezing it below a readable size."""
    widget.setMinimumHeight(max(min_height,
                                widget.minimumSizeHint().height()))
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setWidget(widget)
    return scroll


class ReplayBar(QWidget):
    """A slider over the 3D frames of a result and a Play button: the 3D
    view shows the frame."""

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.play = QPushButton("Play 3D")
        self.play.setCheckable(True)
        self.play.setEnabled(False)
        self.play.toggled.connect(lambda on: handlers['animate'](on))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(lambda v: handlers['frame'](v))
        self.label = QLabel("")
        self.label.setMinimumWidth(180)
        row.addWidget(QLabel("3D"))
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        row.addWidget(self.label)

    def set_count(self, count, index=0):
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, count - 1))
        self.slider.setValue(index)
        self.slider.setEnabled(count > 1)
        self.slider.blockSignals(False)
        self.play.setEnabled(count > 1)
        if count <= 1:
            self.play.setChecked(False)


class ResultSummary(QLabel):
    def __init__(self):
        super().__init__()
        self.details = QToolButton()
        self.details.setText("Details")
        self.details.setCheckable(True)
        self.details.toggled.connect(lambda _: self._render())
        self._text = ""

    def setText(self, text):
        self._text = text
        self._render()

    def text(self):
        return self._text

    def _render(self):
        short = self._text.split('. ', 1)[0]
        self.details.setVisible(len(short) < len(self._text))
        super().setText(self._text if self.details.isChecked() else short)


class VehicleTab(QWidget):
    """The full vehicle of a vehicle file (a bundled one, an opened one, or
    converted Assetto Corsa data): steady-state cornering (roll gradient,
    lateral load transfer, LLTD, understeer gradient) against the roll
    center model, the handling diagram, a step steer at speed against the
    linear bicycle model, and braking and traction."""

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        self._handlers = handlers
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.vehicle = QComboBox()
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
        self.run = _button("Steady-state cornering",
                           lambda: handlers['vehicle'](
                               self.vehicle.currentData(), self.setups()))
        self.handling = _button("Handling diagram",
                                lambda: handlers['handling'](
                                    self.vehicle.currentData(),
                                    self.setups()))
        self.reference = _button("Use as reference",
                                 lambda: handlers['vehicle_reference']())
        self.cancel = _button("Cancel", lambda: handlers['vehicle_cancel']())
        self.cancel.setVisible(False)
        layout.addLayout(row)
        #: The data assumptions of the vehicle file (converted data).
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        layout.addWidget(self.notes)
        self.replay = ReplayBar(handlers)
        layout.addWidget(self.replay)
        self.body_visible = QCheckBox("Show car body")
        self.body_visible.setChecked(True)
        self.body_visible.toggled.connect(handlers['vehicle_body'])
        self.replay.layout().addWidget(self.body_visible)
        self.pose_times = []
        self.tasks = QTabWidget()
        task_layouts = []
        for title in ("Setup", "Handling", "Braking / traction", "Log replay"):
            page = QWidget()
            task_layouts.append(QVBoxLayout(page))
            self.tasks.addTab(scrollable(page), title)
        setup, handling, braking, replay = task_layouts
        actions = QHBoxLayout()
        for button in (self.run, self.handling, self.reference):
            actions.addWidget(button)
        actions.addStretch()
        handling.addLayout(actions)
        self.status = ResultSummary()
        self.status.setText("Choose an analysis and run it to see results.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        feedback = QHBoxLayout()
        feedback.addWidget(self.status, 1)
        feedback.addWidget(self.status.details)
        feedback.addWidget(self.cancel)
        layout.addLayout(feedback)
        layout.addWidget(self.tasks, 1)
        box = QGroupBox("Vehicle setup (front / rear axle)")
        self.setup_grid = QGridLayout(box)
        setup.addWidget(box)
        setup.addStretch()
        self.setup_spins = {}
        row = QHBoxLayout()
        self.speed = _spin(10.0, 250.0, 72.0, " km/h", decimals=0, step=5.0)
        self.rack = _spin(-50.0, 50.0, 2.0, " mm", decimals=2, step=0.5)
        for label, widget in (("Speed", self.speed), ("Rack step",
                                                      self.rack)):
            row.addWidget(QLabel(label))
            row.addWidget(widget)
        self.step = _button("Step steer", lambda: handlers['step_steer'](
            self.vehicle.currentData(), self.speed.value(),
            self.rack.value(), self.setups()))
        row.addWidget(self.step)
        row.addStretch(1)
        handling.addLayout(row)
        row = QHBoxLayout()
        self.bias = _spin(20.0, 95.0, 65.0, " % front", decimals=1,
                          step=1.0)
        self.drive = QComboBox()
        for label, split in _session.SuspensionSession.DRIVES:
            self.drive.addItem(label, split)
        for label, widget in (("Brake bias", self.bias),
                              ("Drive", self.drive)):
            row.addWidget(QLabel(label))
            row.addWidget(widget)
        self.longitudinal = _button(
            "Braking / traction", lambda: handlers['longitudinal'](
                self.vehicle.currentData(), self.bias.value() / 100.0,
                self.drive.currentData(), self.setups()))
        row.addWidget(self.longitudinal)
        row.addStretch(1)
        braking.addLayout(row)
        # The log replay: the accelerations of a RaceChrono export drive
        # the body; the gyro of the log checks the body rates.
        row = QHBoxLayout()
        #: The log file of the replay (None: none chosen).
        self.log_path = None
        self.log_label = QLabel("Log replay: no log")
        self.log_open = _button("Open log...",
                                lambda: handlers['log_open']())
        self.log_start = _spin(0.0, 1e5, 0.0, " s", decimals=1, step=1.0)
        self.log_length = _spin(1.0, 3600.0, 60.0, " s", decimals=0,
                                step=10.0)
        self.gyro = QComboBox()
        for label, axes, signs in self.GYRO_MOUNTS:
            self.gyro.addItem(label, (axes, signs))
        self.gyro.setToolTip(
            "How the logging device sits in the car: which device axis is "
            "the vehicle x (forward), y (left), z (up).  The log does not "
            "say; the yaw axis is checked against the GPS.")
        self.invert_roll = QCheckBox("invert roll")
        self.invert_pitch = QCheckBox("invert pitch")
        self.rigid_tire = QCheckBox("rigid tires")
        self.rigid_tire.setToolTip(
            "Leave the tire deflection out: the wheels stay on the road at "
            "their radius, so the body moves on the springs, the bars, "
            "and the linkage alone.")
        self.log_run = _button(
            "Calculate motion", lambda: handlers['log_replay'](
                self.vehicle.currentData(), self.log_path,
                self.log_start.value(), self.log_length.value(),
                *self.gyro_mount(), self.bias.value() / 100.0,
                self.drive.currentData(), self.setups(),
                self.rigid_tire.isChecked()))
        self.log_run.setEnabled(False)
        for widget in (self.log_label, self.log_open, QLabel("from"),
                       self.log_start, QLabel("for"), self.log_length):
            row.addWidget(widget)
        row.addStretch(1)
        replay.addLayout(row)
        row = QHBoxLayout()
        for widget in (QLabel("Device orientation"), self.gyro,
                       self.invert_roll, self.invert_pitch, self.rigid_tire,
                       self.log_run):
            row.addWidget(widget)
        row.addStretch(1)
        replay.addLayout(row)
        # A run input change: the results shown are of the old inputs.
        for spin in (self.speed, self.rack, self.bias, self.log_start,
                     self.log_length):
            spin.valueChanged.connect(
                lambda _: handlers['vehicle_input_changed']())
        for combo in (self.drive, self.gyro):
            combo.currentIndexChanged.connect(
                lambda _: handlers['vehicle_input_changed']())
        for box in (self.invert_roll, self.invert_pitch, self.rigid_tire):
            box.toggled.connect(
                lambda _: handlers['vehicle_input_changed']())
        plots = QGridLayout()
        self.roll_plot = _plots.KCPlot("Roll and load transfer",
                                       "Lateral acceleration [g]",
                                       "deg, kN")
        self.yaw_plot = _plots.KCPlot("Step steer yaw rate", "Time [s]",
                                      "deg/s")
        self.handling_plot = _plots.KCPlot(
            "Handling diagram: understeer angle delta - L/R",
            "Lateral acceleration [g]", "deg")
        self.brake_plot = _plots.KCPlot(
            "Braking: grip used by each axle", "Deceleration [g]",
            "share of grip")
        plots.addWidget(self.handling_plot, 0, 0, 1, 2)
        plots.addWidget(self.roll_plot, 1, 0)
        plots.addWidget(self.yaw_plot, 1, 1)
        handling.addLayout(plots, 1)
        braking.addWidget(self.brake_plot, 1)
        self.replay_rate_plot = _plots.ReplayPlot(
            "Log replay: body rates, model and log", "Time [s]", "deg/s")
        self.replay_angle_plot = _plots.ReplayPlot(
            "Log replay: body motion of the model", "Time [s]",
            "deg, mm, g")
        self.interval_label = QLabel(
            "Drag on either plot to select replay time.")
        self.full_replay = _button("Full interval", self.clear_interval)
        interval_row = QHBoxLayout()
        interval_row.addWidget(self.interval_label, 1)
        interval_row.addWidget(self.full_replay)
        replay.addLayout(interval_row)
        for plot in (self.replay_rate_plot, self.replay_angle_plot):
            plot.selected.connect(self.select_interval)
        #: The GPS path of the log, the replayed part, and the place of
        #: the 3D frame; the start of the replayed part (s of the log).
        self.track_plot = _plots.TrackPlot()
        self.replay_start = 0.0
        curves = QVBoxLayout()
        curves.addWidget(self.replay_rate_plot, 1)
        curves.addWidget(self.replay_angle_plot, 1)
        maps = QHBoxLayout()
        maps.addLayout(curves, 3)
        maps.addWidget(self.track_plot, 2)
        replay.addLayout(maps, 1)
        #: The handling result the plot compares with (dashed).
        self.reference_handling = None
        self.last_handling = None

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
        """A background run: the run buttons wait, Cancel shows."""
        for button in (self.run, self.handling, self.step,
                       self.longitudinal):
            button.setEnabled(not on)
        self.cancel.setVisible(on)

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

    def set_log(self, path):
        """The log file of the replay."""
        self.log_path = path
        self.log_label.setText(f"Log replay: {os.path.basename(path)}"
                               if path else "Log replay: no log")
        self.log_label.setToolTip(path or "")
        self.log_run.setEnabled(bool(path))
        # The path of another log goes.
        self.track_plot.set_track(None)

    def show_track(self, out):
        """The GPS path of the log (:meth:`SuspensionSession.log_track`),
        or why there is none."""
        if out.get('completed'):
            self.track_plot.set_track(out)
        else:
            self.track_plot.set_track(None, f"No path: {out['message']}.")

    def show_replay(self, out):
        self.pose_times = list(out['pose_times'])
        self.replay_start = float(out['start'])
        if out.get('track') is not None \
                and self.track_plot.track() is None:
            self.track_plot.set_track(out['track'])
        self.track_plot.set_window(
            (self.replay_start, self.replay_start + float(out['time'][-1])))
        self.clear_interval()
        for plot in (self.replay_rate_plot, self.replay_angle_plot):
            plot.selection_enabled = bool(self.pose_times)
        deg = 180.0 / 3.141592653589793
        t = list(out['time'])
        curves = []
        colors = {'roll_rate': (_plots.CURRENT_COLOR, (230, 120, 30)),
                  'pitch_rate': ((40, 150, 70), (120, 60, 170))}
        for key, label in (('roll_rate', "roll rate"),
                           ('pitch_rate', "pitch rate")):
            model, logged = colors[key]
            curves.append((f"{label}, model", t, list(out[key] * deg),
                           model, False))
            if key in out['measured']:
                curves.append((f"{label}, log", list(out['log_time']),
                               list(out['measured'][key] * deg), logged,
                               True))
        self.replay_rate_plot.set_curves(curves)
        self.replay_angle_plot.set_curves([
            ("roll [deg]", t, list((out['roll'] - out['roll0']) * deg),
             _plots.CURRENT_COLOR, False),
            ("pitch [deg]", t, list((out['pitch'] - out['pitch0']) * deg),
             _plots.PREVIOUS_COLOR, False),
            ("heave [mm]", t, list(out['heave'] * 1e3), (40, 150, 70),
             False),
            ("a_y [g]", t, list(out['ay'] / 9.81), (120, 120, 120), True),
            ("front wheels [deg]", t, list(out['wheel_angle'] * deg),
             (230, 120, 30), False)])
        parts = []
        for key, label in (('roll_rate', "roll"), ('pitch_rate', "pitch")):
            c = out['comparison'].get(key)
            if c is None:
                continue
            parts.append(f"{label} rate: correlation {c['correlation']:+.2f}"
                         f", gain {c['gain']:.2f}, lag {c['lag']:+.2f} s, "
                         f"rms log {c['rms_measured'] * deg:.2f} deg/s, "
                         f"rms error {c['rms_error'] * deg:.2f} deg/s")
        roll = (out['roll'] - out['roll0']) * deg
        self.status.setText(
            f"Log replay of {len(out['log_time'])} samples "
            f"({out['time'][-1]:.1f} s from {out['start']:.1f} s, mean "
            f"{out['speed'] * 3.6:.0f} km/h): roll {roll.min():+.2f} to "
            f"{roll.max():+.2f} deg.  "
            + ("Rigid tires.  " if out.get('rigid_tire') else "")
            + (f"Steered by the log (steering ratio {out['steer_ratio']:g}: "
               f"front wheels {out['wheel_angle'].min() * deg:+.1f} to "
               f"{out['wheel_angle'].max() * deg:+.1f} deg, rack "
               f"{out['rack'].min() * 1e3:+.1f} to "
               f"{out['rack'].max() * 1e3:+.1f} mm).  "
               if out.get('steered') else
               f"Not steered: {out.get('unsteered')}.  ")
            + ("; ".join(parts) if parts else
               "The log has no gyro roll or pitch rate to compare.")
            + "  See the warnings for the sign checks of the log.")

    def apply_defaults(self, defaults):
        """Show the run inputs and the notes of a vehicle file
        (:meth:`SuspensionSession.vehicle_defaults`): its brake bias, its
        drive split as the first drive layout, and its assumptions."""
        widgets = (self.bias, self.drive)
        for widget in widgets:
            widget.blockSignals(True)
        if defaults.get('brake_bias') is not None:
            self.bias.setValue(100.0 * float(defaults['brake_bias']))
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
            f"Data assumptions ({len(notes)}): hover for the list."
            if notes else "")
        self.notes.setToolTip("\n".join(f"- {n}" for n in notes))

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
                # A changed setup makes the shown results stale.
                spin.setToolTip(FIELD_HELP.get(key, ""))
                spin.valueChanged.connect(
                    lambda _: self._handlers['vehicle_setup_changed']())
                self.setup_grid.addWidget(spin, it, col)
                self.setup_spins[(axle_name, key)] = spin

    def clear_results(self, note="", keep_reference=True):
        """Drop every result shown: the status, the plots, the handling
        curve (and the reference unless ``keep_reference``)."""
        if not keep_reference:
            self.reference_handling = None
        self.last_handling = None
        ref = self.reference_handling
        if ref is not None:
            deg = 180.0 / 3.141592653589793
            self.handling_plot.set_curves([
                ("reference", list(ref['a_y']),
                 list(ref['understeer_angle'] * deg),
                 _plots.PREVIOUS_COLOR, True)])
        else:
            self.handling_plot.set_curves([])
        for plot in (self.brake_plot, self.roll_plot, self.yaw_plot,
                     self.replay_rate_plot, self.replay_angle_plot):
            plot.set_curves([])
        # The path is the log, not a result: it stays; the replayed part
        # of it goes.
        self.track_plot.set_window(None)
        self.status.setText(note)

    def clear_timeline(self):
        self.pose_times = []
        for plot in (self.replay_rate_plot, self.replay_angle_plot):
            plot.selection_enabled = False
            plot.interval = None
            plot.set_cursor(None)
        self.track_plot.set_cursor(None)
        self.interval_label.setText("Run log replay to select an interval.")

    def clear_interval(self):
        if self.pose_times:
            self.replay.slider.setRange(0, len(self.pose_times) - 1)
        for plot in (self.replay_rate_plot, self.replay_angle_plot):
            plot.interval = None
            plot.update()
        self.interval_label.setText(
            "Full interval; drag to select, click to seek.")

    def select_interval(self, start, end):
        if not self.pose_times:
            return

        def nearest(t):
            return min(range(len(self.pose_times)),
                       key=lambda i: abs(self.pose_times[i] - t))
        lo, hi = nearest(start), nearest(end)
        self.replay.play.setChecked(False)
        if lo != hi:
            self.replay.slider.setRange(lo, hi)
            interval = (self.pose_times[lo], self.pose_times[hi])
            for plot in (self.replay_rate_plot, self.replay_angle_plot):
                plot.interval = interval
                plot.update()
            self.interval_label.setText(
                f"Replay {interval[0]:.2f} to {interval[1]:.2f} s")
        else:
            self.clear_interval()
        self.replay.slider.setValue(lo)
        self._handlers['frame'](self.replay.slider.value())

    def sync_replay_cursor(self, index):
        if 0 <= index < len(self.pose_times):
            for plot in (self.replay_rate_plot, self.replay_angle_plot):
                plot.set_cursor(self.pose_times[index])
            self.track_plot.set_cursor(self.replay_start
                                       + self.pose_times[index])

    def setups(self):
        """The vehicle setup the controls show."""
        out = {'front': {}, 'rear': {}}
        for (axle_name, key), spin in self.setup_spins.items():
            out[axle_name][key] = float(spin.value())
        return out

    def show_handling(self, out, readouts=None):
        deg = 180.0 / 3.141592653589793
        curves = []
        ref = self.reference_handling
        if ref is not None:
            curves.append(("reference", list(ref['a_y']),
                           list(ref['understeer_angle'] * deg),
                           _plots.PREVIOUS_COLOR, True))
        curves.append(("current", list(out['a_y']),
                       list(out['understeer_angle'] * deg),
                       _plots.CURRENT_COLOR, False))
        self.handling_plot.set_curves(curves)
        self.last_handling = out
        use = out['grip_use']
        at = int(min(range(len(out['a_y'])),
                     key=lambda k: abs(out['a_y'][k] - 0.8))) \
            if len(out['a_y']) else None
        balance = {"front": "the front axle saturates first: the car "
                            "pushes (limit understeer)",
                   "rear": "the rear axle saturates first: the car spins "
                           "(limit oversteer)",
                   "lift-off": "an inner wheel leaves the road first",
                   None: "no limit in the range"}[out['limited_by']]
        text = (f"Limit lateral acceleration {out['limit']:.3f} g: "
                f"{balance}.")
        if at is not None:
            text += (f"  At {out['a_y'][at]:.2f} g: understeer angle "
                     f"{out['understeer_angle'][at] * deg:+.3f} deg, grip "
                     f"used front {use[at][0] * 100:.0f} % / rear "
                     f"{use[at][1] * 100:.0f} %.")
        if ref is not None:
            text += f"  Reference limit {ref['limit']:.3f} g."
        if readouts is not None:
            f, r = readouts['front'], readouts['rear']
            share = f['roll_stiffness'] / (f['roll_stiffness']
                                           + r['roll_stiffness'])
            text += (f"  Ride frequency front {f['ride_frequency']:.2f} Hz,"
                     f" rear {r['ride_frequency']:.2f} Hz (rear / front "
                     f"{r['ride_frequency'] / f['ride_frequency']:.2f}); "
                     f"roll stiffness front {f['roll_stiffness']:.0f}, rear "
                     f"{r['roll_stiffness']:.0f} N m/deg (front share "
                     f"{share * 100:.0f} %);"
                     f" damping ratio bump / rebound front "
                     f"{f['damping_ratio_bump']:.2f} / "
                     f"{f['damping_ratio_rebound']:.2f}, rear "
                     f"{r['damping_ratio_bump']:.2f} / "
                     f"{r['damping_ratio_rebound']:.2f}.")
        self.status.setText(text)

    def show_longitudinal(self, out):
        brake, traction = out['brake'], out['traction']
        decel = list(brake['decel'])
        self.brake_plot.set_curves([
            ("front", decel, list(brake['use'][:, 0]),
             _plots.CURRENT_COLOR, False),
            ("rear", decel, list(brake['use'][:, 1]),
             _plots.PREVIOUS_COLOR, False),
            ("ideal front bias", decel, list(brake['ideal_bias']),
             (40, 150, 70), True)])
        k = min(range(len(decel)), key=lambda i: abs(decel[i]
                                                     - brake['limit']))
        b, d, f = out['braking'], out['driving'], out['formula']
        spin = {"front": "the front wheels spin first",
                "rear": "the rear wheels spin first",
                None: "no limit in the range"}[traction['spins']]
        self.status.setText(
            f"Braking with {out['brake_bias'] * 100:.0f} % front: limit "
            f"{brake['limit']:.3f} g, the {brake['locks'] or 'no'} axle "
            f"locks first; the ideal bias there is "
            f"{brake['ideal_bias'][k] * 100:.0f} % front.  Pitch "
            f"{b['pitch']:+.2f} deg/g (nose down +); dive "
            f"{b['travel'][0]:+.1f} mm/g front, {b['travel'][1]:+.1f} mm/g "
            f"rear (+ bump); anti-dive {b['anti'][0] * 100:.0f} % (RCVD "
            f"{f['anti_dive'] * 100:.0f} %), anti-lift "
            f"{b['anti'][1] * 100:.0f} % (RCVD {f['anti_lift'] * 100:.0f} "
            f"%).  Traction ({out['drive_split'] * 100:.0f} % front): "
            f"limit {traction['limit']:.3f} g, {spin}; pitch "
            f"{d['pitch']:+.2f} deg/g; squat {d['travel'][1]:+.1f} mm/g "
            f"rear, front {d['travel'][0]:+.1f} mm/g; anti-squat "
            f"{d['anti'][1] * 100:.0f} % (RCVD "
            f"{f['anti_squat'] * 100:.0f} %), front anti-lift "
            f"{d['anti'][0] * 100:.0f} % (RCVD "
            f"{f['anti_lift_drive'] * 100:.0f} %).")

    def show_vehicles(self, rows):
        self.vehicle.blockSignals(True)
        self.vehicle.clear()
        for stem, name in rows:
            self.vehicle.addItem(name, stem)
        self.vehicle.blockSignals(False)

    def show_steady(self, out):
        ss, cf = out['steady'], out['closed']
        ay = list(ss['a_y'])
        deg = 180.0 / 3.141592653589793
        self.roll_plot.set_curves([
            ("roll [deg]", ay, list(ss['roll'] * deg),
             _plots.CURRENT_COLOR, False),
            ("front load transfer [kN]", ay,
             list(ss['load_transfer'][:, 0] * 1.e-3),
             _plots.PREVIOUS_COLOR, False),
            ("rear load transfer [kN]", ay,
             list(ss['load_transfer'][:, 1] * 1.e-3), (40, 150, 70),
             False)])
        kus = out['understeer'] * deg
        balance = ("understeer" if kus > 0.0 else "oversteer")
        self.status.setText(
            f"{out['name']}: roll gradient {ss['roll_gradient']:.2f} deg/g "
            f"(roll center model {cf['roll_gradient']:.2f}); LLTD "
            f"{ss['lltd'] * 100:.1f} % front (roll center model "
            f"{cf['lltd'] * 100:.1f} %); roll centers "
            f"{cf['roll_center'][0] * 1.e3:.0f} / "
            f"{cf['roll_center'][1] * 1.e3:.0f} mm; roll steer "
            f"{ss['roll_steer'][0] * deg:+.3f} / "
            f"{ss['roll_steer'][1] * deg:+.3f} deg/g (front / rear, + into "
            f"the turn); understeer gradient {kus:+.2f} deg/g "
            f"({balance}).")

    def show_step(self, out):
        deg = 180.0 / 3.141592653589793
        t = list(out['time'])
        self.yaw_plot.set_curves([
            ("yaw rate", t, list(out['yaw_rate'] * deg),
             _plots.CURRENT_COLOR, False),
            ("bicycle model, steady", [t[0], t[-1]],
             [out['bicycle_yaw_rate'] * deg] * 2, _plots.PREVIOUS_COLOR,
             True)])
        st = out['steady']
        self.status.setText(
            f"Step steer at {st['speed'] * 3.6:.0f} km/h, front wheels "
            f"{out['delta'] * deg:+.3f} deg: steady yaw rate "
            f"{st['yaw_rate'] * deg:+.3f} deg/s (bicycle model "
            f"{out['bicycle_yaw_rate'] * deg:+.3f}), lateral acceleration "
            f"{st['lateral_acceleration'] / 9.81:+.3f} g, sideslip "
            f"{st['sideslip'] * deg:+.2f} deg."
            + ("" if out['plausible'] else
               "  NOT PLAUSIBLE: " + "; ".join(
                   c['message'] for c in out['checks']
                   if 'invalid' == c['level'])))


class AnalysisPanel(QWidget):
    """The vehicle analyses and the message list side by side.

    :param handlers: The app's callbacks by name (see
        :meth:`SuspensionApp._build_docks`).
    """

    def __init__(self, handlers, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        heading = QHBoxLayout()
        self.setStyleSheet(visual.WORKSPACE_STYLE)
        self.context = QLabel("Vehicle")
        font = self.context.font()
        font.setBold(True)
        self.context.setFont(font)
        heading.addWidget(self.context)
        heading.addStretch()
        self.reset_layout = QPushButton("Reset workspace")
        heading.addWidget(self.reset_layout)
        self.messages = QToolButton()
        self.messages.setText("Messages (0)")
        self.messages.setCheckable(True)
        heading.addWidget(self.messages)
        layout.addLayout(heading)
        splitter = QSplitter(Qt.Horizontal)
        self.vehicle = VehicleTab(handlers)
        for button in (self.vehicle.handling, self.vehicle.longitudinal,
                       self.vehicle.log_run):
            button.setProperty('primary', True)
        box = QGroupBox("Messages")
        box.setMinimumWidth(220)
        box.setMaximumWidth(320)
        self.warnings = _panel.WarningList()
        self.warnings.entries_changed.connect(self._show_message_count)
        QVBoxLayout(box).addWidget(self.warnings)
        self.messages.toggled.connect(box.setVisible)
        box.hide()
        splitter.addWidget(scrollable(self.vehicle))
        splitter.addWidget(box)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

    def _show_message_count(self, count, problems):
        text = f"Messages ({count})"
        if problems:
            text += f" - {problems} need attention"
            self.messages.setChecked(True)
        self.messages.setText(text)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
