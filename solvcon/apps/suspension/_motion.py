# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Synchronized vehicle motion, driver inputs and tire telemetry."""

import math

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import (
    QElapsedTimer, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal,
)
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPolygonF

from ._channels import WHEELS
from ._motion_traces import MotionTraces, WHEEL_COLORS
from ._timeline import RATES, Timeline

__all__ = ['MotionPlayer']

_MODEL = '#50dbc8'
_GPS = '#f6bc63'
_HEADING = '#f2f6ff'
_VELOCITY = '#fb85bd'
_UNKNOWN = '#aab8cc'
_ALERT = '#ff8074'
_DEG = '\N{DEGREE SIGN}'


def _pen(color, width=1.):
    pen = QPen(QColor(color), width)
    pen.setCosmetic(True)
    return pen


def _line(data):
    return QPolygonF([QPointF(x, -y) for x, y in zip(data['x'], data['y'])])


def _color(m, i, j):
    u = m['utilization'][i, j]
    if (not m['contact'][i, j] or math.isfinite(u) and u >= 1
            or ('saturation' in m and m['saturation'][i, j])):
        return _ALERT
    if not math.isfinite(u):
        return _UNKNOWN
    return _GPS if u >= .9 else _MODEL


class _Map(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(270, 212)
        self.setToolTip("Fixed axes: initial heading right, left turn up. "
                        "Grid: 2 m. Arrows show directions, not speeds.")
        self.motion: dict | None = None
        self.zoom = 1.
        self.mode = 'mbs'

    def load(self, motion, record, vehicle):
        self.index = 0
        self.motion = motion
        self.vehicle = vehicle
        self.model = _line(motion)
        self.bounds = self.model.boundingRect().adjusted(-2, -2, 2, 2)
        self.gps = QPolygonF()
        self.fixes = QPolygonF()
        if 'gps' in motion:
            self.gps = _line(record)
            self.bounds |= self.gps.boundingRect().adjusted(-2, -2, 2, 2)
            self.fixes = _line(motion['gps'])

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor('#101a29'))
            if self.motion is None:
                p.setPen(QColor(_UNKNOWN))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           'Run to replay')
                return
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            area = QRectF(self.rect()).adjusted(0, 24, 0, 0)
            if self.mode == 'overview':
                overview = area
            else:
                side = min(area.width(), area.height())
                scale = side * self.zoom / (3.6 * self.vehicle.wheelbase)
                path = self.fixes if self.mode == 'gps' else self.model
                self._paths(p, area, path.at(self.index), scale, True)
                overview = QRectF(8, 32, area.width() * .29,
                                  area.height() * .26)
                p.fillRect(overview, QColor('#233248'))
            fit = min((overview.width() - 12) / self.bounds.width(),
                      (overview.height() - 12) / self.bounds.height())
            self._paths(p, overview, self.bounds.center(), fit, False)

            x = 9
            font = p.font()
            font.setPixelSize(12)
            p.setFont(font)
            legend = [('MBS', _MODEL)]
            if self.gps:
                legend.append(('GPS', _GPS))
            if self.mode != 'overview':
                legend.extend([('Heading', _HEADING), ('Velocity', _VELOCITY)])
            for label, color in legend:
                p.setPen(QColor(color))
                p.drawText(x, 17, label)
                x += p.fontMetrics().horizontalAdvance(label) + 14

    def _paths(self, p, rect, center, scale, follow):
        p.save()
        p.setClipRect(rect)
        p.translate(rect.center())
        p.scale(scale, scale)
        p.translate(-center)
        if follow:
            p.setPen(_pen('#213249'))
            extent = p.clipBoundingRect()
            for x in range(2 * math.floor(extent.left() / 2),
                           math.ceil(extent.right()), 2):
                p.drawLine(QPointF(x, extent.top()),
                           QPointF(x, extent.bottom()))
            for y in range(2 * math.floor(extent.top() / 2),
                           math.ceil(extent.bottom()), 2):
                p.drawLine(QPointF(extent.left(), y),
                           QPointF(extent.right(), y))
        p.setPen(_pen(_MODEL, 2))
        p.drawPolyline(self.model)
        if self.gps:
            pen = _pen(_GPS, 2)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawPolyline(self.gps)
        p.save()
        p.translate(self.model.at(self.index))
        if follow:
            self._car(p)
        else:
            p.setPen(_pen(_HEADING))
            p.setBrush(QColor(_MODEL))
            p.drawEllipse(QPointF(), 4 / scale, 4 / scale)
        p.restore()
        if self.gps:
            p.setPen(_pen('#101a29'))
            p.setBrush(QColor(_GPS))
            p.drawEllipse(self.fixes.at(self.index), 4 / scale, 4 / scale)
        p.restore()

    def _car(self, p):
        vm, m, i = self.vehicle, self.motion, self.index
        if m is None:
            return
        p.rotate(-math.degrees(m['yaw'][i]))
        front = -vm.cg_x
        rear = front - vm.wheelbase
        half = (vm.track(True) + vm.track(False)) / 4

        def panel(x, y, length, width, color, radius=.08):
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(x, y, length, width), radius, radius)

        p.setPen(_pen(_MODEL, 1.5))
        panel(rear - .72, -half, vm.wheelbase + 1.44, 2 * half,
              '#216867', .4)
        panel(rear, -.77 * half, .87 * vm.wheelbase, 1.54 * half,
              '#102b39', .32)
        panel(rear + .22 * vm.wheelbase, -.7 * half, .42 * vm.wheelbase,
              1.4 * half, '#318b86', .16)
        for j, x in enumerate((front, rear)):
            axle = vm.front if j == 0 else vm.rear
            r = axle.wheel_radius
            for k, sign in enumerate((-1, 1)):
                wheel = 2 * j + k
                p.setPen(Qt.PenStyle.NoPen)
                panel(x + (.52 if j == 0 else -.64), sign * half * .6 - .12,
                      .12, .24, _HEADING if j == 0 else _ALERT)
                p.save()
                p.translate(x, sign * vm.track(j == 0) / 2)
                p.rotate(-math.degrees(m['wheel_angle'][i, wheel]))
                p.setPen(_pen(_color(m, i, wheel), 2))
                panel(-r, -.145, 2 * r, .29, '#080f19', .05)
                p.drawLine(QPointF(-.7 * r, 0), QPointF(2.2 * r, 0))
                for y in (-.055, .055):
                    p.drawLine(QPointF(1.9 * r, y), QPointF(2.2 * r, 0))
                p.restore()

        for angle, color, length in (
                (0, _HEADING, front + 1.15),
                (m['sideslip'][i], _VELOCITY, front + 1.8)):
            if not math.isfinite(angle):
                continue
            p.rotate(-math.degrees(angle))
            p.setPen(_pen(color, 4 if color == _HEADING else 2))
            p.drawLine(QPointF(), QPointF(length, 0))
            for y in (-.12, .12):
                p.drawLine(QPointF(length - .24, y), QPointF(length, 0))


class _Slip(W.QWidget):
    """Signed slip scale with positive angles on the left."""

    def __init__(self):
        super().__init__()
        self.angle: float | None = None
        self.setFixedHeight(9)
        self.setToolTip('Slip angle: +15 degrees left to -15 degrees right')

    def paintEvent(self, event):
        with QPainter(self) as p:
            mid = self.width() / 2
            p.setPen(_pen(_UNKNOWN))
            p.drawLine(0, 4, self.width(), 4)
            p.drawLine(QPointF(mid, 0), QPointF(mid, 9))
            if self.angle is not None:
                x = mid - (mid - 3) * max(-1, min(1, self.angle / 15))
                p.setBrush(QColor(_HEADING))
                p.drawEllipse(QPointF(x, 4), 3, 3)


class _ForceCircle(W.QWidget):
    """Tire forces divided by their respective load-dependent peaks."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(66, 66)
        self.setToolTip("Force / model peak on each tire axis.\n"
                        "Up: drive. Down: brake. Left: leftward force.\n"
                        "The ring is 100% of the model force ellipse.")
        self.vector = None

    def show_frame(self, m, i, j, color):
        self.vector = None
        if m['contact'][i, j] and 'fx_limit' in m and 'fy_limit' in m:
            lx, ly = m['fx_limit'][i, j], m['fy_limit'][i, j]
            if 0 < lx < math.inf and 0 < ly < math.inf:
                x = -m['fy'][i, j] / ly
                y = -m['fx'][i, j] / lx
                if math.isfinite(x) and math.isfinite(y):
                    self.vector = QPointF(x, y)
                    self.color = color
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.translate(self.rect().center())
            p.setPen(_pen('#70859d'))
            p.setBrush(QColor('#101a29'))
            p.drawEllipse(QPointF(), 27, 27)
            p.setPen(_pen('#455b73'))
            p.drawLine(-27, 0, 27, 0)
            p.drawLine(0, -27, 0, 27)
            if self.vector is None:
                p.setPen(QColor(_UNKNOWN))
                p.drawText(QRectF(-22, -11, 44, 22),
                           Qt.AlignmentFlag.AlignCenter, 'N/A')
                return
            tip = self.vector * 27
            p.setPen(_pen(self.color, 2))
            p.drawLine(QPointF(), tip)
            p.setBrush(QColor(self.color))
            p.drawEllipse(tip, 3.5, 3.5)


class _Tire(W.QFrame):
    def __init__(self, name, color):
        super().__init__()
        self.name = name
        self.color = None
        self.setMinimumWidth(188)
        self.setToolTip("Slip: patch velocity angle relative to the wheel, "
                        "positive left. Ratio: model longitudinal slip.\n"
                        "Fz: load. Fx: positive drive. Fy: positive left.\n"
                        "SAT: lateral curve at or past peak. LOCK / SPIN: "
                        "braking / drive request at the model limit.")
        box = W.QVBoxLayout(self)
        box.setContentsMargins(9, 7, 9, 7)
        box.setSpacing(3)
        self.title = W.QLabel()
        policy = W.QSizePolicy.Policy
        self.title.setSizePolicy(policy.Ignored, policy.Fixed)
        self.bar = W.QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        self.slip = _Slip()
        self.values = W.QLabel()
        self.values.setSizePolicy(policy.Ignored, policy.Fixed)
        self.force = _ForceCircle()
        box.addWidget(self.title)
        box.addWidget(self.bar)
        row = W.QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(self.values, 1)
        row.addWidget(self.force)
        box.addLayout(row, 1)
        box.addWidget(self.slip)
        self.setStyleSheet(
            'QFrame {background: #1d2b40; color: #eef3ff;}'
            'QLabel {font-size: 13px;}'
            f'QFrame#tire {{border-top: 2px solid {color};}}')
        self.setObjectName('tire')

    def show_frame(self, m, i, j, speed=None):
        u = m['utilization'][i, j]
        contact = m['contact'][i, j]
        known = contact and math.isfinite(u)
        color = _color(m, i, j)
        status = f'{u:.0%}' if known else ('N/A' if contact else 'LIFT')
        if known and .995 <= u < 1:
            status = '<100%'
        ratio = m['slip_ratio'][i, j] if 'slip_ratio' in m else np.nan
        if contact and abs(ratio) >= 1:
            status += ' LOCK' if ratio < 0 else ' SPIN'
        elif contact and 'saturation' in m and m['saturation'][i, j]:
            status += ' SAT'
        wheel = math.degrees(m['wheel_angle'][i, j])
        self.title.setText(f'{self.name}   {status}   {wheel:+.1f}{_DEG}')
        if color != self.color:
            self.color = color
            self.title.setStyleSheet(f'color: {color}; font-weight: bold')
            self.bar.setStyleSheet(
                'QProgressBar {background: #0e1726; border: none;}'
                f'QProgressBar::chunk {{background: {color};}}')
        self.bar.setValue(round(100 * min(1, max(0, u))) if known else 0)
        self.force.show_frame(m, i, j, color)
        slip = math.degrees(m['slip_angle'][i, j])
        self.slip.angle = slip if contact and math.isfinite(slip) else None
        self.slip.update()
        text = f'{slip:+.1f}{_DEG}' if self.slip.angle is not None else 'N/A'
        longitudinal = (f'{ratio:+.1%}' if contact and math.isfinite(ratio)
                        else 'N/A')
        logged = ''
        if speed is not None:
            value = f'{speed:.1f}' if math.isfinite(speed) else '--'
            logged = f'\nLog {value} km/h'
        self.values.setText(
            f"Slip  {text}\nRatio  {longitudinal}\n"
            f"Fz  {m['loads'][i, j]:.0f} N\n"
            f"Fx  {m['fx'][i, j]:+.0f} N\nFy  {m['fy'][i, j]:+.0f} N"
            + logged)


class MotionPlayer(W.QWidget):
    """Follow a simulated CG in fixed world axes, with left pointing up."""

    time_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = self.result = self.mgr = self.shell = None
        self.inputs = {}
        self.assumed = {}
        self.timeline = Timeline()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.clock = QElapsedTimer()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.readout = W.QLabel()
        self.readout.setWordWrap(True)
        self.readout.setStyleSheet('font-weight: bold;')
        layout.addWidget(self.readout)
        self.driver = W.QLabel()
        self.driver.setWordWrap(True)
        layout.addWidget(self.driver)
        self.body = W.QHBoxLayout()
        layout.addLayout(self.body, 1)
        self.view = _Map()
        self.body.addWidget(self.view, 1)
        grid = W.QGridLayout()
        self.body.addLayout(grid)
        self.tires = [_Tire(name, color)
                      for name, color in zip(WHEELS, WHEEL_COLORS)]
        for i, tire in enumerate(self.tires):
            grid.addWidget(tire, i // 2, i % 2)
        self.traces = MotionTraces()
        self.traces.seeked.connect(self.seek)
        layout.addWidget(self.traces)
        note = W.QLabel('Model force ellipse: amber from 90%, red at 100%, '
                        'LIFT, LOCK, SPIN or lateral peak (SAT). '
                        'Actual grip reserve is unknown.')
        note.setWordWrap(True)
        layout.addWidget(note)
        events = W.QHBoxLayout()
        layout.addLayout(events)
        self.peaks = W.QComboBox()
        self.peaks.activated.connect(self._jump)
        events.addWidget(W.QLabel("Jump to"))
        events.addWidget(self.peaks, 1)
        self.three_d = W.QCheckBox("Show 3D")
        self.three_d.setChecked(True)
        self.three_d.toggled.connect(self._show_scene)
        self.three_d.hide()
        events.addWidget(self.three_d)

        row = W.QHBoxLayout()
        layout.addLayout(row)
        self.play = W.QPushButton('Play')
        self.play.setAutoDefault(False)
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle)
        self.play.setShortcut(QKeySequence(Qt.Key.Key_Space))
        self.slider = W.QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName('Motion frame')
        self.slider.sliderPressed.connect(lambda: self.play.setChecked(False))
        self.slider.actionTriggered.connect(
            lambda: self.play.setChecked(False))
        self.slider.valueChanged.connect(self._scrub)
        self.stamp = W.QLabel()
        self.rate = W.QComboBox()
        for rate in RATES:
            self.rate.addItem(f'{rate:g}x', rate)
        self.rate.setCurrentIndex(RATES.index(1.))
        self.rate.currentIndexChanged.connect(self._restart)
        self.rate.setAccessibleName('Playback speed')
        self.map_mode = W.QComboBox()
        self.map_mode.setAccessibleName('2D map view')
        self.map_mode.setToolTip(
            'Center on the model or the recorded GPS marker, or fit both '
            'paths. The 3D pose and tire forces always show the model.')
        self.map_mode.currentIndexChanged.connect(self._map_mode)
        self.zoom = W.QComboBox()
        for zoom in (.05, .1, .25, .5, 1., 1.5):
            self.zoom.addItem(f'{zoom:.0%}', zoom)
        self.zoom.setCurrentIndex(self.zoom.findData(1.))
        self.zoom.currentIndexChanged.connect(self._zoom)
        for control in (self.play, self.slider, self.stamp, self.rate,
                        self.map_mode, W.QLabel('Zoom'), self.zoom):
            row.addWidget(control)
        self.clear()

    def enable_3d(self, mgr, shell=None):
        """Use the app's renderer and the selected vehicle's body surface."""
        self.mgr, self.shell = mgr, shell

    def _show_scene(self, shown):
        if not shown:
            if self.scene is not None:
                self.scene.hide()
            return
        if self.result is None or self.mgr is None:
            return
        if self.scene is None:
            from ._motion_scene import MotionScene
            self.scene = MotionScene(self.mgr, self)
            self.body.insertWidget(1, self.scene, 1)
        if self.scene.result is not self.result:
            self.scene.set_run(self.result, self.shell)
        self.scene.set_time(self.timeline.times[self.timeline.index])
        self.scene.show()

    def clear(self):
        self.play.setChecked(False)
        self.three_d.hide()
        if self.scene is not None:
            self.scene.clear()
        self.result = None
        self.inputs = {}
        self.assumed = {}
        self.traces.clear()
        self.peaks.clear()
        self.timeline.set_times(())
        self.view.motion = None
        self.map_mode.clear()
        self.view.model = self.view.gps = self.view.fixes = QPolygonF()
        self.view.update()
        self.readout.clear()
        self.driver.clear()
        self.stamp.clear()
        self.slider.setRange(0, 0)
        for tire in self.tires:
            tire.title.setText(tire.name)
            tire.bar.reset()
            tire.slip.angle = None
            tire.slip.update()
            tire.force.vector = None
            tire.force.update()
            tire.values.clear()
        self.setEnabled(False)

    def set_run(self, result, record, vehicle):
        self.clear()
        motion = result['motion']
        if not len(motion['time']):
            return
        self.map_mode.addItem('Follow MBS', 'mbs')
        if record and 'x' in record and 'y' in record:
            stamps = record['inputs']['time']
            gps = {k: np.interp(motion['time'], stamps, record[k])
                   for k in ('x', 'y')}
            gap = np.hypot(gps['x'] - motion['x'], gps['y'] - motion['y'])
            motion = dict(motion, gps=gps, gps_separation=gap)
            self.map_mode.addItem('Follow GPS', 'gps')
        self.map_mode.addItem('Overview', 'overview')
        self.view.load(motion, record, vehicle)
        self.traces.set_run(motion, record)
        self.inputs = (record or {}).get('inputs', {})
        self.assumed = (record or {}).get('assumed', {})
        self.timeline.set_times(motion['time'])
        if self.mgr is not None and 'poses' in result:
            self.result = result
            self.three_d.show()
            self._show_scene(self.three_d.isChecked())
        self._events(motion)
        self.slider.setMaximum(self.timeline.last)
        self.play.setEnabled(self.timeline.count > 1)
        self.setEnabled(True)
        self.set_time(self.timeline.time)

    def _events(self, m):
        self.peaks.addItem("Start", 0.)
        events = []

        def add(label, index):
            t = float(m['time'][index])
            events.append((t, label))

        for j, tire in enumerate(self.tires):
            u = m['utilization'][:, j]
            valid = np.isfinite(u) & m['contact'][:, j]
            if valid.any():
                k = np.argmax(np.where(valid, u, -np.inf))
                add(f"{tire.name} peak {u[k]:.1%}", k)
            states = {'90%': valid & (u >= .9),
                      'lift': ~m['contact'][:, j]}
            if 'slip_ratio' in m:
                ratio = m['slip_ratio'][:, j]
                states['lock'] = ratio <= -1
                states['spin'] = ratio >= 1
            if 'saturation' in m:
                peak = m['saturation'][:, j]
                if 'slip_ratio' in m:
                    peak = peak & (abs(m['slip_ratio'][:, j]) < 1)
                states['lateral peak'] = peak
            for label, mask in states.items():
                indices = np.flatnonzero(mask)
                if len(indices):
                    add(f"{tire.name} first {label}", indices[0])
        add("Largest sideslip", np.argmax(np.abs(m['sideslip'])))
        add("Largest yaw rate", np.argmax(np.abs(m['yaw_rate'])))
        if 'gps_separation' in m:
            add("Largest GPS separation", np.argmax(m['gps_separation']))
        for t, label in sorted(events):
            self.peaks.addItem(f"{t:.3f} s   {label}", t)

    def _jump(self, index):
        self.seek(self.peaks.itemData(index))

    def seek(self, seconds):
        self.play.setChecked(False)
        self.set_time(seconds)

    def set_time(self, seconds):
        """Display the sample nearest the requested run time in seconds."""
        if not self.timeline.count:
            return
        self._display(self.timeline.seek(seconds))
        self._restart()

    def _display(self, i):
        with QSignalBlocker(self.slider):
            self.slider.setValue(i)
        m = self.view.motion
        if m is None:
            return
        now = float(m['time'][i])
        self.stamp.setText(f"{now:.3f} / {m['time'][-1]:.3f} s")
        angles = [f"{label} {math.degrees(m[key][i]):+.1f}{_DEG}{unit}"
                  for label, key, unit in (
                      ('Yaw', 'yaw', ''), ('Yaw rate', 'yaw_rate', '/s'),
                      ('Sideslip', 'sideslip', ''), ('Roll', 'roll', ''),
                      ('Pitch', 'pitch', ''))]
        self.readout.setText('   |   '.join(
            [f"{3.6 * m['speed'][i]:.1f} km/h"] + angles))
        controls = []
        for key, label in (('steering', 'Steering wheel'), ('drive', 'Drive'),
                           ('brake', 'Brake')):
            if key in self.inputs:
                value = np.interp(now, self.inputs['time'], self.inputs[key])
                text = (f'{math.degrees(value):+.1f}{_DEG}'
                        if key == 'steering' else f'{value:.1%}')
                if self.assumed.get(key):
                    text += ' (assumed)'
                controls.append(f'{label} {text}')
        if 'gps_separation' in m:
            controls.append(f"GPS separation {m['gps_separation'][i]:.2f} m")
        self.driver.setText('   |   '.join(controls))
        self.driver.setVisible(bool(controls))
        self.view.index = i
        self.traces.set_time(now)
        for j, tire in enumerate(self.tires):
            tire.show_frame(m, i, j, self.traces.wheel_speeds[j])
        if self.scene is not None and self.three_d.isChecked():
            self.scene.set_time(now)
        self.view.update()
        self.time_changed.emit(now)

    def _scrub(self, index):
        if self.timeline.count:
            self.set_time(self.timeline.times[index])

    def _zoom(self):
        self.view.zoom = self.zoom.currentData()
        self.view.update()

    def _map_mode(self):
        self.view.mode = self.map_mode.currentData() or 'mbs'
        self.zoom.setEnabled(self.view.mode != 'overview')
        self.view.update()

    def _toggle(self, playing):
        self.play.setText('Pause' if playing else 'Play')
        if playing:
            if self.timeline.index == self.timeline.last:
                self.set_time(self.timeline.times[0])
            self._restart()
            self.timer.start(20)
        else:
            self.timer.stop()

    def _restart(self):
        self.start_time = self.timeline.time
        self.clock.start()

    def _tick(self):
        if not self.timeline.count:
            return
        seconds = self.clock.nsecsElapsed() * 1e-9
        target = self.start_time + seconds * self.rate.currentData()
        index = self.timeline.seek(target)
        if index != self.view.index:
            self._display(index)
        if index == self.timeline.last:
            self.play.setChecked(False)

    def hideEvent(self, event):
        self.play.setChecked(False)
        super().hideEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
