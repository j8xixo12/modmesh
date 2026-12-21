# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Embedded vehicle playback with fixed world axes."""

import math

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtGui import QColor, QPalette

from ...multibody.suspension import car
from . import _navigation, _scene, _view


def _slips(motion, index):
    angles = motion.get('patch_angle')
    loads = motion.get('loads')
    contact = motion.get('contact')
    if angles is None or loads is None or contact is None:
        return (None,) * 4
    return tuple(angle if loaded and 0 < load < math.inf
                 and math.isfinite(angle) else None
                 for angle, load, loaded in zip(
                     angles[index], loads[index], contact[index]))


def _schematic(geometries):
    """Faceted body in design mm, leaving the four wheels exposed."""
    centers = np.array([g.origin('upright') for g in geometries],
                       dtype='float64')
    rear = centers[:, 0].min()
    length = np.ptp(centers[:, 0])
    half = np.ptp(centers[:, 1]) * .5
    radius = np.mean([g.wheel_sizes()[0] for g in geometries])
    road = centers[:, 2].mean() - radius
    rings = []
    for station, width, shoulder, roof in (
            (-.18, .57, 1.60, 1.72), (-.13, .72, 1.82, 1.98),
            (.12, .72, 1.82, 2.08), (.24, .94, 1.96, 3.08),
            (.31, .96, 1.96, 3.32), (.52, .96, 1.89, 3.26),
            (.73, .94, 1.72, 2.11), (.84, .70, 1.58, 1.95),
            (1.09, .65, 1.27, 1.55), (1.22, .48, .83, 1.05)):
        x = rear + station * length
        cross = [(.81, .37), (1., .63), (1., shoulder * .93),
                 (.91, shoulder), (.69, roof * .97), (.55, roof)]
        section = cross + [(-y, z) for y, z in reversed(cross)]
        rings.append([(x, half * width * y, road + z * radius)
                      for y, z in section])
    triangles = []
    for a, b in zip(rings, rings[1:]):
        for k in range(len(a)):
            triangles.extend(((a[k - 1], a[k], b[k]),
                              (a[k - 1], b[k], b[k - 1])))
    for face in (rings[0][::-1], rings[-1]):
        center = np.mean(face, axis=0)
        for k in range(len(face)):
            triangles.append((center, face[k - 1], face[k]))
    points = np.array(triangles, dtype='float32')
    normals = np.cross(points[:, 1] - points[:, 0],
                       points[:, 2] - points[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    faces = np.arange(points.size // 3, dtype='uint32').reshape(-1, 3)
    return points.reshape(-1, 3), np.repeat(normals, 3, axis=0), faces


class MotionScene(QtWidgets.QWidget):
    def __init__(self, mgr, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.top = QtWidgets.QToolButton()
        self.iso = QtWidgets.QToolButton()
        for button, name in ((self.top, 'Top'), (self.iso, 'Iso')):
            button.setText(name)
            button.clicked.connect(
                lambda checked, key=name.lower(): self.set_view(key))
            row.addWidget(button)
        self.body = QtWidgets.QToolButton()
        self.body.setText("Body")
        self.body.setCheckable(True)
        self.body.setChecked(True)
        row.addWidget(self.body)
        self.slip = QtWidgets.QToolButton()
        self.slip.setText("Slip")
        self.slip.setCheckable(True)
        self.slip.setToolTip(
            "Amber: tire heading. Pink dot: modeled travel direction at "
            "each loaded tire.\nTop shows true angles. For forward motion, "
            "the angle from amber to pink is lateral slip (+ left).")
        row.addWidget(self.slip)
        self.angles = QtWidgets.QLabel()
        self.angles.setStyleSheet("font-size: 12px;")
        self.angles.setToolTip("Front tire angles including toe (+ left)")
        row.addWidget(self.angles, 1)

        self.view = _view.CornerView(mgr)
        self.pane = self.view.embed(layout)
        palette = self.pane.handle.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor('#101a29'))
        self.pane.handle.setPalette(palette)
        self.body.toggled.connect(self.view.set_body_visible)
        self.slip.toggled.connect(self._show_pose)
        self.pane.handle.setMinimumSize(230, 150)
        self.pane.widget.showAxis(False)
        self.camera = 'iso'
        self.result = None
        self.clear()

    def clear(self):
        if not self.view.is_open:
            return
        if self.result is not None:
            self.view.clear_scene()
        self.result = self.index = self.yaw = None
        self.geometries = []
        self.angles.clear()
        self.hide()

    def set_run(self, result, shell=None):
        self.clear()
        self.result = result
        self.geometries = _scene.vehicle_geometries(result['models'])
        if shell is None:
            self.body.setToolTip("Show the schematic body")
            self.view.SHELL_LOOK = ((.07, .63, .65), .94)
            shell = _schematic(self.geometries)
        else:
            self.body.setToolTip("Show the imported body")
            self.view.SHELL_LOOK = ((.75, .10, .12), .82)
        self.view.set_shell(shell)
        self.view.build(self.geometries, aim=False)
        self._center, self._radius = self.view._scene_target()
        extent = np.linalg.norm(shell[0] - self._center, axis=1)
        # Frame the guides for every heading without moving the camera.
        trail = self.pane.guides.TRAIL * _scene.MM
        guides = max(np.linalg.norm(g.origin('upright') - self._center)
                     + trail * g.model.wheel_radius
                     for g in self.geometries)
        self._radius = max(self._radius, extent.max(), guides)
        self.set_time(result['pose_times'][0])
        self.set_view(self.camera)
        self.show()

    def set_view(self, name):
        self.camera = name
        if self.result is None:
            return
        distance = self.view._fit_distance(self.pane, self._radius * 1.02)
        if name == 'top':
            state = _navigation.make_state(
                self._center + [0., 0., distance], self._center, [0., 1., 0.])
        else:
            state = _navigation.state_for_direction(
                (-.28, -1., 1.15), self._center, distance)
        self.pane.set_state(state)
        self.view._watch_camera()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.set_view(self.camera)

    def set_time(self, seconds):
        if self.result is None or not self.view.is_open:
            return
        times = self.result['pose_times']
        i = min(int(np.searchsorted(times, seconds)), len(times) - 1)
        if i and seconds - times[i - 1] <= times[i] - seconds:
            i -= 1
        motion = self.result['motion']
        yaw = float(np.interp(seconds, motion['time'], motion['yaw']))
        if (i, yaw) == (self.index, self.yaw):
            return
        self.index, self.yaw = i, yaw
        self._show_pose()

    def _show_pose(self):
        if (self.index is None or self.result is None or self.yaw is None
                or not self.view.is_open):
            return
        i, yaw = self.index, self.yaw
        pose = _scene.vehicle_view_pose(self.result['poses'][i])
        slip = self.slip.isChecked()
        wheels = self.geometries if slip else self.geometries[:2]
        steps = list(_scene.tire_directions(wheels, pose))
        left, right = (math.degrees(math.atan2(v[1], v[0]))
                       for _, v in steps[:2])
        self.angles.setText(f"FL {left:+.2f} deg\nFR {right:+.2f} deg")

        # Follow poses remove yaw. Restore it about the framing center so
        # that the car turns in place even with an off-center design origin.
        turn = (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
        rotation = _scene.rotation(turn)
        shift = self._center - rotation @ self._center
        world = {name: (rotation @ pos + shift / _scene.MM,
                        car._quat_mul(turn, quat))
                 for name, (pos, quat) in pose.items()}
        self.pane.guides.forward = rotation[:, 0]
        directions = tuple((rotation @ center + shift, rotation @ step)
                           for center, step in steps)
        self.pane.guides.slips = (
            _slips(self.result['motion'], i) if slip else ())
        self.view.show_pose(self.geometries, world, directions=directions)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
