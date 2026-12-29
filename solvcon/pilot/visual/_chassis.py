# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Render a chassis-centered schematic from a four-wheel vehicle sample.

Coordinates use X forward, Y left, Z up. Body sections specify longitudinal
position, half-width and deck height.
"""

import dataclasses
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout,
    QWidget,
)


_CAMERA = (0.8, -0.6)
_ELEVATION = math.radians(28)
_HEADING = "#56e8c5"
_LINK = "#e2b174"
_LOAD_SCALE_N = 6000
_TIRE_RADIUS = 0.30
_TIRE_HALF_WIDTH = 0.105
_RING = tuple((math.cos(index * math.tau / 12),
               math.sin(index * math.tau / 12))
              for index in range(12))

_BODY = (
    (-1.82, 0.44, 0.14), (-1.27, 0.58, 0.26), (-0.61, 0.58, 0.29),
    (0.35, 0.57, 0.32), (1.27, 0.55, 0.20), (1.78, 0.43, 0.10),
)


def _number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    return None


def _items(value, size):
    try:
        if len(value) == size:
            return tuple(value)
    except TypeError:
        pass
    return (None,) * size


def _numbers(value, size):
    return tuple(map(_number, _items(value, size)))


def _rotation(roll, pitch, yaw):
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)

    def rotate(pos_x, pos_y, pos_z):
        # Body to world: Rz(yaw) Ry(pitch) Rx(roll).
        pos_y, pos_z = cr * pos_y - sr * pos_z, sr * pos_y + cr * pos_z
        pos_x, pos_z = cp * pos_x + sp * pos_z, -sp * pos_x + cp * pos_z
        return cy * pos_x - sy * pos_y, sy * pos_x + cy * pos_y, pos_z

    return rotate


def _offset(origin, vector):
    return tuple(base + delta
                 for base, delta in zip(origin, vector, strict=True))


def _load_kn(load):
    return "--" if load is None else f"{load / 1e3:.2f}"


@dataclasses.dataclass(frozen=True)
class _Wheel:
    center: tuple | None
    heading: float | None
    travel: float | None
    load: float | None


def _wheels(snapshot):
    origin = _numbers(snapshot.get("position"), 3)
    centers = _items(snapshot.get("centers"), 4)
    headings = _numbers(snapshot.get("heading"), 4)
    travel = _numbers(snapshot.get("travel"), 4)
    loads = _numbers(snapshot.get("fz"), 4)
    for center, heading, bump, load in zip(
            centers, headings, travel, loads, strict=True):
        center = _numbers(center, 3)
        relative = None
        if None not in center and None not in origin:
            relative = tuple(pos - base for pos, base in zip(center, origin))
        yield _Wheel(relative, heading, bump, load)


class _Scene(QWidget):
    def __init__(self, corners):
        super().__init__()
        self.corners = tuple(corners)
        self.setMinimumSize(295, 195)
        self.attitude = (None, None, None)
        self.wheels = ()
        self.show_body = True
        self.azimuth = math.atan2(_CAMERA[1], _CAMERA[0])
        self.elevation = _ELEVATION
        self._drag_pos = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            self.azimuth += delta.x() * 0.01
            self.elevation = max(
                -math.pi / 2 + 0.05,
                min(math.pi / 2 - 0.05, self.elevation + delta.y() * 0.01))
            self.update()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.azimuth = math.atan2(_CAMERA[1], _CAMERA[0])
            self.elevation = _ELEVATION
            self._drag_pos = None
            self.update()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def labels(self, project):
        projected = [(f"{name}  {_load_kn(wheel.load)} kN",
                      project(wheel.center))
                     for name, wheel in zip(self.corners, self.wheels)
                     if wheel.center is not None]
        projected.sort(key=lambda pair: pair[1].y())
        metrics = self.fontMetrics()
        height = metrics.height() + 6
        rows = []
        for group, top in ((projected[:2], 8),
                           (projected[2:], self.height() - height - 8)):
            group.sort(key=lambda pair: pair[1].x())
            for index, (text, point) in enumerate(group):
                width = metrics.horizontalAdvance(text) + 16
                left, right = 8, self.width() - width - 8
                if len(group) == 2:
                    if index == 0:
                        right = self.width() / 2 - width - 4
                    else:
                        left = self.width() / 2 + 4
                pos_x = max(left, min(right, point.x() - width / 2))
                rows.append((text, point, QRectF(pos_x, top, width, height)))
        return rows

    def _draw_labels(self, painter, project):
        rows = self.labels(project)
        painter.setPen(QPen(QColor("#a4bbcc"), 1))
        for _, point, box in rows:
            painter.drawLine(point, box.center())
        for text, _, box in rows:
            painter.setPen(QPen(QColor("#64839c"), 1))
            painter.setBrush(QColor("#23394c"))
            painter.drawRoundedRect(box, 5, 5)
            painter.setPen(QColor("#f3f8fc"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event):
        margin = 0 if self.show_body else self.fontMetrics().height() + 20
        scale = min(self.width() / 4.8, (self.height() - 2 * margin) / 4)
        cx, cy = self.width() / 2, self.height() / 2 - 0.15 * scale
        camera = (math.cos(self.azimuth), math.sin(self.azimuth))
        slope, rise = math.sin(self.elevation), math.cos(self.elevation)
        faces = []

        def project(vertex):
            pos_x, pos_y, pos_z = vertex
            forward = camera[0] * pos_x + camera[1] * pos_y
            across = -camera[1] * pos_x + camera[0] * pos_y
            return QPointF(cx + across * scale,
                           cy + (slope * forward - rise * pos_z) * scale)

        def depth(vertex):
            pos_x, pos_y, pos_z = vertex
            return (rise * (camera[0] * pos_x + camera[1] * pos_y)
                    + slope * pos_z)

        def face(color, *vertices):
            faces.append((sum(map(depth, vertices)) / len(vertices),
                          color, vertices))

        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("#18232e"))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for index in range(-2, 3):
                painter.setPen(QPen(QColor(
                    "#405568" if index == 0 else "#2a3b4c"), 1))
                painter.drawLine(project((-2, index, -0.82)),
                                 project((2, index, -0.82)))
                painter.drawLine(project((index, -2, -0.82)),
                                 project((index, 2, -0.82)))
            if None in self.attitude:
                return

            rotate = _rotation(*self.attitude)
            if self.show_body:
                self._body(rotate, face)
            for index, wheel in enumerate(self.wheels):
                if wheel.center is not None:
                    self._wheel(index, wheel, rotate, face)

            for _, color, vertices in sorted(faces, key=lambda item: item[0]):
                points = [project(vertex) for vertex in vertices]
                if len(points) == 1:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(color))
                    painter.drawEllipse(points[0], 2.8, 2.8)
                elif len(points) == 2:
                    painter.setPen(QPen(QColor(color), 2))
                    painter.drawLine(*points)
                else:
                    painter.setPen(QPen(QColor("#18232e"), 0.7))
                    painter.setBrush(QColor(color))
                    painter.drawPolygon(QPolygonF(points))
            if not self.show_body:
                self._draw_labels(painter, project)

    @staticmethod
    def _body(rotate, face):
        sections = [
            (rotate(pos_x, -width, -0.18), rotate(pos_x, width, -0.18),
             rotate(pos_x, -width, height), rotate(pos_x, width, height))
            for pos_x, width, height in _BODY
        ]
        deck = ("#6d99b5", "#7faac2", "#253645", "#87b4ca", "#719eb9")
        for (right_low, left_low, right_top, left_top), (
                next_right_low, next_left_low, next_right_top, next_left_top
        ), color in zip(
                sections[:-1], sections[1:], deck, strict=True):
            face(color, right_top, next_right_top, next_left_top, left_top)
            face("#456681", right_low, next_right_low, next_right_top,
                 right_top)
            face("#456681", left_low, next_left_low, next_left_top, left_top)
        for right_low, left_low, right_top, left_top in (
                sections[0], sections[-1]):
            face("#52788e", right_low, right_top, left_top, left_low)

        face("#afccda", rotate(0.35, -0.50, 0.32),
             rotate(0.16, -0.43, 0.58), rotate(0.16, 0.43, 0.58),
             rotate(0.35, 0.50, 0.32))
        for side in (-1, 1):
            face("#edf4fa", rotate(1.783, side * 0.23, 0.04),
                 rotate(1.783, side * 0.39, 0.04))

    @staticmethod
    def _wheel(index, wheel, rotate, face):
        side = 1 if index % 2 == 0 else -1
        axle = 1.15 if index < 2 else -1.16
        face(_LINK, rotate(axle, side * 0.42, 0.03), wheel.center)
        if wheel.heading is None:
            face(_LINK, wheel.center)
            return

        cosine, sine = math.cos(wheel.heading), math.sin(wheel.heading)

        def point(pos_x, pos_y, pos_z):
            vector = rotate(cosine * pos_x - sine * pos_y,
                            sine * pos_x + cosine * pos_y, pos_z)
            return _offset(wheel.center, vector)

        outer, inner = (
            [point(_TIRE_RADIUS * pos_x, pos_y, _TIRE_RADIUS * pos_z)
             for pos_x, pos_z in _RING]
            for pos_y in (side * _TIRE_HALF_WIDTH, -side * _TIRE_HALF_WIDTH)
        )
        face("#506271", *outer)
        face("#374958", *inner)
        for ring_index in range(len(_RING)):
            face("#283746", outer[ring_index - 1], outer[ring_index],
                 inner[ring_index], inner[ring_index - 1])
        face(_LINK, point(0, side * (_TIRE_HALF_WIDTH + 0.005), 0))
        # Lift the heading tick clear of the tread.
        height = _TIRE_RADIUS + 0.035
        face(_HEADING, point(-0.18, 0, height), point(0.24, 0, height))
        face(_HEADING, point(0.24, 0, height))


class ChassisView(QWidget):
    """Render a synchronized pose, travel and wheel load display.

    Positions are world XYZ in m. The body angles are roll, pitch and yaw
    in rad. Wheel heading in rad is relative to the body. Suspension travel
    in m is positive in bump. Wheel load is the normal force in N.
    """

    def __init__(self, corners):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.attitude = QLabel("Waiting for chassis pose")
        layout.addWidget(self.attitude)
        self.scene = _Scene(corners)
        self.scene.setToolTip(
            "Drag to orbit; double-click to reset. Hide the body for loads.")
        layout.addWidget(self.scene, 1)
        controls = QHBoxLayout()
        self.key = QLabel("Cyan: heading   |   Amber: suspension")
        self.key.setObjectName("caption")
        controls.addWidget(self.key, 1)
        self.body_visible = QCheckBox("Show body")
        self.body_visible.setChecked(True)
        self.body_visible.toggled.connect(self._set_body_visible)
        controls.addWidget(self.body_visible)
        layout.addLayout(controls)

        caption = QLabel("TRAVEL (mm) / LOAD (kN)")
        caption.setObjectName("caption")
        caption.setToolTip("Positive travel is bump; load bars span 0-6 kN.")
        layout.addWidget(caption)
        groups = QGridLayout()
        layout.addLayout(groups)
        self.readouts = []
        for col, name in enumerate(self.scene.corners):
            label, value = QLabel(name), QLabel("-- / --")
            label.setObjectName("caption")
            bar = QProgressBar()
            bar.setRange(0, _LOAD_SCALE_N)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(4)
            groups.addWidget(label, 0, col)
            groups.addWidget(value, 1, col)
            groups.addWidget(bar, 2, col)
            groups.setColumnStretch(col, 1)
            self.readouts.append((value, bar))

    def _set_body_visible(self, visible):
        self.scene.show_body = visible
        self.scene.update()

    def set_snapshot(self, snapshot):
        attitude = _numbers(snapshot.get("rpy"), 3)
        wheels = tuple(_wheels(snapshot))
        angles = []
        for name, value in zip(("Roll", "Pitch", "Yaw"), attitude):
            text = "--" if value is None else f"{math.degrees(value):+.1f}"
            angles.append(f"{name} {text}")
        self.attitude.setText("   |   ".join(angles) + " deg")
        if any(wheel.center is None or wheel.heading is None
               for wheel in wheels):
            self.key.setText("Wheel pose incomplete")
        else:
            self.key.setText("Cyan: heading   |   Amber: suspension")

        for (label, bar), wheel in zip(self.readouts, wheels, strict=True):
            bump = ("--" if wheel.travel is None
                    else f"{wheel.travel * 1e3:+.0f}")
            label.setText(f"{bump} / {_load_kn(wheel.load)}")
            bar.setValue(round(max(0, min(_LOAD_SCALE_N, wheel.load or 0))))
        self.scene.attitude = attitude
        self.scene.wheels = wheels
        self.scene.update()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
