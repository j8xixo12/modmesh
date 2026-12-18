# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The 3D map of the path of a driving log: the path colored by its height or
its speed, the lines down to the ground, the replay colored by telemetry,
and the place of the 3D frame.

The geometry is in :mod:`._track`; this widget keeps what is shown and
draws it in a pilot 3D widget the app attaches.  Without one it still
keeps the path, the replayed part, and the place.
"""

import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ... import core
from . import _appearance, _track, _view

__all__ = [
    'TrackView',
]

#: The number of colors of the path.
BANDS = 12
#: About this many lines stand between the path and the ground.
CURTAINS = 80
#: The replayed part is drawn as a tube through at most this many points:
#: more cost time and do not show.
WINDOW_POINTS = 240
#: The height is drawn times this by default: a circuit rises some 20 m
#: over a kilometre, which does not show at one to one.
EXAGGERATION = 5.0
#: The radius of the tube of the replayed part, as a share of the size of
#: the path.
TUBE_SHARE = 0.004
#: The length of the place marker, as a share of its distance to the
#: camera: the marker keeps its size on the screen at every zoom.
MARKER_VIEW_SHARE = 0.07
#: The marker is no shorter than this (m), about a car, however near the
#: camera is.
MARKER_LENGTH_MIN = 4.0
#: A notch of the wheel moves the camera by this share (as an exponent),
#: as in the other 3D views.
ZOOM_PER_NOTCH = 0.12
#: The camera comes no nearer to the place under the cursor than this
#: (m), and goes no farther than this many sizes of the path.
ZOOM_NEAREST = 15.0
ZOOM_FARTHEST_SIZES = 8.0
#: The pole of the marker stands this many marker lengths over the path.
POLE_LENGTHS = 2.0
#: The view direction from the path to the camera: from the south, above.
VIEW_DIRECTION = (-0.25, -0.75, 0.60)

GROUND_COLOR = (0.62, 0.62, 0.66)
CURTAIN_COLOR = (0.74, 0.74, 0.78)
WINDOW_COLOR = (0.90, 0.10, 0.60)
#: Near black: no color of the path or of the replayed part is like it.
MARKER_COLOR = (0.05, 0.05, 0.08)


def _surface(data):
    positions, normals, indices = data
    return (core.SimpleArrayFloat32(array=np.ascontiguousarray(
                positions, dtype='float32')),
            core.SimpleArrayFloat32(array=np.ascontiguousarray(
                normals, dtype='float32')),
            core.SimpleArrayUint32(array=np.ascontiguousarray(
                indices, dtype='uint32')))


class TrackView(QFrame):
    """The 3D map of a log path.

    :ivar replay_window: ``(start, end)`` (s of the log) of the replayed
        part, or None.
    :ivar pane: The :class:`~._view.Pane` of the 3D widget, or None before
        :meth:`attach`.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(240, 200)
        self._track = None
        self._note = ""
        self._cursor = None
        self._marker_built = False
        self._replay = None
        self.replay_window = None
        self.pane = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.color_by = QComboBox()
        for key, label in _track.COLOR_BY:
            self.color_by.addItem(label, key)
        self.color_by.currentIndexChanged.connect(lambda _: self._draw())
        self.exaggeration = QDoubleSpinBox()
        self.exaggeration.setRange(1.0, 30.0)
        self.exaggeration.setDecimals(0)
        self.exaggeration.setValue(EXAGGERATION)
        self.exaggeration.setPrefix("height x ")
        self.exaggeration.setToolTip(
            "The height of the path is drawn times this.  GPS height is "
            "good to some metres, so small steps are noise.")
        self.exaggeration.valueChanged.connect(lambda _: self._draw())
        self.fit = QPushButton("Fit")
        self.fit.clicked.connect(lambda: self.aim())
        row.addWidget(QLabel("Color"))
        row.addWidget(self.color_by, 1)
        row.addWidget(self.exaggeration)
        row.addWidget(self.fit)
        layout.addLayout(row)
        self.legend = QLabel("")
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        self.message = QLabel("")
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setWordWrap(True)
        layout.addWidget(self.message, 1)
        self._show_note()

    def attach(self, widget, handle):
        """Draw in the pilot 3D ``widget``; its Qt ``handle`` is in the
        layout of this widget already."""
        self.pane = _view.Pane(widget, handle)
        widget.cameraMode = "orbit"
        widget.worldUp = (0.0, 0.0, 1.0)
        widget.showAxis(False)
        # The widget takes a scene without a surface for a flat one and
        # shows it in a parallel view of a fixed size: the wheel then
        # moves the camera into the path and zooms nothing.  A surface
        # that is not shown makes the scene one of 3D from the start.
        positions, normals, _, indices = _appearance._revolved(
            [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)], (0.0, 0.0, 1.0), 3)
        widget.updateSurfaceObject(
            "solid", *_surface((positions, normals, indices)))
        widget.setObjectVisible("solid", False)
        handle.setToolTip("Left drag: orbit.  Right drag: pan.  Wheel: "
                          "zoom.")
        # The marker is sized by the distance to the camera, which the
        # wheel and the drags change.
        handle.installEventFilter(self)
        self._draw(aim=True)

    def eventFilter(self, obj, event):
        if QEvent.Wheel == event.type() and self._track is not None:
            # The zoom of the widget keeps a point of the plane through
            # its target in place.  A map is seen from the side, so the
            # path under the cursor is not in that plane and left the
            # view; the map zooms about the path under the cursor.
            self._zoom(event.position(), event.angleDelta().y() / 120.0)
            return True
        if QEvent.MouseButtonRelease == event.type():
            # After the widget moved its camera for the event.
            QTimer.singleShot(0, self._draw_marker)
        return super().eventFilter(obj, event)

    def _zoom(self, pos, notches):
        """Move the camera by ``notches`` of the wheel toward the path
        under the widget position ``pos``."""
        widget = self.pane.widget
        state = self.pane.state()
        position, target, up = state.position, state.target, state.up
        away = float(np.linalg.norm(target - position))
        right = np.cross((target - position) / away, up)
        anchor = target
        # The pixels of a step up at the target give the scale of the
        # screen there, and with it the ray through the cursor.
        step = 0.1 * away
        middle = widget.projectPoint(*[float(v) for v in target])
        above = widget.projectPoint(*[float(v) for v in target + step * up])
        if 3 == len(middle) and 3 == len(above):
            scale = float(np.hypot(above[0] - middle[0],
                                   above[1] - middle[1])) / step
            if scale > 0.0:
                through = (target + right * ((pos.x() - middle[0]) / scale)
                           + up * ((middle[1] - pos.y()) / scale))
                hit = _track.ray_on_path(
                    _track.path_points(self._track,
                                       self.exaggeration.value()),
                    position, through - position)
                if hit is not None:
                    anchor = hit
        position, target = _track.zoom_about(
            position, target, anchor, float(np.exp(-ZOOM_PER_NOTCH * notches)),
            ZOOM_NEAREST, ZOOM_FARTHEST_SIZES * self._size())
        self.pane.set_state(_view.nav.make_state(position, target, up))
        self._draw_marker()

    # What is shown.

    def track(self):
        """The path shown, or None."""
        return self._track

    def set_track(self, track, note=""):
        """Show ``track`` (see :mod:`._track`), or ``note`` for None; the
        replayed part and the place of the last path go."""
        self._track = track
        self._note = note
        self._set_channels(None)
        self.replay_window = None
        self._cursor = None
        self._draw(aim=True)

    def _set_channels(self, out):
        if (out is None) != (self._replay is None):
            with QSignalBlocker(self.color_by):
                if out is None:
                    if self.color_by.currentData() in _track.REPLAY_COLORS:
                        self.color_by.setCurrentIndex(0)
                    while self.color_by.count() > len(_track.COLOR_BY):
                        self.color_by.removeItem(self.color_by.count() - 1)
                else:
                    for key, (label, _) in _track.REPLAY_COLORS.items():
                        self.color_by.addItem(label, key)
        self._replay = out

    def set_replay(self, out):
        """Show replay channels for ``out``, or clear them for None."""
        self._set_channels(out)
        self._cursor = None
        self.replay_window = None
        if out is not None:
            times = out['start'] + np.asarray(out['time'], dtype='float64')
            self.replay_window = (float(times[0]), float(times[-1]))
        self._draw()

    def set_window(self, window):
        """Mark the part from ``window[0]`` to ``window[1]`` (s of the log)
        as replayed; None marks nothing."""
        self.replay_window = None if window is None else tuple(window)
        if self._replay is not None:
            self._set_channels(None)
            self._draw()
        else:
            self._draw_window()

    def set_cursor(self, time):
        """Mark the place at ``time`` (s of the log); None marks none."""
        self._cursor = time
        self._draw_marker()

    def window_points(self):
        """The points of the replayed part, ``(m, 3)`` in m at the true
        height."""
        if self._track is None:
            return np.zeros((0, 3))
        return _track.window_points(self._track, self.replay_window)

    def cursor_point(self):
        """The place marked, ``(x, y, z)`` in m at the true height, or
        None."""
        if self._track is None:
            return None
        place = _track.place(self._track, self._cursor)
        return None if place is None else tuple(float(v) for v in place[0])

    def _show_note(self, overlay=None):
        track = self._track
        if track is None:
            self.message.setText(self._note or "Open a log to see its path.")
        elif self.pane is None:
            self.message.setText(f"{len(track['time'])} points of the path")
        self.message.setVisible(track is None or self.pane is None)
        if self.pane is not None:
            self.pane.handle.setVisible(track is not None)
        flat = track is not None and track.get('z') is None
        self.exaggeration.setEnabled(track is not None and not flat)
        if track is None:
            self.legend.setText("")
            return
        key = self.color_by.currentData()
        if overlay is not None:
            label, unit = _track.REPLAY_COLORS[key]
            value = overlay[1]
            if len(value) < 2:
                text = "The replay does not overlap the path."
            elif value.min() == value.max():
                text = f"{label} {value[0]:.2f} {unit} (blue)"
            else:
                text = (f"{label} {value.min():.2f} (blue) to "
                        f"{value.max():.2f} {unit} (red)")
        elif 'speed' == key:
            value = _track.values(track, key)
            text = (f"speed {3.6 * value.min():.0f} (blue) to "
                    f"{3.6 * value.max():.0f} km/h (red)")
        else:
            value = _track.values(track, key)
            text = (f"height {value.min():.0f} (blue) to "
                    f"{value.max():.0f} m (red) above the lowest point")
        if flat:
            text = "The log has no altitude: the path is flat.  " + (
                text if 'height' != key else "")
        self.legend.setText(text)

    # The drawing.

    def _size(self):
        """The diagonal of the box around the path drawn, in m."""
        points = _track.path_points(self._track, self.exaggeration.value())
        return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    def _keep_camera(self, before):
        # The widget reframes when an object grows the framing box, which
        # resets its camera; keep the camera the user had.
        if not _view.nav.same_state(before, self.pane.state()):
            self.pane.set_state(before)

    def _draw(self, aim=False):
        key = self.color_by.currentData()
        overlay = None
        if self._track is not None and key in _track.REPLAY_COLORS:
            overlay = _track.overlay(self._track, self._replay, key,
                                     self.exaggeration.value())
        self._show_note(overlay)
        if self.pane is None:
            return
        widget = self.pane.widget
        before = self.pane.state()
        track = self._track
        empty = np.zeros((0, 3))
        if track is None:
            bands = [empty] * BANDS
            ground = curtain = empty
        else:
            points = _track.path_points(track, self.exaggeration.value())
            if overlay is None:
                bands = _track.banded_segments(
                    points, _track.values(track, key), BANDS)
            else:
                bands = [np.repeat(points, 2, axis=0)[1:-1]]
                bands.extend([empty] * (BANDS - 1))
            flat = points.copy()
            flat[:, 2] = 0.0
            ground = curtain = empty
            if track.get('z') is not None:
                ground = np.repeat(flat, 2, axis=0)[1:-1]
                curtain = _track.curtain_segments(
                    points, max(1, len(points) // CURTAINS))
        colors = (_track.ramp(BANDS) if overlay is None else
                  [GROUND_COLOR] * BANDS)
        for k, (ends, color) in enumerate(zip(bands, colors)):
            widget.setObjectSegments(f"path_{k}", _view._points(ends),
                                     *color)
        widget.setObjectSegments("ground", _view._points(ground),
                                 *GROUND_COLOR)
        widget.setObjectSegments("curtain", _view._points(curtain),
                                 *CURTAIN_COLOR)
        # Segments do not make the widget measure its scene again, and the
        # limits of the zoom are shares of that measure: without it the
        # first step of the wheel puts the camera inside the path.
        widget.fitCameraToScene()
        self.pane.set_state(before)
        self._draw_window(overlay)
        self._draw_marker()
        if aim and track is not None:
            self.aim()
        else:
            self._keep_camera(before)

    def _draw_window(self, overlay=None):
        if self.pane is None:
            return
        widget = self.pane.widget
        before = self.pane.state()
        if overlay is not None:
            points, values = overlay
        elif self._track is not None:
            points = _track.window_points(
                self._track, self.replay_window, self.exaggeration.value(),
                interpolate=True)
        else:
            points = np.zeros((0, 3), dtype='float64')
        surfaces = {}
        if len(points) > WINDOW_POINTS:
            keep = np.linspace(0, len(points) - 1, WINDOW_POINTS)
            keep = np.round(keep).astype('int64')
            points = points[keep]
            if overlay is not None:
                values = values[keep]
        if len(points) >= 2:
            radius = TUBE_SHARE * self._size()
            if overlay is None:
                ends = np.repeat(points, 2, axis=0)[1:-1]
                surfaces["window"] = (ends, WINDOW_COLOR)
            else:
                limits = (overlay[1].min(), overlay[1].max())
                bands = _track.banded_segments(points, values, BANDS, limits)
                for k, color in enumerate(_track.ramp(BANDS)):
                    surfaces[f"overlay_{k}"] = (bands[k], color)
        for name in ["window"] + [f"overlay_{k}" for k in range(BANDS)]:
            data = None
            if name in surfaces:
                ends, color = surfaces[name]
                data = _appearance.link_surface(ends, radius=radius)
            if data is None:
                widget.removeObject(name)
            else:
                widget.updateSurfaceObject(name, *_surface(data))
                widget.setObjectColor(name, *color)
        self._keep_camera(before)

    def _draw_marker(self):
        if self.pane is None:
            return
        widget = self.pane.widget
        before = self.pane.state()
        place = None if self._track is None else _track.place(
            self._track, self._cursor, self.exaggeration.value())
        if place is None:
            widget.removeObject("marker")
            widget.removeObject("marker_pole")
            self._marker_built = False
            return
        if not self._marker_built:
            # An arrow head of length 1 along +x, turned to the heading by
            # the yaw and scaled to its size.
            positions, normals, _, indices = _appearance._revolved(
                [(-0.5, 0.0), (-0.5, 0.35), (0.5, 0.0)],
                (1.0, 0.0, 0.0), 24)
            widget.updateSurfaceObject(
                "marker", *_surface((positions, normals, indices)))
            widget.setObjectColor("marker", *MARKER_COLOR)
            self._marker_built = True
        point, yaw = place
        size = max(MARKER_LENGTH_MIN, MARKER_VIEW_SHARE * float(
            np.linalg.norm(np.array(before.position) - point)))
        widget.setObjectTransform(
            "marker", *[float(v) for v in point], size, size, size,
            float(np.cos(0.5 * yaw)), 0.0, 0.0, float(np.sin(0.5 * yaw)))
        # A pole from the ground to over the path: the place shows where
        # the arrow head is behind another part of the path.
        top = point + (0.0, 0.0, POLE_LENGTHS * size)
        widget.setObjectSegments(
            "marker_pole",
            _view._points(np.array([[point[0], point[1], 0.0], top])),
            *MARKER_COLOR)
        self._keep_camera(before)

    def aim(self):
        """Put the camera where the whole path is in sight."""
        if self.pane is None or self._track is None:
            return
        points = _track.path_points(self._track, self.exaggeration.value())
        target = 0.5 * (points.max(axis=0) + points.min(axis=0))
        direction = np.array(VIEW_DIRECTION)
        direction /= np.linalg.norm(direction)
        widget = self.pane.widget
        # A narrow map sees less to the sides: the camera stands back.
        distance = 1.1 * self._size() / min(1.0, self.pane.aspect())
        widget.cameraTarget = tuple(float(v) for v in target)
        widget.cameraPosition = tuple(
            float(v) for v in target + distance * direction)
        widget.cameraUp = (0.0, 0.0, 1.0)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
