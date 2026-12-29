# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The vehicle suspension app on App > Vehicle suspension.

The app lays the vehicle out as the pilot does a domain: the 3D view in the
MDI area, the model tree docked on the left, the properties of the picked
item and the map of the driving log on the right, and the vehicle analyses
with the messages below.  It reads every result from a
:class:`~._session.SuspensionSession`, keeps the last result of each
vehicle (:class:`~._results.ResultStore`), and moves the
3D pose and the plot cursors together along a
:class:`~._timeline.Timeline`.

A result stays in sight when an input changes: it is marked as the result
of other inputs until the analysis runs again.
"""

import json
import os
import time

import numpy as np
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog,
                               QLabel, QMessageBox, QStyle, QWidget)

from ...pilot import base

from . import _engine
from . import _jobs
from . import _panel
from . import _results
from . import _scene
from . import _session
from . import _simresult
from . import _simview
from . import _timeline
from . import _view
from . import _window

__all__ = [  # noqa: F822
    'SuspensionApp',
    'build_app',
]

#: The suffix of the objects of the left corner of each axle in the 3D
#: view: the link picked in the tree is highlighted there.
AXLE_SUFFIXES = {'Front axle': '_fl', 'Rear axle': '_rl'}


def _log_stat(path):
    try:
        return os.stat(path) if path else None
    except OSError:
        # The log reader reports missing or inaccessible files.
        return None


class SuspensionApp(base.PilotFeature):
    """The suspension of a full vehicle: its data, its analyses, and the
    replay of a driving log.

    :ivar session: The :class:`~._session.SuspensionSession`, or None
        before the app opens or when the engine is missing.
    :ivar error: Why the app could not start, or None.
    """

    TITLE = "Vehicle suspension"

    def __init__(self, *args, engine=None, **kw):
        super().__init__(*args, **kw)
        self._engine = engine
        self.session = None
        self.error = None
        self.error_window = None
        self.error_label = None
        self.view = _view.CornerView(self._mgr)
        self.view.closed = self._on_closed
        self.tree = None
        self.properties = None
        self.analysis = None
        self.simulation = None
        self.tracklab = None
        self.log_ab = None
        self._workspace = None
        self._paused_widgets = []
        self._paused_actions = []
        self.docks = []
        self._dock_widths = {}
        self._hidden_docks = {}
        #: The model tree item the properties show, ``(group, name)``, and
        #: the 3D name of its link, or None.
        self._picked = None
        self.selected = None
        #: Run the vehicle analyses in a child process (the window stays
        #: live and a run can be cancelled); False runs them in place.
        self.background = True
        self._job = None
        self._job_done = None
        self._job_text = ""
        self._job_started = 0.0
        self.job_timer = QTimer()
        self.job_timer.timeout.connect(self._job_tick)
        #: The corner geometries the 3D view is built for.
        self._shown = ()
        #: The last result of each vehicle.
        self.results = _results.ResultStore()
        #: Whether the 3D view and the timeline show the result of the
        #: picked vehicle, and not its design pose.
        self.active = False
        #: The 3D frames of the result in sight: ``[(label, geometries,
        #: pose, overlays)]``, and their times.
        self.frames = []
        self.timeline = _timeline.Timeline()
        #: The frames built for a result: ``{stem: (result, frames,
        #: times, first index)}``.
        self._animations = {}
        #: The run inputs the tab shows (:meth:`_window.VehicleTab.inputs`)
        #: and the vehicle they are of (None: the tab is new).
        self._inputs = {}
        self._inputs_of = None
        #: What each vehicle had when another was picked: ``{stem: (input
        #: state, inputs)}``.
        self._left = {}
        self._drawn = None
        self._last_tick = 0.0
        self._shortcuts = []
        self._corner = None
        #: The body shell of the picked vehicle (see
        #: :meth:`_view.SuspensionView.set_shell`) and its design pose
        #: frame ``(stem, frame)``, or None.
        self._vehicle_shell = None
        self._vehicle_design = None
        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._anim_tick)

    #: The period of the playback clock, in ms: one display frame.  The
    #: time of the result moves with the wall clock, so a frame that takes
    #: longer to draw is followed by a later one, not by the next one.
    ANIM_MS = 16
    #: The note of a run a change of the vehicle data stopped.
    VEHICLE_CHANGED = "the vehicle changed: run the analysis again"
    #: The width (pixels) of the tree and of the right column, and the
    #: share of the window height the analyses take.
    #: The widths of the model tree, properties and replay map:
    #: shares of the window width, within limits (pixels).  A narrow
    #: window keeps the width for the analyses.
    TREE_WIDTH = (0.13, 170, 250)
    SIDE_WIDTH = (0.20, 240, 380)
    MAP_WIDTH = (0.30, 300, 640)
    ANALYSIS_SHARE = 0.45
    #: The analyses get this much (pixels) over their least height where
    #: the window allows: the second plot, both legends and the readouts.
    ANALYSIS_ROOM = 225
    #: The window leaves this much height (pixels) to the menus and the 3D
    #: view.
    VIEW_HEIGHT_MIN = 260

    def populate_menu(self):
        self.add_action(
            "App", text=self.TITLE,
            tip="Vehicle setup, driving log replay and MX-5 simulation",
            func=self.open, id="app.suspension", weight=20)

    def open(self):
        """Open the app, or bring it back; a missing engine is reported in
        a window instead."""
        if self.view.is_open:
            self._mgr.mdiArea.setActiveSubWindow(self.view.subwin)
            return
        if self.session is None and not self._start_session():
            return
        self.view.open(self.TITLE)
        self._build_docks()
        if self.view.subwin is not None:
            self.view.subwin.showMaximized()
        self.reset_workspace()
        QTimer.singleShot(0, self.reset_workspace)

    def _start_session(self):
        try:
            engine = self._engine or _engine.load()
            self.session = _session.SuspensionSession(engine)
        except Exception as exc:
            self.error = str(exc)
            self._show_error(self.error)
            return False
        self.error = None
        return True

    def _show_error(self, message):
        text = (f"The suspension app cannot start.\n\n{message}\n\n"
                f"Nothing was computed.")
        if self.error_window is None:
            label = QLabel(text)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignCenter)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setMargin(24)
            subwin = self._mgr.addSubWindow(label)
            subwin.setWindowTitle(f"{self.TITLE}: unavailable")
            subwin.setAttribute(Qt.WA_DeleteOnClose, True)
            self._error_filter = base.SubWindowCloseFilter(
                self._on_error_closed, subwin)
            subwin.installEventFilter(self._error_filter)
            subwin.show()
            self.error_window = subwin
            # Held: the sub-window does not keep the Python wrapper alive.
            self.error_label = label
        else:
            self.error_label.setText(text)
        self._write_message(f"suspension: {message}\n")

    def _on_error_closed(self):
        self.error_window = None
        self.error_label = None
        self._error_filter = None

    def _build_docks(self):
        handlers = {'vehicle_picked': self.on_vehicle_picked,
                    'vehicle_open': self.on_vehicle_open,
                    'vehicle_import': self.on_vehicle_import,
                    'simulation_open': self.on_simulation_open,
                    'simulation_workspace': self.on_simulation_workspace,
                    'vehicle_input_changed': self.on_vehicle_input_changed,
                    'log_open': self.on_log_open,
                    'log_replay': self.on_log_replay,
                    'log_ab': self.on_log_ab,
                    'steer_ratio': self.on_steer_ratio,
                    'vehicle_body': self.view.set_body_visible,
                    'task_changed': self.on_task_changed,
                    'frame': self.on_frame, 'animate': self.on_animate,
                    'rate': self.on_rate, 'seek': self.on_seek,
                    'interval': self.on_interval,
                    'vehicle_cancel': self.cancel_vehicle_job}
        self.tree = _panel.ModelTree()
        self.tree.selected = self.on_selected
        self.tree.save_clicked = self.on_save
        self.properties = _panel.PropertyPanel()
        self.properties.edited = self.on_property_edited
        self.analysis = _window.AnalysisPanel(handlers)
        track = self.analysis.vehicle.track_plot
        for panel in (self.tree, self.properties, track):
            panel.setStyleSheet(self.analysis.styleSheet())
        main = self._mgr.mainWindow
        for title, widget, area in (
                ("Vehicle model", self.tree, Qt.LeftDockWidgetArea),
                ("Vehicle properties", self.properties,
                 Qt.RightDockWidgetArea),
                ("Vehicle analysis", self.analysis,
                 Qt.BottomDockWidgetArea),
                ("Track map", track, Qt.RightDockWidgetArea)):
            dock = QDockWidget(title)
            dock.setWidget(widget)
            main.addDockWidget(area, dock)
            self.docks.append(dock)
        self._corner = main.corner(Qt.BottomRightCorner)
        _, properties, analysis, _ = self.docks
        properties.installEventFilter(self)
        analysis.installEventFilter(self)
        track.attach(*_view.detach_widget(self._mgr, track.layout(), 1))
        # Space plays in the analyses and in the 3D view; the arrow keys
        # step a frame in the analyses (they orbit in the 3D view).
        keys = [(self.analysis, Qt.Key_Space, self.toggle_play),
                (self.view.subwin, Qt.Key_Space, self.toggle_play),
                (self.analysis, Qt.Key_Left, lambda: self.step_frame(-1)),
                (self.analysis, Qt.Key_Right, lambda: self.step_frame(1))]
        for parent, key, func in keys:
            if parent is None:
                continue
            shortcut = QShortcut(QKeySequence(key), parent)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(func)
            self._shortcuts.append(shortcut)
        self.analysis.reset_layout.clicked.connect(self.reset_workspace)
        self._sync_docks()
        self.analysis.vehicle.show_vehicles(self.session.vehicles())
        self.on_vehicle_picked(self.analysis.vehicle.vehicle.currentData())

    def reset_workspace(self):
        if not self.docks or self._paused_widgets:
            return
        main = self._mgr.mainWindow
        for dock in main.findChildren(QDockWidget):
            title = dock.windowTitle()
            if dock.isVisible() and (title in ('Console', 'Terminal')
                                     or (title == 'Painter'
                                         and not dock.isFloating())):
                area = main.dockWidgetArea(dock)
                self._hidden_docks[dock] = (area, dock.size())
                dock.hide()
        tree, properties, analysis, track = self.docks
        for dock, area in ((tree, Qt.LeftDockWidgetArea),
                           (track, Qt.RightDockWidgetArea),
                           (properties, Qt.RightDockWidgetArea),
                           (analysis, Qt.BottomDockWidgetArea)):
            dock.setFloating(False)
            main.addDockWidget(area, dock)
        analysis.show()
        self._dock_widths.clear()
        self._sync_docks()
        # The analyses take their share of the height, and at least the
        # room of two plots of a replay over their least height, while
        # the 3D view keeps its own least height.
        height = max(int(main.height() * self.ANALYSIS_SHARE),
                     analysis.minimumSizeHint().height()
                     + self.ANALYSIS_ROOM)
        main.resizeDocks(
            [analysis], [min(height, main.height() - self.VIEW_HEIGHT_MIN)],
            Qt.Vertical)

    def close(self):
        self.view.close()

    def _on_closed(self):
        self.anim_timer.stop()
        if self.tracklab is not None:
            self.tracklab.shutdown()
            self.tracklab = None
        if self.log_ab is not None:
            self.log_ab.shutdown()
            self.log_ab = None
        self._workspace = None
        self._paused_widgets = []
        self._paused_actions = []
        if self.simulation is not None:
            self.simulation.close()
        self.cancel_vehicle_job()
        if self.analysis is not None and self._inputs_of is not None:
            self._left[self._inputs_of] = (
                self.analysis.vehicle.input_state(), self._inputs)
        self._inputs_of = None
        for dock in self.docks:
            dock.removeEventFilter(self)
            self._mgr.mainWindow.removeDockWidget(dock)
            dock.deleteLater()
        self.docks = []
        self._dock_widths.clear()
        self._shortcuts = []
        if self._corner is not None:
            self._mgr.mainWindow.setCorner(Qt.BottomRightCorner,
                                           self._corner)
            self._corner = None
        self.frames = []
        self.active = False
        self._restore_docks()
        self.tree = self.properties = self.analysis = None
        self._shown = ()
        self._vehicle_design = None

    def _restore_docks(self):
        # Qt gives a reopened dock the size of the analysis or properties
        # that occupied its row or column.
        main = self._mgr.mainWindow
        attached = [dock for dock in main.findChildren(QDockWidget)
                    if dock in self._hidden_docks
                    and main.dockWidgetArea(dock) != Qt.NoDockWidgetArea]
        reopened = {main.dockWidgetArea(dock) for dock in attached
                    if not dock.isHidden() and not dock.isFloating()}
        for dock in attached:
            if not dock.isHidden():
                continue
            area, size = self._hidden_docks[dock]
            dock.show()
            if area in reopened or not self._docked(dock, area):
                continue
            if area in (Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea):
                main.resizeDocks([dock], [size.height()], Qt.Vertical)
            elif area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea):
                main.resizeDocks([dock], [size.width()], Qt.Horizontal)
        self._hidden_docks.clear()

    # The model tree and the properties of the picked item.

    def refresh(self):
        """Show the picked vehicle in the model tree and the properties."""
        sess = self.session
        if self.tree is None or sess is None:
            return
        stem = sess.vehicle_stem
        path = "" if stem is None else sess.part_file(stem, 'vehicle')
        self.tree.show_outline(sess.outline(),
                               f"Vehicle: {os.path.basename(path)}", path)
        dirty = sorted(part for name, part in sess.dirty if name == stem)
        self.tree.dirty_label.setText(
            f"changes not in the files: {', '.join(dirty)}" if dirty
            else "")
        if stem is not None:
            self.analysis.vehicle.show_steer_ratio(
                sess.vehicle_data(stem).get('steer_ratio'))
        self._show_picked()

    def on_selected(self, group, name, props):
        self._picked = (group, name)
        self.selected = (name + AXLE_SUFFIXES[group]
                         if group in AXLE_SUFFIXES else None)
        self._show_picked()
        self._show_current()

    def _show_picked(self):
        if self._picked is None:
            return
        group, name = self._picked
        rows = dict(dict(self.session.outline()).get(group, [])).get(name)
        if rows is None:
            self._picked = None
            self.properties.show_properties(
                "(pick an item in the model tree)", [])
            return
        self.properties.show_properties(
            f"{group}: {name}", rows, self.session.editable(group, name))

    def ask_save(self, path):
        """Ask how to keep a change of the vehicle: ``overwrite`` the file
        ``path`` that holds the value, keep it ``temporary`` (in this
        session), or ``cancel`` it.  Tests replace this method."""
        box = QMessageBox(self._mgr.mainWindow)
        box.setWindowTitle("Vehicle changed")
        box.setText(f"Keep the change of the vehicle?\n\nfile: {path}")
        over = box.addButton("Overwrite the file", QMessageBox.AcceptRole)
        temp = box.addButton("Keep it temporary", QMessageBox.ActionRole)
        box.addButton("Cancel the change", QMessageBox.RejectRole)
        box.setDefaultButton(temp)
        box.exec()
        clicked = box.clickedButton()
        return ('overwrite' if clicked is over
                else 'temporary' if clicked is temp else 'cancel')

    def _file_value(self, path):
        """The value at ``path`` of the data of the picked vehicle as
        JSON text, or None when the data hold none there."""
        sess = self.session
        stem = sess.vehicle_stem
        node = sess.vehicle_data(stem) if 'vehicle' == path[0] \
            else sess.axle_data(stem, path[0])
        for key in path[1:]:
            if not isinstance(node, dict) or key not in node:
                return None
            node = node[key]
        return json.dumps(node)

    def on_property_edited(self, path, text):
        """A file value of the picked vehicle changed in the properties:
        every result of the vehicle stays in sight, marked as the result
        of the value before."""
        sess = self.session
        panel = self.properties
        stem = sess.vehicle_stem
        before = sess.edit_state()
        old = self._file_value(path)
        try:
            sess.edit(path, text)
        except Exception as exc:
            panel.edit_status.setText(f"not changed: {exc}")
            self.refresh()
            return
        choice = self.ask_save(sess.part_file(stem, path[0]))
        if 'cancel' == choice:
            sess.restore_edits(before)
            panel.edit_status.setText("the change is cancelled")
            self.refresh()
            return
        if 'overwrite' == choice:
            panel.edit_status.setText(
                "saved to " + ", ".join(sess.save(stem)))
        else:
            panel.edit_status.setText(
                "kept in this session; Save changes writes it")
        # A run that reads the data before the change tells nothing of the
        # vehicle now.
        self.cancel_vehicle_job(self.VEHICLE_CHANGED)
        new = self._file_value(path)
        where = "/".join(str(key) for key in path).replace(
            _session.ALIGNMENT, "alignment")
        self.results.change(
            stem, f"file/{where}", where,
            "the value before" if old is None else old,
            str(text) if new is None else new)
        self._vehicle_design = None
        self._show_vehicle_inputs()
        self.on_vehicle_input_changed()
        self._show_current()
        self.refresh()

    def on_steer_ratio(self, ratio):
        """The steering ratio of the vehicle was entered at the replay: it
        is a value of the vehicle file, changed as in the model tree."""
        if ratio > 0.0:
            self.on_property_edited(('vehicle', 'steer_ratio'), repr(ratio))
        else:
            self.refresh()

    def on_save(self):
        sess = self.session
        if sess.vehicle_stem is None:
            return
        written = sess.save()
        self.properties.edit_status.setText(
            "saved to " + ", ".join(written) if written
            else "nothing to save")
        self.refresh()

    def _show_vehicle_inputs(self):
        """Lay out the setup fields and the run inputs the data of the
        picked vehicle give."""
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        tab.show_vehicle_setup(self.session.vehicle_setup(stem))
        tab.apply_defaults(self.session.vehicle_defaults(stem))

    def _busy(self, label, text, func):
        """Run ``func`` with a wait cursor and ``text`` in ``label``; the
        engine call holds the thread, so the label is painted first."""
        label.setText(text)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            return func()
        finally:
            QApplication.restoreOverrideCursor()

    # The vehicle.

    def on_vehicle_picked(self, stem):
        """Show another vehicle: its data, the run inputs it had when it
        was left, and the results it has."""
        if stem is None:
            return
        tab = self.analysis.vehicle
        if self._inputs_of is not None:
            self._left[self._inputs_of] = (tab.input_state(), self._inputs)
        # A run of the vehicle left tells nothing of this one.
        self.cancel_vehicle_job()
        self.session.set_vehicle(stem)
        self._picked = self.selected = None
        # Another vehicle: the camera frames it.
        self._shown = ()
        self._vehicle_design = None
        tab.clear_results()
        self._show_vehicle_inputs()
        state, before = self._left.get(stem, (None, None))
        if state is not None:
            tab.set_input_state(state)
        self._inputs = tab.inputs()
        self._inputs_of = stem
        if self.results.get(stem) is None:
            self.active = False
            self.set_animation([])
            self.show_vehicle_design()
            tab.status.setText("")
            self._show_stale()
        else:
            if before is not None:
                # What changed while the vehicle was away: the log.
                self.results.compare(stem, before, self._inputs)
            self.show_result()
        self.refresh()

    def on_vehicle_open(self):
        path, _ = QFileDialog.getOpenFileName(
            None, "Open a vehicle file", "", "Vehicle (*.json)")
        if path:
            self.open_vehicle_file(path)

    def open_vehicle_file(self, path):
        """List a vehicle file in the Vehicle tab and pick it."""
        try:
            stem = self.session.add_vehicle_file(path)
        except (OSError, ValueError) as exc:
            self._vehicle_failed(f"the vehicle is not opened: {exc}")
            return None
        self._pick_vehicle(stem)
        return stem

    def on_vehicle_import(self):
        folder = QFileDialog.getExistingDirectory(
            None, "The data folder of an Assetto Corsa car")
        if not folder:
            return
        default = os.path.join(os.path.dirname(os.path.abspath(folder)),
                               "solvcon_vehicle.json")
        target, _ = QFileDialog.getSaveFileName(
            None, "Save the converted vehicle as", default,
            "Vehicle (*.json)")
        if target:
            self.import_ac_vehicle(folder, target)

    def import_ac_vehicle(self, folder, target):
        """Convert Assetto Corsa car data to vehicle and corner files
        (:meth:`SuspensionSession.import_ac_vehicle`) and pick the
        vehicle."""
        tab = self.analysis.vehicle
        try:
            stem = self._busy(tab.status, "converting the AC data",
                              lambda: self.session.import_ac_vehicle(
                                  folder, target))
        except Exception as exc:
            self._vehicle_failed(f"the AC data are not converted: {exc}")
            return None
        self._pick_vehicle(stem)
        tab.status.setText(
            f"converted to {stem}; the model tree edits its data")
        return stem

    def _vehicle_failed(self, message):
        sess = self.session
        sess.warnings = [sess._entry('error', 'vehicle', None, message)]
        self.analysis.vehicle.status.setText(message)
        self.analysis.warnings.show_entries(sess.warnings)

    def _pick_vehicle(self, stem):
        tab = self.analysis.vehicle
        tab.show_vehicles(self.session.vehicles())
        index = tab.vehicle.findData(stem)
        tab.vehicle.blockSignals(True)
        tab.vehicle.setCurrentIndex(index)
        tab.vehicle.blockSignals(False)
        self.on_vehicle_picked(stem)

    def on_simulation_workspace(self):
        """Use the same MDI child and preserve the selected vehicle and log."""
        if (self.view.subwin is None or self.vehicle_job_running()
                or self._workspace is not None):
            return
        container = self.view.subwin.widget()
        if self.tracklab is None:
            try:
                from . import _tracklab
                self.tracklab = _tracklab.TrackPanel(container)
            except (ImportError, RuntimeError, ValueError, AttributeError) \
                    as exc:
                QMessageBox.warning(self._mgr.mainWindow,
                                    'MX-5 simulation unavailable', str(exc))
                return
            self.tracklab.back.clicked.connect(self._leave_simulation)
            container.layout().addWidget(self.tracklab)
        self._enter_workspace(self.tracklab, 'MX-5 simulation')

    def on_log_ab(self, start, length):
        if (self.analysis is None or self.session is None
                or self.view.subwin is None):
            return
        tab = self.analysis.vehicle
        if (not tab.log_path or self.vehicle_job_running()
                or self._workspace is not None):
            return
        container = self.view.subwin.widget()
        if self.log_ab is None:
            try:
                from . import _logab
                self.log_ab = _logab.LogPanel(container)
            except (ImportError, RuntimeError, ValueError, AttributeError) \
                    as exc:
                QMessageBox.warning(self._mgr.mainWindow,
                                    'MX-5 A/B unavailable', str(exc))
                return
            self.log_ab.back.clicked.connect(self._leave_simulation)
            container.layout().addWidget(self.log_ab)
        stem = self.session.vehicle_stem
        result = self.results.get(stem)
        origin = stamp = None
        if (self.active and not self.timeline.whole() and result is not None
                and tab.same_log(result['path'], result.get('log_stat'))
                and not self.results.stale(stem)):
            first, last = self.timeline.interval()
            start, length = result['start'] + first, last - first
            origin, stamp = 'Replay plot', result.get('log_stat')
        elif tab.log_lap_stat is not None:
            origin, stamp = 'Log replay lap', tab.log_lap_stat
        self._enter_workspace(self.log_ab, 'Log replay / MX-5 A/B')
        self.log_ab.open_log(tab.log_path, start, length,
                             origin=origin, stamp=stamp)

    def _enter_workspace(self, panel, title):
        if self.view.subwin is None or self.analysis is None:
            return
        self._workspace = panel
        container = self.view.subwin.widget()
        layout = container.layout()
        self.analysis.vehicle.replay.stop()
        self.anim_timer.stop()
        # PySide can keep itemAt() wrappers after the native layout is gone.
        children = container.findChildren(
            QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
        view = [widget for widget in children if layout.indexOf(widget) >= 0]
        for widget in [*self.docks, *view]:
            if widget is not panel and not widget.isHidden():
                self._paused_widgets.append(widget)
                widget.hide()
        for action in [*self._shortcuts, *self.view.actions.values()]:
            if action.isEnabled():
                self._paused_actions.append(action)
                action.setEnabled(False)
        self.view.subwin.setWindowTitle(f'{self.TITLE}: {title}')
        panel.show()
        panel.tabs.setFocus()

    def _leave_simulation(self):
        if (self._workspace is None or self._workspace.busy
                or self.view.subwin is None or self.analysis is None):
            return
        self._workspace.hide()
        self._workspace = None
        self.view.subwin.setWindowTitle(self.TITLE)
        for action in self._paused_actions:
            action.setEnabled(True)
        self._paused_actions = []
        for widget in self._paused_widgets:
            widget.show()
        self._paused_widgets = []
        self.analysis.vehicle.tasks.setFocus()

    def on_simulation_open(self):
        main = self._mgr.mainWindow
        path, _ = QFileDialog.getOpenFileName(
            main, "Open a TrackLab simulation", "", "Telemetry (*.npz)")
        if not path:
            return
        try:
            result = _simresult.load_local(path)
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                main, "Cannot open simulation", str(exc))
            return
        view = _simview.SimulationWindow(result, os.path.basename(path), main)
        if self.simulation is not None:
            self.simulation.close()
        self.simulation = view
        view.finished.connect(self._simulation_closed)
        view.show()

    def _simulation_closed(self, result):
        self.simulation = None

    def on_log_open(self):
        path, _ = QFileDialog.getOpenFileName(
            None, "Open a RaceChrono CSV export", "", "CSV (*.csv)")
        if path:
            self.set_log(path)

    def set_log(self, path):
        """Take ``path`` as the log of the replay and read its GPS path (a
        replay started before the path is there shows it with its
        result).  The replay of another log stays in sight, marked."""
        tab = self.analysis.vehicle
        stamp = _log_stat(path)
        if tab.same_log(path, stamp) or (not path and not tab.log_path):
            return
        if path:
            try:
                _session.protect_log()
            except RuntimeError as exc:
                tab.status.setText(f"Cannot open log: {exc}")
                return
        tab.set_log(path, stamp)
        self.on_vehicle_input_changed()
        # The place on the map of the last log goes with it.
        self._show_frame()
        if not path:
            return
        stem = self.session.vehicle_stem

        def done(outs):
            tab.show_track(outs[0])
            tab.mark_replay(self.results.get(stem))
            tab.status.setText(
                f"{os.path.basename(path)}: "
                + (f"{outs[0]['time'][-1]:.0f} s of driving" if outs[0]
                   ['completed'] else outs[0]['message']))

        self._vehicle_run(
            f"reading the GPS path of {os.path.basename(path)}...",
            [('log_track', (path,), {})], done)

    def on_log_replay(self, stem, path, start, length, gyro_axes,
                      gyro_signs, brake_bias, drive_split, setups=None,
                      rigid_tire=False):
        if not path:
            return
        tab = self.analysis.vehicle
        inputs = tab.inputs()
        stamp = _log_stat(path)

        def done(outs):
            out = outs[0]
            if not out['completed']:
                tab.status.setText(f"failed: {out['message']}")
                return
            out['log_stat'] = stamp
            self.results.put(stem, out)
            # The inputs that changed while it ran.
            self.results.compare(stem, inputs, tab.inputs())
            self.show_result()

        self._vehicle_run(
            f"replaying {os.path.basename(path)} ({length:.0f} s of the "
            "log)...",
            [('run_log_replay', (stem, path),
              {'start': start, 'length': length, 'gyro_axes': gyro_axes,
               'gyro_signs': gyro_signs, 'brake_bias': brake_bias,
               'drive_split': drive_split, 'setups': setups,
               'rigid_tire': rigid_tire})], done)

    def on_vehicle_input_changed(self):
        """A run input (a setup field, the brake bias, the drive, the
        log and its part) changed: the result stays in sight, marked with
        the change; the value it was computed with takes the mark away
        again."""
        now = self.analysis.vehicle.inputs()
        self.results.compare(self.session.vehicle_stem, self._inputs, now)
        self._inputs = now
        self._show_stale()

    def _show_stale(self):
        if self.analysis is None or self.session is None:
            return
        stem = self.session.vehicle_stem
        tab = self.analysis.vehicle
        out = self.results.get(stem)
        if out is not None:
            replaced = (tab.log_path
                        and out['path'] == os.path.abspath(tab.log_path)
                        and not tab.same_log(out['path'], out.get('log_stat')))
            current = 'changed' if replaced else 'original'
            self.results.change(stem, 'log_version', 'CSV version',
                                'original', current)
        tab.show_stale(
            self.results.describe(stem) if self.results.stale(stem) else "")

    # The result in sight.

    def show_result(self):
        """Put the kept result of the picked vehicle in sight: its task
        page, its plots and summary, and its 3D frames on the timeline."""
        stem = self.session.vehicle_stem
        out = self.results.get(stem)
        if out is None:
            return
        tab = self.analysis.vehicle
        tab.show_replay(out)
        if tab.tasks.currentIndex() != _window.REPLAY_PAGE:
            tab.tasks.blockSignals(True)
            tab.tasks.setCurrentIndex(_window.REPLAY_PAGE)
            tab.tasks.blockSignals(False)
            self._sync_docks()
        tab.replay.setEnabled(True)
        kept = self._animations.get(stem)
        if kept is None or kept[0] is not out:
            items = [(f"log replay t = {t:.2f} s", p)
                     for t, p in zip(out['pose_times'], out['poses'])]
            kept = (out, self._vehicle_frames(items, out['models']),
                    out['pose_times'], 0)
            self._animations[stem] = kept
        self.active = True
        self.set_animation(*kept[1:])
        self._show_stale()

    def _fit_properties(self, width):
        # Qt can keep the right dock's old width after a resize, even when
        # that puts it on top of the analysis controls.
        main = self._mgr.mainWindow
        gap = main.style().pixelMetric(QStyle.PM_DockWidgetSeparatorExtent)
        required = self.docks[2].minimumSizeHint().width() + gap + width
        area = (Qt.RightDockWidgetArea if main.width() >= required
                else Qt.BottomDockWidgetArea)
        if main.corner(Qt.BottomRightCorner) != area:
            main.setCorner(Qt.BottomRightCorner, area)

    def _docked(self, dock, area):
        return (not dock.isFloating()
                and self._mgr.mainWindow.dockWidgetArea(dock) == area)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Move, QEvent.Resize, QEvent.Show,
                            QEvent.LayoutRequest):
            _, properties, analysis, _ = self.docks
            if (properties.isVisible() and analysis.isVisible()
                    and self._docked(properties, Qt.RightDockWidgetArea)
                    and self._docked(analysis, Qt.BottomDockWidgetArea)):
                self._fit_properties(properties.width())
        return super().eventFilter(obj, event)

    def _sync_docks(self):
        main = self._mgr.mainWindow
        tree, properties, analysis, track = self.docks
        setup = ((tree, Qt.LeftDockWidgetArea, self.TREE_WIDTH),
                 (properties, Qt.RightDockWidgetArea, self.SIDE_WIDTH))
        log = ((track, Qt.RightDockWidgetArea, self.MAP_WIDTH),)
        page = self.analysis.vehicle.tasks.currentIndex()
        replay = page == _window.REPLAY_PAGE
        hidden, shown = (setup, log) if replay else (log, setup)

        # Qt shares a column width between the properties and the map.
        for dock, area, _ in hidden:
            if dock.isVisible() and self._docked(dock, area):
                self._dock_widths[dock] = dock.width()
            dock.hide()
        docks, widths = [], []
        for dock, area, (share, least, most) in shown:
            if self._docked(dock, area):
                default = int(min(max(share * main.width(), least), most))
                width = self._dock_widths.get(dock, default)
                if self._docked(analysis, Qt.BottomDockWidgetArea):
                    if dock is properties:
                        self._fit_properties(width)
                    elif dock is track:
                        main.setCorner(Qt.BottomRightCorner,
                                       Qt.BottomDockWidgetArea)
                docks.append(dock)
                widths.append(width)
            dock.show()
        if docks:
            main.resizeDocks(docks, widths, Qt.Horizontal)

    def on_task_changed(self, page):
        """Another task page: the 3D view and the timeline show the result
        of the replay page, or the design pose when it has none.  The
        setup page has no result: it shows the design pose and the timeline
        is disabled and paused; the replay page with its result in sight
        shows the frame of the timeline again."""
        tab = self.analysis.vehicle
        self._sync_docks()
        replay = page == _window.REPLAY_PAGE
        tab.replay.setEnabled(replay)
        if not replay:
            self.anim_timer.stop()
            tab.replay.stop()
            self.show_vehicle_design()
            return
        if self.results.get(self.session.vehicle_stem) is not None:
            if self.active and self.frames:
                self._show_frame(force=True)
            else:
                self.show_result()
            return
        self.active = False
        self.set_animation([])
        self.show_vehicle_design()
        tab.status.setText("No result of this page yet: run its analysis.")

    # Background runs of the vehicle analyses.

    def _vehicle_run(self, text, calls, done):
        """Run session ``calls`` (``[(method, args, kwargs)]``) and give
        their results to ``done``: in a child process when
        :attr:`background`, else in place.  A new run replaces a running
        one."""
        tab = self.analysis.vehicle
        self.cancel_vehicle_job()
        if not self.background:
            sess = self.session
            outs = self._busy(tab.status, text, lambda: [
                getattr(sess, name)(*args, **kwargs)
                for name, args, kwargs in calls])
            done(outs)
            self.analysis.warnings.show_entries(sess.warnings)
            return
        self._job = _jobs.Job(_jobs.session_state(self.session), calls)
        self._job_done = done
        self._job_text = text
        self._job_started = time.monotonic()
        tab.set_running(True)
        tab.status.setText(f"{text} (running in the background; Cancel "
                           "stops it)")
        self.job_timer.start(100)

    def vehicle_job_running(self):
        return self._job is not None

    def _job_tick(self):
        job = self._job
        if job is None:
            self.job_timer.stop()
            return
        tab = self.analysis.vehicle
        result = job.poll()
        if result is None:
            tab.status.setText(
                f"{self._job_text} {time.monotonic() - self._job_started:.0f}"
                " s (running in the background; Cancel stops it)")
            return
        self.job_timer.stop()
        self._job = None
        done, self._job_done = self._job_done, None
        tab.set_running(False)
        status, outs, warnings = result
        if 'error' == status:
            last = outs.strip().splitlines()[-1] if outs.strip() else outs
            tab.status.setText(f"failed: {last}")
            self.session.warnings = [self.session._entry(
                'error', 'vehicle', None, f"the analysis failed: {last}")]
        else:
            self.session.warnings = list(warnings)
            done(outs)
        self.analysis.warnings.show_entries(self.session.warnings)

    def cancel_vehicle_job(self, note=""):
        """Stop a background vehicle run; nothing of it is shown."""
        if self._job is None:
            return
        self._job.cancel()
        self._job = None
        self._job_done = None
        self.job_timer.stop()
        if self.analysis is not None:
            tab = self.analysis.vehicle
            tab.set_running(False)
            tab.status.setText(note or "cancelled: no result shown")

    def wait_vehicle_job(self, timeout=600.0):
        """Process events until the background run ends (for scripts and
        tests)."""
        start = time.monotonic()
        while self._job is not None:
            if time.monotonic() - start > timeout:
                raise TimeoutError("the vehicle analysis did not finish")
            QApplication.processEvents()
            time.sleep(0.02)
            self._job_tick()

    # The 3D frames of the analyses.

    def set_animation(self, frames, times=None, index=None):
        """Take the 3D frames of a result and show one (the last by
        default).

        :param times: the time (s) of each frame, or None for frames
            without a time
        """
        tab = self.analysis.vehicle
        self.anim_timer.stop()
        tab.replay.stop()
        self.frames = frames
        self.timeline.set_times(
            _timeline.Timeline.untimed(len(frames)) if times is None
            else times)
        index = len(frames) - 1 if index is None else index
        tab.replay.set_count(len(frames), max(index, 0))
        tab.show_interval(None)
        if frames:
            self.timeline.seek_index(max(index, 0))
            self._show_frame(force=True)
        else:
            self._drawn = None
            tab.replay.label.setText("")
            tab.show_replay_time(None, False)

    def _show_frame(self, force=False):
        """Show the frame of the time of the timeline: the 3D pose, the
        slider, the label, and the cursors of the replay."""
        if not self.frames:
            return
        index = self.timeline.index
        label, geometries, pose, overlays = self.frames[index]
        if force or index != self._drawn:
            self._show(geometries, pose, overlays)
            self._drawn = index
        tab = self.analysis.vehicle
        tab.replay.set_index(index)
        tab.replay.label.setText(f"{label} ({index + 1} of "
                                 f"{len(self.frames)})")
        if self.active:
            tab.show_replay_time(float(self.timeline.times[index]))
        else:
            tab.show_replay_time(None, False)

    def on_frame(self, index):
        if not self.frames:
            return
        self.timeline.seek_index(index)
        self._show_frame()

    def on_seek(self, time):
        """A plot of the replay asks for ``time`` (s of the replay)."""
        if not self.active or not self.frames:
            return
        self.timeline.seek(time)
        self._show_frame()

    def on_interval(self, interval):
        """Play the part ``(start, end)`` (s) of the result only; None
        plays all of it again."""
        if not self.frames:
            return
        if interval is None:
            self.timeline.clear_interval()
        else:
            self.timeline.set_interval(*interval)
        tab = self.analysis.vehicle
        tab.replay.set_range(self.timeline.first, self.timeline.last,
                             self.timeline.index)
        tab.show_interval(None if self.timeline.whole()
                          or not self.active
                          else self.timeline.interval())
        tab.replay.full.setEnabled(not self.timeline.whole())
        self._show_frame()

    def on_rate(self, rate):
        self.timeline.rate = float(rate)

    def on_animate(self, on):
        if on and len(self.frames) > 1:
            self._last_tick = time.monotonic()
            self.anim_timer.start(self.ANIM_MS)
        else:
            self.anim_timer.stop()

    def toggle_play(self):
        play = self.analysis.vehicle.replay.play
        if play.isEnabled():
            play.toggle()

    def step_frame(self, step):
        """Show the frame ``step`` frames on (back for a negative one)."""
        if self.frames and self.analysis.vehicle.replay.isEnabled():
            self.timeline.seek_index(self.timeline.index + step)
            self._show_frame()

    def _anim_tick(self, elapsed=None):
        """Let the playback clock run on.

        :param elapsed: the seconds since the last tick; None reads the
            wall clock
        """
        if len(self.frames) < 2:
            self.anim_timer.stop()
            return
        now = time.monotonic()
        if elapsed is None:
            elapsed = now - self._last_tick
        self._last_tick = now
        self.timeline.advance(elapsed)
        self._show_frame()

    def _vehicle_frames(self, items, models):
        """Frames of vehicle poses: ``items`` of (label, vehicle pose).
        The box outline of the body is left out when the vehicle has a
        body shell."""
        geometries = _scene.vehicle_geometries(models)
        frames = []
        for label, vpose in items:
            pose = _scene.vehicle_view_pose(vpose)
            overlays = {}
            if self._vehicle_shell is None:
                overlays['vehicle_body'] = _scene.vehicle_body_segments(
                    geometries, pose)
            frames.append((label, geometries, pose, overlays))
        return frames

    def _load_vehicle_shell(self, stem, geometries):
        """The body shell of the vehicle file (its ``body``), placed over
        the middle of the wheels of the model, or None."""
        self._vehicle_shell = None
        try:
            body = self.session.vehicle_body(stem)
        except (OSError, ValueError) as exc:
            sess = self.session
            sess.warnings = sess.warnings + [sess._entry(
                'warning', 'vehicle', None,
                f"the body model is not shown: {exc}")]
            self.analysis.warnings.show_entries(sess.warnings)
            return
        if body is None:
            return
        mid = np.mean([g.hp['wheel_center'] for g in geometries], axis=0)
        mid[2] = 0.0
        self._vehicle_shell = (
            np.ascontiguousarray(_scene.MM * body['positions'] + mid,
                                 dtype='float32'),
            np.ascontiguousarray(body['normals'], dtype='float32'),
            np.ascontiguousarray(body['indices'].reshape(-1, 3),
                                 dtype='uint32'))

    def show_vehicle_design(self):
        """Show the picked vehicle at its design pose in the 3D view: the
        model in sight while no result is.  It is no result: the frames
        stay empty."""
        stem = self.session.vehicle_stem
        if stem is None or self.analysis is None:
            return
        tab = self.analysis.vehicle
        if self._vehicle_design is None or self._vehicle_design[0] != stem:
            try:
                out = self.session.vehicle_design(stem)
            except Exception as exc:
                tab.status.setText(f"the vehicle is not shown: {exc}")
                return
            geometries = _scene.vehicle_geometries(out['models'])
            self._load_vehicle_shell(stem, geometries)
            self._vehicle_design = (stem, self._vehicle_frames(
                [("design pose", out['pose'])], out['models'])[0])
        _, geometries, pose, overlays = self._vehicle_design[1]
        self._show(geometries, pose, overlays)

    def _show_current(self):
        """Draw the 3D view again: the frame of the timeline, else the
        design pose."""
        if self.frames:
            self._show_frame(force=True)
        else:
            self.show_vehicle_design()

    def _show(self, geometries, pose, overlays=None):
        """Pose the 3D view; the meshes are built again for other corner
        geometries (the objects, not their names: two vehicles share the
        names), and the camera frames the first ones."""
        self.view.set_shell(self._vehicle_shell)
        shown = tuple(geometries)
        if not (len(self._shown) == len(shown)
                and all(a is b for a, b in zip(self._shown, shown))):
            self.view.build(geometries, aim=not self._shown)
            self._shown = shown
        self.view.show_pose(geometries, pose, selected=self.selected,
                            overlays=overlays)


def build_app(controller):
    """Build the app on the pilot."""
    return SuspensionApp(mgr=controller.mgr)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
