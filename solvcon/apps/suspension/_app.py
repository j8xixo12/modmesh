# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The vehicle suspension app on App > Vehicle suspension.

The app lays the vehicle out as the pilot does a domain: the 3D view in the
MDI area, the model tree docked on the left, the properties of the picked
item and the map of the driving log on the right, and the vehicle analyses
with the messages below.  It reads every result from a
:class:`~._session.SuspensionSession`, keeps the last result and two
saved replays per vehicle (:class:`~._results.ResultStore`), and moves the
3D pose and the plot cursors together along a
:class:`~._timeline.Timeline`.

A result stays in sight when an input changes: it is marked as the result
of other inputs until the analysis runs again.
"""

import json
import os
import time

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog,
                               QLabel, QMenu, QMessageBox, QToolButton)

from ...pilot import base

from . import _engine
from . import _jobs
from . import _panel
from . import _results
from . import _scene
from . import _session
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


class SuspensionApp(base.PilotFeature):
    """The suspension of a full vehicle: its data, its analyses, and the
    replay of a driving log.

    :ivar session: The :class:`~._session.SuspensionSession`, or None
        before the app opens or when the engine is missing.
    :ivar error: Why the app could not start, or None.
    """

    TITLE = "Vehicle suspension"
    LOG_CHANGED = "Log changed on disk. Open the log again."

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
        self.docks = []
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
            tip="The suspension of a full vehicle: the setup and the "
                "replay of a driving log",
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
                    'vehicle_input_changed': self.on_vehicle_input_changed,
                    'log_open': self.on_log_open,
                    'log_replay': self.on_log_replay,
                    'log_changed': self._show_stale,
                    'keep_run': self.on_keep_run,
                    'apply_run': self.on_apply_run,
                    'reset_setup': self.on_reset_setup,
                    'steer_ratio': self.on_steer_ratio,
                    'vehicle_body': self.view.set_body_visible,
                    'tire_guides': self.view.set_guides_visible,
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
        tab = self.analysis.vehicle
        button = QToolButton(tab.tasks)
        button.setText("Analyze")
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        for name in ("Corners", "Free driving", "Dampers", "Tires",
                     "Virtual tests"):
            menu.addAction(name)
        menu.triggered.connect(lambda action: self.on_analyze(action.text()))
        button.setMenu(menu)
        tab.tasks.setCornerWidget(button)
        track = self.analysis.vehicle.track_plot
        for panel in (self.tree, self.properties, track):
            panel.setStyleSheet(self.analysis.styleSheet())
        main = self._mgr.mainWindow
        self._hide_other_docks()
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

    def _hide_other_docks(self):
        for dock in self._mgr.mainWindow.findChildren(QDockWidget):
            if dock.windowTitle() in ('Console', 'Terminal') \
                    and dock.isVisible():
                self._hidden_docks.setdefault(dock, dock.size())
                dock.hide()

    def _restore_other_docks(self):
        # Qt otherwise leaves the console as tall as the analysis panel.
        main = self._mgr.mainWindow
        areas = Qt.DockWidgetArea
        for dock in main.findChildren(QDockWidget):
            if dock not in self._hidden_docks:
                continue
            size = self._hidden_docks[dock]
            dock.show()
            if dock.isFloating():
                continue
            area = main.dockWidgetArea(dock)
            if area in (areas.TopDockWidgetArea, areas.BottomDockWidgetArea):
                main.resizeDocks([dock], [size.height()],
                                 Qt.Orientation.Vertical)
            elif area in (areas.LeftDockWidgetArea, areas.RightDockWidgetArea):
                main.resizeDocks([dock], [size.width()],
                                 Qt.Orientation.Horizontal)
        self._hidden_docks.clear()

    def reset_workspace(self):
        if not self.docks:
            return
        main = self._mgr.mainWindow
        self._hide_other_docks()
        tree, properties, analysis, track = self.docks
        for dock, area in ((tree, Qt.LeftDockWidgetArea),
                           (track, Qt.RightDockWidgetArea),
                           (properties, Qt.RightDockWidgetArea),
                           (analysis, Qt.BottomDockWidgetArea)):
            dock.setFloating(False)
            main.addDockWidget(area, dock)
        analysis.show()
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
        self.cancel_vehicle_job()
        if self.analysis is not None and self._inputs_of is not None:
            self._left[self._inputs_of] = (
                self.analysis.vehicle.input_state(), self._inputs)
        self._inputs_of = None
        for dock in self.docks:
            self._mgr.mainWindow.removeDockWidget(dock)
            dock.deleteLater()
        self.docks = []
        self._shortcuts = []
        if self._corner is not None:
            self._mgr.mainWindow.setCorner(Qt.BottomRightCorner,
                                           self._corner)
            self._corner = None
        self.frames = []
        self.active = False
        self._restore_other_docks()
        self.tree = self.properties = self.analysis = None
        self._shown = ()
        self._vehicle_design = None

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
        if self.analysis is None or self.session is None:
            return
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        controls = self.session.setup_controls(stem)
        defaults = self.session.vehicle_defaults(stem)
        tab.show_vehicle_setup(*controls)
        tab.apply_defaults(defaults)

    def on_reset_setup(self):
        """Return to the current model, including edits made in the tree."""
        if self.analysis is None or self.session is None:
            return
        try:
            self._show_vehicle_inputs()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.analysis.vehicle.status.setText(f"Setup not reset: {exc}")
            self._show_stale()
            return
        self.on_vehicle_input_changed()

    def on_keep_run(self, slot):
        """Retain a complete replay with its model inputs."""
        if self.analysis is None or self.session is None:
            return
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        self._show_stale()
        if not self.results.can_pin(stem):
            return
        try:
            self.results.pin(stem, slot)
        except ValueError as exc:
            tab.status.setText(str(exc))
        tab.comparison.show_runs(self.results, stem)

    def on_apply_run(self, slot):
        """Restore the setup without replacing a different vehicle model."""
        if self.analysis is None or self.session is None:
            return
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        saved = self.results.summary(stem, slot)
        if saved is None:
            return
        try:
            if self.session.model_data(stem) != saved['inputs']['model']:
                raise ValueError("the vehicle model has changed")
            tab.apply_setup(saved['inputs'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            tab.status.setText(f"Setup {slot} not applied: {exc}")
            return
        self.on_vehicle_input_changed()
        tab.tasks.setCurrentIndex(0)
        tab.status.setText(f"Applied setup {slot} in memory. "
                           "The current log and window are unchanged.")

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
        if stem is None or self.analysis is None or self.session is None:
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

    def on_analyze(self, name):
        """Open a snapshot without changing the replay or the saved pair."""
        from . import (_corners, _dampers, _free_driving, _tire_analysis,
                       _virtual_tests)

        if self.analysis is None or self.session is None:
            return
        tab = self.analysis.vehicle
        page = tab.driving
        stem = self.session.vehicle_stem
        try:
            if name == "Tires":
                return _tire_analysis.open_tires(
                    tab, self.results, stem, page.driver)
            if name == "Dampers":
                out = self.results.get(stem)
                if not out or 'dampers' not in out or self.results.stale(stem):
                    raise ValueError("Calculate motion with current inputs.")
                dialog = _dampers.open_dampers(tab, out)
                tab.replay.frame_shown.connect(dialog.follow_frame)
                dialog.seeked.connect(lambda t: self._seek_sample(out, t))
                if self.active and self.frames:
                    dialog.set_time(self.timeline.times[self.timeline.index])
                title = f"Dampers | {stem} | {os.path.basename(out['path'])}"
                if out.get('stop_reason'):
                    title += " (partial)"
                dialog.setWindowTitle(title)
                return dialog
            if name == "Virtual tests":
                vehicle = self.session._vehicle(stem, tab.setups())
                return _virtual_tests.open_tests(tab, vehicle)

            index = page.reference.currentIndex()
            if index <= 0 or page.log is None or page.driver is None:
                raise ValueError("Open a log and select a Ref lap in Driving.")
            ref = page.driver['laps'][index - 1][0]
            speed = page.driver['speed_index']
            if name == "Corners":
                dialog = _corners.open_corners(tab, page.log, ref, speed)
            else:
                vehicle = self.session._vehicle(stem, tab.setups())
                shell = (self._vehicle_shell if self._vehicle_design
                         and self._vehicle_design[0] == stem else None)
                dialog = _free_driving.open_free_driving(
                    tab, page.log, ref, speed, vehicle, mgr=self._mgr,
                    shell=shell)
            path = os.path.basename(tab.log_path or "")
            dialog.setWindowTitle(f"{dialog.windowTitle()} | {path}")
            return dialog
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            tab.status.setText(f"{name}: {exc}")

    def on_log_open(self):
        path, _ = QFileDialog.getOpenFileName(
            None, "Open a RaceChrono CSV export", "", "CSV (*.csv)")
        if path:
            self.set_log(path, reload=True)

    def set_log(self, path, reload=False):
        """Load driver data and map independently of replay success."""
        if self.analysis is None or self.session is None:
            return
        tab = self.analysis.vehicle
        if path == tab.log_path and tab.driving.driver and not reload \
                and tab.log_revision == _session.log_revision(path):
            return
        self.cancel_vehicle_job()
        tab.set_log(path)
        self.on_vehicle_input_changed()
        # The place on the map of the last log goes with it.
        self._show_frame()
        if not path:
            return
        stem = self.session.vehicle_stem

        def done(outs):
            out = outs[0]
            if (out['completed']
                    and out['revision'] != _session.log_revision(path)):
                out = {'completed': False, 'message': self.LOG_CHANGED}
                self._show_stale()
            tab.driving.show_log(out)
            if not out['completed']:
                tab.show_track(out)
                tab.status.setText(out['message'])
                return
            tab.log_revision = out['revision']
            tab.show_track(out['track'])
            tab.mark_replay(self.results.get(stem))
            self._show_stale()
            driver = out['driver']
            tab.status.setText(f"{os.path.basename(path)}: "
                               f"{driver['time'][-1]:.0f} s of driving, "
                               f"{len(driver['laps'])} lap spans.")

        self._vehicle_run(
            f"reading {os.path.basename(path)}...",
            [('read_log', (path,), {})], done)

    def on_log_replay(self, stem, path, start, length, gyro_axes,
                      gyro_signs, brake_bias, drive_split, setups=None,
                      rigid_tire=False):
        if not path or self.analysis is None:
            return
        tab = self.analysis.vehicle
        self.results.begin_replay(stem)
        self._show_stale()
        revision = _session.log_revision(path)
        if tab.driving.driver and tab.log_revision != revision:
            tab.status.setText(self.LOG_CHANGED)
            return
        inputs = tab.inputs()

        def done(outs):
            out = outs[0]
            if not out['completed']:
                tab.status.setText(f"failed: {out['message']}")
                return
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
        comparing = tab.tasks.currentWidget() is tab.comparison
        if out is not None and 'revision' in out:
            path = os.path.abspath(tab.log_path) if tab.log_path else None
            changed = (path == out['path']
                       and tab.log_revision != out['revision'])
            self.results.change(stem, 'log_revision', "log file",
                                "as replayed", "changed" if changed
                                else "as replayed")
        if out is not None and 'inputs' in out:
            try:
                changed = (self.session.model_data(stem)
                           != out['inputs']['model'])
            except (OSError, KeyError, TypeError, ValueError):
                changed = True
            self.results.change(stem, 'model', "vehicle model", "as replayed",
                                "changed or unreadable" if changed
                                else "as replayed")
        tab.show_stale(self.results.describe(stem))
        if comparing:
            tab.comparison.show_runs(self.results, stem)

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

    def _sync_docks(self):
        if self.analysis is None:
            return
        main = self._mgr.mainWindow
        tree, properties, _, track = self.docks
        tab = self.analysis.vehicle
        page = tab.tasks.currentIndex()
        tab.update_steer_note()
        replay = page == _window.REPLAY_PAGE
        main.setCorner(Qt.BottomRightCorner, Qt.BottomDockWidgetArea
                       if replay else Qt.RightDockWidgetArea)
        tree.setVisible(page == 0)
        properties.setVisible(page == 0)
        track.setVisible(replay)
        if page != 0 and not replay:
            return
        sizes = ([self.MAP_WIDTH] if replay else
                 [self.TREE_WIDTH, self.SIDE_WIDTH])
        main.resizeDocks(
            [track] if replay else [tree, properties],
            [int(min(max(share * main.width(), least), most))
             for share, least, most in sizes], Qt.Horizontal)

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
            if tab.tasks.currentWidget() is tab.comparison:
                self._show_stale()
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
        if not tab.status.text():
            tab.status.setText("Open a log and calculate motion to replay it.")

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

    def _show_frame(self, force=False, inspect=False):
        """Show the frame of the time of the timeline: the 3D pose, the
        slider, the label, and the cursors of the replay."""
        if not self.frames or self.analysis is None or self.session is None:
            return
        index = self.timeline.index
        stamp = float(self.timeline.times[index])
        run = self.results.get(self.session.vehicle_stem) if self.active \
            else None
        label, geometries, pose, overlays = self.frames[index]
        if force or index != self._drawn:
            replay = dict(run, frame_time=stamp) if run is not None else None
            self._show(geometries, pose, overlays, replay)
            self._drawn = index
        tab = self.analysis.vehicle
        tab.replay.set_index(index)
        tab.replay.label.setText(f"{label} ({index + 1} of "
                                 f"{len(self.frames)})")
        if self.active:
            tab.show_replay_time(stamp)
            # Damper samples can be more frequent than saved 3D poses.
            tab.replay.frame_shown.emit(run, self.timeline.time if inspect
                                        else stamp)
        else:
            tab.show_replay_time(None, False)

    def _seek_sample(self, run, seconds):
        """Let a damper snapshot seek only its own visible replay."""
        if (self.analysis is None or self.session is None or not self.active
                or not self.frames):
            return
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        if (tab.tasks.currentIndex() != _window.REPLAY_PAGE
                or self.results.get(stem) is not run):
            return
        tab.replay.play.setChecked(False)
        self.timeline.seek(seconds)
        self._show_frame(inspect=True)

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

    def _show(self, geometries, pose, overlays=None, replay=None):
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
                            overlays=overlays, replay=replay)


def build_app(controller):
    """Build the app on the pilot."""
    return SuspensionApp(mgr=controller.mgr)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
