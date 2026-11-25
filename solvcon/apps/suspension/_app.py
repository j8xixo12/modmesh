# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The vehicle suspension app on App > Vehicle suspension.

The app lays the vehicle out as the pilot does a domain: the 3D view in the
MDI area, the model tree docked on the left, the properties of the picked
item on the right, and the vehicle analyses with the messages below.  It
reads every result from a :class:`~._session.SuspensionSession` and moves
the 3D pose and the plot cursors together.
"""

import os
import time

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog,
                               QLabel, QMessageBox)

from ...pilot import base

from . import _engine
from . import _jobs
from . import _panel
from . import _scene
from . import _session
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
        self._hidden_docks = []
        #: The model tree item the properties show, ``(group, name)``, and
        #: the 3D name of its link, or None.
        self._picked = None
        self.selected = None
        #: The understeer gradient of each vehicle the Vehicle tab solved.
        self._understeer = {}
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
        #: The 3D frames of the last analysis: ``[(label, geometries,
        #: pose, overlays)]``.
        self.frames = []
        #: The body shell of the picked vehicle (see
        #: :meth:`_view.SuspensionView.set_shell`) and its design pose
        #: frame ``(stem, frame)``, or None.
        self._vehicle_shell = None
        self._vehicle_design = None
        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._anim_tick)

    #: The period of a played frame, in ms.
    ANIM_MS = 60
    #: The note of results a change of the vehicle dropped.
    VEHICLE_CHANGED = "the vehicle changed: run the analysis again"

    def populate_menu(self):
        self.add_action(
            "App", text=self.TITLE,
            tip="The suspension of a full vehicle: handling, braking, and "
                "the replay of a driving log",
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
        self._pycon.writeToHistory(f"suspension: {message}\n")

    def _on_error_closed(self):
        self.error_window = None
        self.error_label = None
        self._error_filter = None

    def _build_docks(self):
        handlers = {'vehicle': self.on_vehicle,
                    'step_steer': self.on_step_steer,
                    'vehicle_picked': self.on_vehicle_picked,
                    'vehicle_open': self.on_vehicle_open,
                    'vehicle_import': self.on_vehicle_import,
                    'vehicle_input_changed': self.on_vehicle_input_changed,
                    'log_open': self.on_log_open,
                    'log_replay': self.on_log_replay,
                    'vehicle_body': self.view.set_body_visible,
                    'handling': self.on_handling,
                    'vehicle_reference': self.on_vehicle_reference,
                    'longitudinal': self.on_longitudinal,
                    'frame': self.on_frame, 'animate': self.on_animate,
                    'vehicle_setup_changed': self.on_vehicle_setup_changed,
                    'vehicle_cancel': self.cancel_vehicle_job}
        self.tree = _panel.ModelTree()
        self.tree.selected = self.on_selected
        self.tree.save_clicked = self.on_save
        self.properties = _panel.PropertyPanel()
        self.properties.edited = self.on_property_edited
        self.analysis = _window.AnalysisPanel(handlers)
        for panel in (self.tree, self.properties):
            panel.setStyleSheet(self.analysis.styleSheet())
        main = self._mgr.mainWindow
        for title, widget, area in (
                ("Vehicle model", self.tree, Qt.LeftDockWidgetArea),
                ("Vehicle properties", self.properties,
                 Qt.RightDockWidgetArea),
                ("Vehicle analysis", self.analysis,
                 Qt.BottomDockWidgetArea)):
            dock = QDockWidget(title)
            dock.setWidget(widget)
            main.addDockWidget(area, dock)
            self.docks.append(dock)
        self.analysis.reset_layout.clicked.connect(self.reset_workspace)
        self.analysis.vehicle.show_vehicles(self.session.vehicles())
        self.on_vehicle_picked(self.analysis.vehicle.vehicle.currentData())

    def reset_workspace(self):
        if not self.docks:
            return
        main = self._mgr.mainWindow
        for dock in main.findChildren(QDockWidget):
            if dock.windowTitle() in ('Console', 'Terminal') \
                    and dock.isVisible():
                if dock not in self._hidden_docks:
                    self._hidden_docks.append(dock)
                dock.hide()
        for dock, area in zip(self.docks, (Qt.LeftDockWidgetArea,
                                           Qt.RightDockWidgetArea,
                                           Qt.BottomDockWidgetArea)):
            dock.setFloating(False)
            main.addDockWidget(area, dock)
            dock.show()
        main.resizeDocks(self.docks[:2], [250, 280], Qt.Horizontal)
        main.resizeDocks([self.docks[2]],
                         [max(340, int(main.height() * 0.60))], Qt.Vertical)

    def close(self):
        self.view.close()

    def _on_closed(self):
        self.anim_timer.stop()
        self.cancel_vehicle_job()
        for dock in self.docks:
            self._mgr.mainWindow.removeDockWidget(dock)
            dock.deleteLater()
        self.docks = []
        for dock in self._hidden_docks:
            dock.show()
        self._hidden_docks = []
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

    def on_property_edited(self, path, text):
        """A file value of the picked vehicle changed in the properties:
        every result of the vehicle before the change goes."""
        sess = self.session
        panel = self.properties
        stem = sess.vehicle_stem
        before = sess.edit_state()
        try:
            sess.edit(path, text)
        except Exception as exc:
            panel.edit_status.setText(f"not changed: {exc}")
            self._show_picked()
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
        self._drop_results(self.VEHICLE_CHANGED, keep_reference=True)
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

    def _drop_results(self, note="", keep_reference=False):
        """Drop every result of the picked vehicle and what was built from
        its data (the setup fields, the design pose, the body shell): the
        vehicle data changed.  ``note`` tells the user why; the reference
        handling curve is a chosen state to compare with, and stays with
        ``keep_reference``."""
        self.cancel_vehicle_job(note)
        tab = self.analysis.vehicle
        stem = self.session.vehicle_stem
        tab.clear_results(note, keep_reference=keep_reference)
        self._understeer = {}
        self.set_animation([])
        tab.show_vehicle_setup(self.session.vehicle_setup(stem))
        tab.apply_defaults(self.session.vehicle_defaults(stem))
        self._vehicle_design = None
        self.show_vehicle_design()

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
        if stem is None:
            return
        self.session.set_vehicle(stem)
        self._picked = self.selected = None
        # Another vehicle: the camera frames it.
        self._shown = ()
        # Nothing of the last vehicle stays: its results, its reference,
        # and its 3D frames.
        self._drop_results()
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

    def on_log_open(self):
        path, _ = QFileDialog.getOpenFileName(
            None, "Open a RaceChrono CSV export", "", "CSV (*.csv)")
        if path:
            self.set_log(path)

    def set_log(self, path):
        """Take ``path`` as the log of the replay: the replay results of
        another log go, and the GPS path of the log is read (a replay
        started before the path is there shows it with its result)."""
        tab = self.analysis.vehicle
        tab.set_log(path)
        self.on_vehicle_input_changed()
        if not path:
            return

        def done(outs):
            tab.show_track(outs[0])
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

        def done(outs):
            out = outs[0]
            tab = self.analysis.vehicle
            if out['completed']:
                self.set_animation(self._vehicle_frames(
                    [(f"log replay t = {t:.2f} s", p)
                     for t, p in zip(out['pose_times'], out['poses'])],
                    out['models']), index=0)
                tab.show_replay(out)
                tab.sync_replay_cursor(0)
            else:
                tab.status.setText(f"failed: {out['message']}")

        self._vehicle_run(
            f"replaying {os.path.basename(path)} ({length:.0f} s of the "
            "log)...",
            [('run_log_replay', (stem, path),
              {'start': start, 'length': length, 'gyro_axes': gyro_axes,
               'gyro_signs': gyro_signs, 'brake_bias': brake_bias,
               'drive_split': drive_split, 'setups': setups,
               'rigid_tire': rigid_tire})], done)

    def on_vehicle_input_changed(self):
        """A run input (speed, rack, brake bias, drive, the log) changed:
        the vehicle results shown are of the old inputs."""
        self.cancel_vehicle_job()
        self.analysis.vehicle.clear_results(
            "an input changed: run the analysis again")
        self.set_animation([])
        self.show_vehicle_design()

    def on_vehicle_setup_changed(self):
        """A vehicle setup field changed: the shown results are of the old
        setup, so they go (the reference stays: it is a chosen setup)."""
        self.cancel_vehicle_job()
        self.analysis.vehicle.clear_results(
            "the setup changed: run the analysis again")
        self.set_animation([])
        self.show_vehicle_design()

    def on_handling(self, stem, setups):
        def done(outs):
            out = outs[0]
            tab = self.analysis.vehicle
            if out['completed']:
                out['readouts'] = outs[1]
                ro = out['readouts']
                tab.show_handling(out, ro if ro['completed'] else None)
                st = out['steady']
                self.set_animation(self._vehicle_frames(
                    [(f"steady turn {a:.2f} g", p)
                     for a, p in zip(st['a_y'], st['poses'])],
                    st['models']))
            else:
                tab.status.setText(f"failed: {out['message']}")

        self._vehicle_run("solving the handling diagram...",
                          [('run_handling', (stem, setups), {}),
                           ('vehicle_readouts', (stem, setups), {})], done)

    def on_longitudinal(self, stem, brake_bias, drive_split, setups=None):
        def done(outs):
            out = outs[0]
            tab = self.analysis.vehicle
            if out['completed']:
                tab.show_longitudinal(out)
                brake = out['brake']['state']
                drive = out['traction']['state']
                items = [(f"braking {-a:.2f} g", p)
                         for a, p in zip(brake['a_x'], brake['poses'])]
                items += [(f"accelerating {a:.2f} g", p)
                          for a, p in zip(drive['a_x'], drive['poses'])]
                self.set_animation(self._vehicle_frames(
                    items, brake['models']), index=0)
            else:
                tab.status.setText(f"failed: {out['message']}")

        self._vehicle_run("solving the braking and the traction states...",
                          [('run_longitudinal',
                            (stem, brake_bias, drive_split, setups), {})],
                          done)

    def on_vehicle_reference(self):
        tab = self.analysis.vehicle
        if tab.last_handling is not None:
            tab.reference_handling = tab.last_handling
            tab.show_handling(tab.last_handling)

    def on_vehicle(self, stem, setups=None):
        def done(outs):
            out = outs[0]
            tab = self.analysis.vehicle
            if out['completed']:
                key = (stem, repr(sorted((setups or {}).items())))
                self._understeer[key] = out['understeer']
                tab.show_steady(out)
                st = out['steady']
                self.set_animation(self._vehicle_frames(
                    [(f"steady turn {a:.2f} g", p)
                     for a, p in zip(st['a_y'], st['poses'])],
                    st['models']))
            else:
                tab.status.setText(f"failed: {out['message']}")

        self._vehicle_run("solving the steady turns...",
                          [('run_vehicle', (stem,), {'setups': setups})],
                          done)

    def on_step_steer(self, stem, speed_kmh, rack_mm, setups=None):
        key = (stem, repr(sorted((setups or {}).items())))

        def done(outs):
            out = outs[0]
            tab = self.analysis.vehicle
            if out['completed']:
                self._understeer[key] = out['understeer']
                tab.show_step(out)
                self.set_animation(self._vehicle_frames(
                    [(f"step steer t = {t:.2f} s", p)
                     for t, p in zip(out['pose_times'], out['poses'])],
                    out['models']), index=0)
            else:
                tab.status.setText(f"failed: {out['message']}")

        self._vehicle_run("marching the step steer (4 s of driving)...",
                          [('run_step_steer',
                            (stem, speed_kmh, rack_mm,
                             self._understeer.get(key)),
                            {'setups': setups})], done)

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

    def set_animation(self, frames, index=None):
        """Keep the 3D frames of a result and show one (the last by
        default)."""
        tab = self.analysis.vehicle
        tab.clear_timeline()
        self.anim_timer.stop()
        self.frames = frames
        bar = tab.replay
        bar.play.blockSignals(True)
        bar.play.setChecked(False)
        bar.play.blockSignals(False)
        index = len(frames) - 1 if index is None else index
        bar.set_count(len(frames), max(index, 0))
        if frames:
            self.on_frame(max(index, 0))
        else:
            bar.label.setText("")

    def on_frame(self, index):
        if not self.frames:
            return
        index = max(0, min(int(index), len(self.frames) - 1))
        label, geometries, pose, overlays = self.frames[index]
        self._show(geometries, pose, overlays)
        tab = self.analysis.vehicle
        tab.replay.label.setText(f"{label} ({index + 1} of "
                                 f"{len(self.frames)})")
        tab.sync_replay_cursor(index)

    def on_animate(self, on):
        if on and self.frames:
            self.anim_timer.start(self.ANIM_MS)
        else:
            self.anim_timer.stop()

    def _anim_tick(self):
        if len(self.frames) < 2:
            self.anim_timer.stop()
            return
        # Loop: the slider drives the frame.
        slider = self.analysis.vehicle.replay.slider
        lo, hi = slider.minimum(), slider.maximum()
        slider.setValue(lo if slider.value() >= hi else slider.value() + 1)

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
        model in sight before any run and after the results are cleared.
        It is no result: the frames stay empty."""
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
        """Draw the 3D view again: the frame of the slider, else the
        design pose."""
        if self.frames:
            self.on_frame(self.analysis.vehicle.replay.slider.value())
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
