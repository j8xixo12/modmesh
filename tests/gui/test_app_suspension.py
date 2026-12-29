# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The vehicle suspension app in a live pilot window: the model tree edits
the vehicle and both axles, a change of an input marks the results of the
old input and keeps them in sight, the analyses draw their plots and
their 3D frames on a timeline, and the 3D view navigates.

The engine is a build option, so these tests skip where it is not built.
"""

import gc
import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from solvcon import pilot, testing

ENGINE = None
if pilot.enable:
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import (
        QApplication, QDockWidget, QLabel, QWidget, QWidgetItem,
    )

    from solvcon.apps.suspension import _app, _appearance, _engine, _track

    try:
        ENGINE = _engine.load()
    except _engine.EngineUnavailable:
        ENGINE = None

DATA = os.path.join(os.path.dirname(__file__), os.pardir, 'data',
                    'multibody')


class _Fixture(object):

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.area = self.mgr.mdiArea

    def _open(self, engine=ENGINE, vehicle=None):
        feature = _app.SuspensionApp(mgr=self.mgr, engine=engine)
        # The vehicle runs in place: a click gives its result at once.
        feature.background = False
        self.addCleanup(self._dispose, feature)
        feature.open()
        QApplication.processEvents()
        if vehicle is not None:
            tab = feature.analysis.vehicle
            tab.vehicle.setCurrentIndex(tab.vehicle.findData(vehicle))
        return feature

    def _replay(self, feature, length=3.0):
        """Replay the synthetic log: a result with its plots and its 3D
        frames."""
        vehicle = feature.analysis.vehicle
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        vehicle.log_length.setValue(length)
        vehicle.log_run.click()

    def _dispose(self, feature):
        feature.close()
        if feature.error_window is not None:
            feature.error_window.close()
        QApplication.processEvents()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def _copy(self, name='coilover_car'):
        """A copy of a bundled vehicle and its two corner files in a
        temporary folder; the path of the vehicle file."""
        from solvcon.multibody.suspension import car, model
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with open(os.path.join(car.DATA_DIR, f'{name}.json')) as fobj:
            data = json.load(fobj)
        for axle in ('front', 'rear'):
            shutil.copy(model.DATA_DIR / f"{data[axle]}.json",
                        os.path.join(tmp.name, f"{axle}.json"))
            data[axle] = f"{axle}.json"
        path = os.path.join(tmp.name, 'car.json')
        with open(path, 'w') as fobj:
            json.dump(data, fobj)
        return path


@testing.requires_live_window
@unittest.skipUnless(ENGINE, "the multibody engine is not installed")
class SuspensionAppTC(_Fixture, unittest.TestCase):

    def _dock(self, title, area):
        main = self.mgr.mainWindow
        dock = QDockWidget(title)
        dock.setWidget(QWidget())
        main.addDockWidget(area, dock)
        self.addCleanup(dock.deleteLater)
        self.addCleanup(main.removeDockWidget, dock)
        return dock

    def test_layout_restores_only_the_docked_painter_it_hid(self):
        main = self.mgr.mainWindow
        main.show()
        shown, hidden, floating = [
            self._dock("Painter", Qt.RightDockWidgetArea) for _ in range(3)]
        shown.show()
        hidden.hide()
        floating.setFloating(True)
        floating.show()
        QApplication.processEvents()
        feature = self._open()
        self.assertTrue(shown.isHidden())
        self.assertTrue(floating.isVisible())
        feature.reset_workspace()
        feature.close()
        self.assertTrue(shown.isVisible())
        self.assertTrue(hidden.isHidden())
        self.assertTrue(floating.isVisible())

    def test_close_restores_the_size_of_hidden_docks(self):
        main = self.mgr.mainWindow
        self.addCleanup(main.resize, main.size())
        main.resize(1400, 850)
        main.show()
        console = self._dock("Console", Qt.BottomDockWidgetArea)
        painter = self._dock("Painter", Qt.RightDockWidgetArea)
        console.show()
        painter.show()
        QApplication.processEvents()
        main.resizeDocks([console], [180], Qt.Vertical)
        main.resizeDocks([painter], [360], Qt.Horizontal)
        QApplication.processEvents()
        before = console.height(), painter.width()

        feature = self._open()
        self.assertTrue(console.isHidden())
        self.assertTrue(painter.isHidden())
        feature.analysis.reset_layout.click()
        feature.analysis.vehicle.mx5.click()
        feature.close()
        QApplication.processEvents()
        self.assertTrue(console.isVisible())
        self.assertTrue(painter.isVisible())
        self.assertEqual(before, (console.height(), painter.width()))

    def test_close_keeps_a_reopened_dock_size(self):
        main = self.mgr.mainWindow
        self.addCleanup(main.resize, main.size())
        height = 210
        # Allow room for any Painter docks restored above the terminal.
        main.resize(1400, max(850, main.minimumSizeHint().height() + height))
        main.show()
        terminal = self._dock("Terminal", Qt.BottomDockWidgetArea)
        painter = self._dock("Painter", Qt.RightDockWidgetArea)
        terminal.show()
        painter.show()
        QApplication.processEvents()
        before = terminal.height()
        feature = self._open()
        feature.analysis.vehicle.mx5.click()
        main.removeDockWidget(painter)
        terminal.show()
        main.resizeDocks([terminal], [height], Qt.Vertical)
        QApplication.processEvents()
        changed = terminal.height()
        self.assertEqual(height, changed)
        self.assertNotEqual(before, changed)
        feature.close()
        QApplication.processEvents()
        self.assertEqual(changed, terminal.height())
        self.assertTrue(painter.isHidden())

    def test_properties_stay_clear_of_the_analysis_after_resizing(self):
        main = self.mgr.mainWindow
        self.addCleanup(main.resize, main.size())
        main.resize(1600, 800)
        main.show()
        feature = self._open()
        tab = feature.analysis.vehicle
        _, properties, analysis, track = feature.docks

        def check_setup():
            for _ in range(3):
                QApplication.processEvents()
            self.assertTrue(properties.isVisible())
            self.assertTrue(analysis.isVisible())
            self.assertFalse(track.isVisible())
            self.assertFalse(properties.geometry().intersects(
                analysis.geometry()))
            self.assertTrue(tab.mx5.isVisible())

        check_setup()
        self.assertGreater(properties.geometry().bottom(), analysis.y())
        tab.mx5.click()
        main.resize(1000, 650)
        feature.tracklab.back.click()
        check_setup()
        feature.reset_workspace()
        check_setup()
        tab.tasks.setCurrentIndex(1)
        QApplication.processEvents()
        self.assertTrue(track.isVisible())
        self.assertFalse(track.geometry().intersects(analysis.geometry()))
        tab.tasks.setCurrentIndex(0)
        check_setup()

        main.resize(1600, 800)
        check_setup()
        self.assertGreater(properties.geometry().bottom(), analysis.y())
        main.resize(1000, 650)
        check_setup()

    def test_setup_and_replay_keep_separate_dock_widths(self):
        main = self.mgr.mainWindow
        self.addCleanup(main.resize, main.size())
        main.resize(1600, 800)
        main.show()
        feature = self._open()
        tab = feature.analysis.vehicle
        tree, properties, _, track = feature.docks

        def switch(page):
            tab.tasks.setCurrentIndex(page)
            QApplication.processEvents()

        defaults = tree.width(), properties.width()
        main.resizeDocks([tree, properties], [235, 410], Qt.Horizontal)
        QApplication.processEvents()
        custom = tree.width(), properties.width()
        self.assertNotEqual(defaults, custom)
        switch(1)
        default_map = track.width()
        main.resizeDocks([track], [360], Qt.Horizontal)
        QApplication.processEvents()
        custom_map = track.width()
        self.assertNotEqual(default_map, custom_map)
        self.assertNotEqual(custom[1], custom_map)
        switch(0)
        self.assertEqual(custom, (tree.width(), properties.width()))
        tab.mx5.click()
        feature.tracklab.back.click()
        switch(1)
        self.assertEqual(custom_map, track.width())
        switch(0)
        self.assertEqual(custom, (tree.width(), properties.width()))

        feature.analysis.reset_layout.click()
        QApplication.processEvents()
        self.assertEqual(defaults, (tree.width(), properties.width()))
        switch(1)
        self.assertEqual(default_map, track.width())

    def test_task_changes_respect_moved_and_floating_properties(self):
        main = self.mgr.mainWindow
        self.addCleanup(main.resize, main.size())
        main.resize(1600, 850)
        main.show()
        feature = self._open()
        tab = feature.analysis.vehicle
        tree, properties, _, _ = feature.docks

        def round_trip():
            tab.mx5.click()
            feature.tracklab.back.click()
            tab.tasks.setCurrentIndex(1)
            QApplication.processEvents()
            tab.tasks.setCurrentIndex(0)
            QApplication.processEvents()

        properties.setFloating(True)
        properties.resize(390, 345)
        properties.show()
        QApplication.processEvents()
        size = properties.size()
        round_trip()
        self.assertTrue(properties.isFloating())
        self.assertEqual(size, properties.size())
        properties.setFloating(False)
        main.addDockWidget(Qt.LeftDockWidgetArea, properties)
        QApplication.processEvents()
        width = tree.width()
        round_trip()
        self.assertEqual(main.dockWidgetArea(properties),
                         Qt.LeftDockWidgetArea)
        self.assertEqual(width, tree.width())

    def _capture(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "turn.npz")
        samples = 101
        time = np.arange(samples, dtype='float64') * 0.003
        corners = np.zeros((samples, 4), dtype='float64')
        xyz = np.zeros((samples, 3), dtype='float64')
        pose = xyz.copy()
        pose[:, 2] = 2.0 * time
        centers = np.zeros((samples, 4, 3), dtype='float64')
        centers[:, :, 0] = [1.2, 1.2, -1.1, -1.1]
        centers[:, :, 1] = [0.75, -0.75, 0.75, -0.75]
        centers[:, :, 2] = -0.18
        loads = corners + [2300, 2400, 2500, 2600]
        loads[:, 0] += 1000.0 * time
        np.savez(
            path, time_s=time + 4, steer_rad=time, throttle=time, brake=time,
            clutch=time, gear=np.ones(samples, dtype='int64'),
            engine_rpm=3500 + time, speed_m_s=10 + time,
            steering_torque_nm=time, rack_m=time / 100,
            yaw_rate_rad_s=2 + 0 * time, rpy_rad=pose, position_m=xyz,
            acceleration_m_s2=xyz, angular_velocity_rad_s=xyz,
            centers_m=centers, heading_rad=corners, travel_m=corners,
            fx_n=corners, fy_n=corners, fz_n=loads, capacity_n=loads,
            wheel_rate_rad_s=corners, aligning_nm=corners, slip_x=corners,
            slip_y=corners, slip_vx_m_s=corners, slip_vy_m_s=corners,
            brake_torque_nm=corners, drive_torque_nm=corners)
        return path

    def test_open_simulation_preserves_vehicle_and_log(self):
        feature = self._open(vehicle='road_car')
        self._replay(feature)
        tab = feature.analysis.vehicle
        previous = (tab.log_path, tab.vehicle.currentData(),
                    tab.replay.slider.value(), feature.timeline.index)
        old_plot = tab.replay_panels[0].plot
        old_labels = old_plot.labels()
        self.assertTrue(old_labels)
        with mock.patch.object(_app.QFileDialog, 'getOpenFileName',
                               return_value=(self._capture(), '')), \
                mock.patch('tracklab.tools.private_replay.protect') as protect:
            tab.open_simulation.click()
        protect.assert_called_once_with()
        view = feature.simulation
        view.resize(1000, 650)
        QApplication.processEvents()
        self.assertTrue(view.isVisible())
        self.assertEqual((1000, 650), view.size().toTuple())
        self.assertTrue(view.rect().contains(view.bar.geometry()))
        self.assertTrue(view.chassis.body_visible.isChecked())
        self.assertEqual(101, view.timeline.count)
        self.assertIn("Start 4.000 s", view.bar.label.text())
        self.assertEqual(73, len(view.plots.channels))
        self.assertNotIn('speed_log', view.plots.channels)
        panels = view.plots.panels
        self.assertEqual(3, len(panels))
        start = view.chassis.scene.grab().toImage()
        panels[0].plot.seeked.emit(0.151)
        self.assertEqual(50, view.bar.slider.value())
        self.assertNotEqual(start, view.chassis.scene.grab().toImage())
        self.assertEqual(2450, view.chassis.readouts[0][1].value())
        self.assertIn("36.5 km/h", view.summary.text())
        panels[1].plot.selected.emit(0.09, 0.18)
        view.bar.slider.setValue(99)
        self.assertEqual(60, view.timeline.index)
        view.plots.add_plot.click()
        self.assertEqual(4, len(panels))
        for panel in panels:
            self.assertAlmostEqual(0.18, panel.plot.cursor)
            self.assertEqual(view.timeline.interval(), panel.plot.interval)
        view.bar.full.click()
        self.assertTrue(view.timeline.whole())
        for index in range(view.preset.count()):
            view.preset.textActivated.emit(view.preset.itemText(index))
            for panel in panels:
                self.assertTrue(panel.plot.labels())
                self.assertAlmostEqual(0.18, panel.plot.cursor)
                self.assertIsNone(panel.plot.interval)
        with mock.patch.object(_app._simview.time, 'monotonic',
                               side_effect=[4.0, 4.1, 4.106, 4.112]):
            view.bar.play.click()
            self.assertTrue(view.timer.isActive())
            view.bar.slider.setValue(12)
            view.bar.rate.setCurrentIndex(view.bar.rate.findData(2.0))
            self.assertEqual(14, view.timeline.index)
            view._tick()
            self.assertEqual(18, view.timeline.index)
        view.close()
        self.assertFalse(view.timer.isActive())
        self.assertIsNone(feature.simulation)
        self.assertEqual(previous, (
            tab.log_path, tab.vehicle.currentData(), tab.replay.slider.value(),
            feature.timeline.index))
        self.assertEqual(old_labels, old_plot.labels())

    @mock.patch('tracklab.tools.private_replay.protect')
    def test_cancel_and_bad_capture_leave_the_simulation_available(
            self, protect):
        feature = self._open()
        button = feature.analysis.vehicle.open_simulation
        path = self._capture()
        with mock.patch.object(_app.QFileDialog, 'getOpenFileName',
                               side_effect=[(path, ''), ('', ''),
                                            (path + '.missing', '')]), \
                mock.patch.object(_app.QMessageBox, 'warning') as warning:
            button.click()
            view = feature.simulation
            view.bar.slider.setValue(12)
            button.click()
            warning.assert_not_called()
            button.click()
            warning.assert_called_once()
            self.assertEqual(2, protect.call_count)
            self.assertIs(view, feature.simulation)
            self.assertEqual(12, view.timeline.index)
        feature.close()
        self.assertIsNone(feature.simulation)

    def test_refused_protection_blocks_open_simulation(self):
        feature = self._open()
        with mock.patch.object(_app.QFileDialog, 'getOpenFileName',
                               return_value=('unread.npz', '')), \
                mock.patch('tracklab.tools.private_replay.protect',
                           side_effect=RuntimeError('cannot protect')), \
                mock.patch.object(_app._simresult, 'load') as read, \
                mock.patch.object(_app.QMessageBox, 'warning') as warning:
            feature.analysis.vehicle.open_simulation.click()
            read.assert_not_called()
            warning.assert_called_once()
            self.assertIn('cannot protect', warning.call_args.args[-1])
        self.assertIsNone(feature.simulation)

    def test_mx5_shares_the_window_and_restores_the_paused_log(self):
        self.mgr.mainWindow.show()
        feature = self._open(vehicle='road_car')
        self._replay(feature, length=2.0)
        tab = feature.analysis.vehicle
        feature.on_frame(5)
        child = feature.view.subwin
        panels = list(tab.replay_panels)
        docks = [dock.isHidden() for dock in feature.docks]
        actions = [*feature._shortcuts, *feature.view.actions.values()]
        enabled = [action.isEnabled() for action in actions]
        before = (tab.log_path, tab.vehicle.currentData(),
                  tab.tasks.currentWidget(), tab.replay.slider.value(),
                  feature.timeline.index)
        self.assertTrue(tab.mx5.isVisible())
        tab.replay.play.click()
        self.assertTrue(feature.anim_timer.isActive())
        tab.mx5.click()
        QApplication.processEvents()
        panel = feature.tracklab
        self.assertIs(child, feature.view.subwin)
        self.assertTrue(child.widget().isAncestorOf(panel))
        self.assertTrue(panel.isVisible())
        self.assertFalse(panel.tune.isWindow())
        self.assertFalse(feature.anim_timer.isActive())
        self.assertFalse(tab.replay.play.isChecked())
        self.assertTrue(all(dock.isHidden() for dock in feature.docks))
        self.assertFalse(any(action.isEnabled() for action in actions))
        panel.models.profile.setCurrentText("Cup")
        panel.models.thermal.click()
        panel.back.click()
        QApplication.processEvents()
        self.assertTrue(panel.isHidden())
        self.assertEqual(docks, [dock.isHidden() for dock in feature.docks])
        self.assertEqual(enabled, [action.isEnabled() for action in actions])
        self.assertEqual(panels, tab.replay_panels)
        self.assertEqual(before, (
            tab.log_path, tab.vehicle.currentData(), tab.tasks.currentWidget(),
            tab.replay.slider.value(), feature.timeline.index))
        tab.mx5.click()
        self.assertIs(feature.tracklab, panel)
        self.assertEqual('cup', panel.tune.model.profile)
        self.assertTrue(panel.tune.model.thermal)

    def test_switching_workspaces_leaves_no_layout_item_wrappers(self):
        def items():
            gc.collect()
            return {id(obj) for obj in gc.get_objects()
                    if isinstance(obj, QWidgetItem)}

        self.mgr.mainWindow.show()
        feature = self._open()
        before = items()
        toolbar = feature.view.toolbar
        grid = feature.view.panes[0].handle.parentWidget()
        for _ in range(2):
            feature.analysis.vehicle.mx5.click()
            self.assertTrue(toolbar.isHidden())
            self.assertTrue(grid.isHidden())
            feature.tracklab.back.click()
            self.assertFalse(toolbar.isHidden())
            self.assertFalse(grid.isHidden())
        feature.close()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(items() - before)

    def test_close_and_reopen_during_mx5_solves(self):
        feature = self._open()
        feature.analysis.vehicle.mx5.click()
        panel = feature.tracklab
        panel.tune.method.setCurrentIndex(panel.tune.method.findData("verify"))
        panel.tune.compare.click()
        self.assertTrue(panel.busy)
        self.assertFalse(panel.back.isEnabled())
        job = panel.tune.job
        feature.close()
        self.assertFalse(job.isRunning())
        self.assertIsNone(feature.tracklab)
        QApplication.processEvents()
        feature.open()
        QApplication.processEvents()
        feature.analysis.vehicle.mx5.click()
        other = feature.tracklab
        self.assertIsNot(panel, other)
        drive = next(index for index in range(other.tabs.count())
                     if other.tabs.tabText(index) == 'Drive')
        other.tabs.setCurrentIndex(drive)
        other.runs.setCurrentWidget(other.circuit)
        other.circuit.run_button.click()
        self.assertTrue(other.busy)
        thread = other.circuit.session.thread
        feature.close()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(feature.tracklab)

    def test_only_the_vehicle_analyses_are_there(self):
        from PySide6.QtWidgets import QTabWidget
        feature = self._open()
        self.assertEqual(
            ["Vehicle model", "Vehicle properties", "Vehicle analysis",
             "Track map"],
            [dock.windowTitle() for dock in feature.docks])
        tabs = feature.analysis.findChildren(QTabWidget)
        self.assertEqual([feature.analysis.vehicle.tasks], tabs)
        self.assertEqual(
            ["Setup", "Log replay"],
            [tabs[0].tabText(it) for it in range(tabs[0].count())])
        # A vehicle is picked and stands in the 3D view at once.
        self.assertIsNotNone(feature.session.vehicle_stem)
        self.assertEqual(4, len(feature._shown))
        self.assertEqual(['Vehicle', 'Front axle', 'Rear axle'],
                         [feature.tree.tree.topLevelItem(it).text(0)
                          for it in range(3)])

    def test_static_quality_returns_after_pose_updates_stop(self):
        from PySide6.QtCore import QEventLoop, QTimer
        feature = self._open()
        feature.show_vehicle_design()
        self.assertTrue(feature.view._motion_quality)
        loop = QEventLoop()
        QTimer.singleShot(600, loop.quit)
        loop.exec()
        self.assertFalse(feature.view._motion_quality)
        feature.show_vehicle_design()
        self.assertTrue(feature.view._motion_quality)

    def test_component_search_filters_and_restores_external_selection(self):
        feature = self._open()
        tree = feature.tree
        names = tree.names()
        self.assertGreater(len(names), 1)
        tree.search.setText('no such component 987654321')
        self.assertFalse(tree.search_empty.isHidden())
        tree.search.setText('vehicle data')
        self.assertTrue(tree.search_empty.isHidden())
        self.assertFalse(tree._items[('Vehicle', 'vehicle data')].isHidden())
        hidden = ('Rear axle', 'spring')
        self.assertTrue(tree._items[hidden].isHidden())
        self.assertTrue(tree.select(*hidden))
        self.assertEqual('', tree.search.text())
        self.assertEqual(hidden, tree.current())
        self.assertFalse(tree.select('Rear axle', 'no such part'))

    def test_tree_expansion_and_selection_survive_a_refresh(self):
        feature = self._open()
        tree = feature.tree
        group = tree.tree.topLevelItem(1)
        name = group.text(0)
        group.setExpanded(False)
        tree.select('Rear axle', 'spring')
        feature.refresh()
        group = tree.tree.topLevelItem(1)
        self.assertEqual(name, group.text(0))
        self.assertFalse(group.isExpanded())
        self.assertEqual(('Rear axle', 'spring'), tree.current())
        tree.search.setText(name)
        self.assertTrue(group.isExpanded())
        tree.search.clear()
        self.assertFalse(group.isExpanded())

    def test_messages_open_on_demand_without_resizing_the_charts(self):
        feature = self._open()
        panel = feature.analysis
        panel.vehicle.tasks.setCurrentIndex(1)
        self.mgr.mainWindow.show()
        QApplication.processEvents()
        width = panel.vehicle.replay_scroll.width()
        panel.warnings.show_entries([
            {'level': 'info', 'message': 'Log opened.'},
            {'level': 'error', 'message': 'The model could not be solved.'}])
        self.assertFalse(panel.warnings.isVisible())
        self.assertIn('1 to check', panel.messages.text())
        panel.messages.click()
        QApplication.processEvents()
        self.assertTrue(panel.warnings.isVisible())
        self.assertTrue(panel.warnings.item(0).isHidden())
        self.assertFalse(panel.warnings.item(1).isHidden())
        panel.show_info.click()
        self.assertFalse(panel.warnings.item(0).isHidden())
        self.assertEqual(width, panel.vehicle.replay_scroll.width())

    def test_smooth_wheel_surfaces_have_no_normal_or_uv_seam(self):
        from solvcon.apps.suspension import _appearance
        from PySide6.QtGui import QImage
        feature = self._open()
        geometry = feature._shown[0]
        points, normals, uv, indices = _appearance.tire_surface(geometry)
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1,
                                   atol=1e-6)
        np.testing.assert_allclose(points[uv[:, 0] == 0],
                                   points[uv[:, 0] == 1], atol=1e-5)
        self.assertLess(indices.max(), len(points))
        image = QImage.fromData(_appearance.rubber_texture())
        self.assertEqual((2048, 1024), (image.width(), image.height()))
        points, normals, indices = _appearance.rim_surface(geometry)
        self.assertTrue(np.isfinite(normals).all())
        self.assertLess(indices.max(), len(points))

    def test_spring_surface_tracks_endpoints_and_skips_zero_length(self):
        from solvcon.apps.suspension import _appearance
        self.assertIsNone(_appearance.spring_surface([(0, 0, 0)] * 2))
        points, normals, indices = _appearance.spring_surface(
            [(0, 0, 0), (0, 0, 100)])
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1,
                                   atol=1e-6)
        self.assertLess(indices.max(), len(points))
        self.assertLess(float(points[:, 2].min()), 0)
        self.assertGreater(float(points[:, 2].max()), 100)

    def test_link_surface_handles_short_and_degenerate_links(self):
        from solvcon.apps.suspension import _appearance
        self.assertIsNone(_appearance.link_surface([(0, 0, 0)] * 2))
        points, normals, indices = _appearance.link_surface(
            [(0, 0, 0), (0, 0, 1)])
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1,
                                   atol=1e-6)
        self.assertLess(indices.max(), len(points))

    def test_the_selected_link_is_highlighted_on_its_axle(self):
        feature = self._open(vehicle='coilover_car')
        self.assertTrue(feature.tree.select('Front axle', 'tie_rod'))
        self.assertEqual('tie_rod_fl', feature.selected)
        self.assertIn("selected", feature.view.widget.objectNames())
        self.assertEqual("Front axle: tie_rod",
                         feature.properties.title.text())
        rows = dict(feature.properties.property_rows())
        self.assertTrue(rows['length'].endswith(" mm"))
        self.assertTrue(feature.tree.select('Rear axle', 'link_3'))
        self.assertEqual('link_3_rl', feature.selected)
        # An item that is no link highlights none.
        self.assertTrue(feature.tree.select('Vehicle', 'vehicle data'))
        self.assertIsNone(feature.selected)


@testing.requires_live_window
class MissingEngineTC(_Fixture, unittest.TestCase):

    def test_a_missing_engine_is_reported_not_raised(self):
        reason = "cannot import the multibody engine solvcon.multibody"
        with mock.patch.object(_engine, 'load',
                               side_effect=_engine.EngineUnavailable(reason)):
            feature = self._open(engine=None)
        self.assertIsNone(feature.session)
        self.assertEqual(reason, feature.error)
        self.assertIsNotNone(feature.error_window)
        self.assertIn(reason, feature.error_label.text())
        self.assertFalse(feature.view.is_open)


@testing.requires_live_window
@unittest.skipUnless(ENGINE, "the multibody engine is not installed")
class ViewNavigationTC(_Fixture, unittest.TestCase):
    """The 3D view navigation (roadmap P12): vehicle views, the
    orientation cube, auto orthographic, fit, history, pick, measure, and
    the four-view layout."""

    def _view(self):
        feature = self._open()
        view = feature.view
        view.transition_ms = 0
        return feature, view

    @staticmethod
    def _forward(state):
        d = state.target - state.position
        return d / np.linalg.norm(d)

    def test_vehicle_views_and_auto_orthographic(self):
        _, view = self._view()
        for name, forward in (('front', [-1, 0, 0]), ('left', [0, -1, 0]),
                              ('top', [0, 0, -1]), ('rear', [1, 0, 0])):
            view.actions[name].trigger()
            np.testing.assert_allclose(forward,
                                       self._forward(view.main_state()),
                                       atol=1.e-6, err_msg=name)
            self.assertEqual('parallel', view.widget.projection, name)
        view.widget.rotateCamera(60.0, 20.0)
        view._watch_camera()
        self.assertEqual('perspective', view.widget.projection)
        self.assertIn("free view, perspective", view.hud.text())
        view.set_projection_mode('parallel')
        self.assertEqual('parallel', view.widget.projection)

    def test_keys_are_bound(self):
        _, view = self._view()
        keys = {name: [k.toString() for k in view.actions[name].shortcuts()]
                for name in ('front', 'left', 'top', 'iso', 'fit', 'back')}
        self.assertEqual(['1'], keys['front'])
        self.assertEqual(['3'], keys['left'])
        self.assertEqual(['7'], keys['top'])
        self.assertEqual(['0'], keys['iso'])
        self.assertEqual(['F'], keys['fit'])
        self.assertEqual(['Alt+Left'], keys['back'])

    def test_cube_click_turns_the_view(self):
        _, view = self._view()
        view.set_view('front')
        cube = view.cube
        center = cube.center()
        top_edge = center + [0.0, -0.9 * cube.SIZE]
        direction = _navigation_hit(view, top_edge)
        np.testing.assert_allclose([1.0, 0.0, 1.0] / np.sqrt(2.0), direction,
                                   atol=1.e-9)
        view.view_from(direction)
        eye = -self._forward(view.main_state())
        np.testing.assert_allclose(direction, eye, atol=1.e-6)

    def test_fit_all_shows_every_pickup(self):
        feature, view = self._view()
        view.widget.zoomCamera(-8.0)  # far away first
        view.fit_all()
        pane = view.panes[0]
        width, height = pane.handle.width(), pane.handle.height()
        for name, (_, now) in view.points.items():
            px, py, _ = view.widget.projectPoint(*[float(v) for v in now])
            self.assertTrue(0 <= px <= width and 0 <= py <= height, name)

    def test_history_back_and_forward(self):
        _, view = self._view()
        view.set_view('front')
        view.set_view('top')
        view.back()
        np.testing.assert_allclose([-1, 0, 0],
                                   self._forward(view.main_state()),
                                   atol=1.e-6)
        view.forward()
        np.testing.assert_allclose([0, 0, -1],
                                   self._forward(view.main_state()),
                                   atol=1.e-6)

    def test_animated_transition_ends_at_the_view(self):
        _, view = self._view()
        view.transition_ms = 120
        view.set_view('left')
        import time
        deadline = time.monotonic() + 5.0
        while view._anim is not None and time.monotonic() < deadline:
            QApplication.processEvents()
        self.assertIsNone(view._anim)
        np.testing.assert_allclose([0, -1, 0],
                                   self._forward(view.main_state()),
                                   atol=1.e-6)

    def test_delayed_camera_frames_follow_elapsed_time(self):
        _, view = self._view()
        view.set_view('front')
        view.transition_ms = 250
        with mock.patch.object(_app._view, 'time') as clock:
            clock.monotonic.return_value = 10.0
            view.set_view('left')
            clock.monotonic.return_value = 10.125
            view._animate_step()
            np.testing.assert_allclose(self._forward(view.main_state()),
                                       [-1, -1, 0] / np.sqrt(2.0),
                                       atol=1.e-6)
            clock.monotonic.return_value = 10.375
            view._animate_step()
        self.assertFalse(view._anim_timer.isActive())
        np.testing.assert_allclose(self._forward(view.main_state()),
                                   [0, -1, 0], atol=1.e-6)

    def test_snap_finishes_an_active_transition(self):
        _, view = self._view()
        view.transition_ms = 250
        view.set_view('top')
        view.transition_ms = 0
        view._animate_step()
        self.assertFalse(view._anim_timer.isActive())
        np.testing.assert_allclose(self._forward(view.main_state()),
                                   [0, 0, -1], atol=1.e-6)

    def _pixel(self, view, name):
        now = view.points[name][1]
        return view.widget.projectPoint(*[float(v) for v in now])[:2]

    def test_pick_reads_the_hardpoint(self):
        feature, view = self._view()
        view.set_view('iso')
        picked = []
        view.picked = picked.append
        name = 'lower_front_outer_fl'
        view.click(view.panes[0], self._pixel(view, name))
        # Two links end on the lower ball joint: the pick is one of the
        # points under the cursor.
        self.assertEqual(1, len(picked))
        got = picked[0]
        np.testing.assert_allclose(self._pixel(view, got),
                                   self._pixel(view, name), atol=1.0)
        text = view.hud.text()
        self.assertIn(f"pick {got}: design", text)
        self.assertIn('pick', view.widget.objectNames())
        view.clear_pick()
        self.assertIsNone(view.selected_point)

    def test_measure_distance_and_angle(self):
        feature, view = self._view()
        view.set_view('iso')
        view.set_measuring(True)
        names = ['tie_rod_inner_fl', 'tie_rod_outer_fl',
                 'lower_front_inner_fl']
        for name in names[:2]:
            view.click(view.panes[0], self._pixel(view, name))
        self.assertEqual(names[:2], view.measure_points)
        a, b = (np.asarray(view.points[n][1]) for n in names[:2])
        self.assertAlmostEqual(np.linalg.norm(b - a), view.measure_value(),
                               places=6)
        self.assertIn("distance", view.hud.text())
        view.click(view.panes[0], self._pixel(view, names[2]))
        self.assertIn("angle at tie_rod_outer_fl", view.hud.text())
        # The tie rod length is the distance its ends keep.
        model = feature._shown[0].model
        self.assertAlmostEqual(model.link_length('tie_rod') * 1.e3,
                               np.linalg.norm(b - a), places=4)

    def test_four_views_show_the_same_pose(self):
        feature, view = self._view()
        view.actions['quad'].trigger()
        self.assertEqual(4, len(view.panes))
        fixed = {pane.fixed for pane in view.panes[1:]}
        self.assertEqual({'front', 'left', 'top'}, fixed)
        tab = feature.analysis.vehicle
        self._replay(feature)
        tab.replay.slider.setValue(3)
        main = view.model_of('upright_fl')
        for pane in view.panes[1:]:
            self.assertEqual('parallel', pane.widget.projection)
            other = np.array(pane.widget.objectModel(
                'upright_fl')).reshape(4, 4)
            np.testing.assert_allclose(main, other, atol=1.e-6)
        view.actions['quad'].trigger()
        self.assertFalse(view.panes[1].handle.isVisible())

    def test_pose_update_keeps_the_user_camera(self):
        feature, view = self._view()
        tab = feature.analysis.vehicle
        self._replay(feature)
        view.set_view('top')
        state = view.main_state()
        tab.replay.slider.setValue(0)
        tab.replay.slider.setValue(4)
        self.assertTrue(_same(state, view.main_state()))

    def test_an_edit_rebuild_keeps_the_user_camera(self):
        # An edit of the vehicle builds the meshes again, and adding a
        # mesh reframes the widget; the user's view must survive it.
        feature, view = self._view()
        feature.ask_save = lambda p: 'temporary'
        view.set_view('front')
        view.widget.zoomCamera(2.0)
        state = view.main_state()
        before = feature._shown
        feature.tree.select('Front axle', 'alignment')
        feature.properties.edit_property('camber', '-2.0')
        QApplication.processEvents()
        self.assertIsNot(before[0], feature._shown[0])
        self.assertTrue(_same(state, view.main_state()))

    def test_another_vehicle_is_framed_again(self):
        feature, view = self._view()
        view.set_view('front')
        view.widget.zoomCamera(8.0)
        state = view.main_state()
        tab = feature.analysis.vehicle
        tab.vehicle.setCurrentIndex(1 - tab.vehicle.currentIndex())
        QApplication.processEvents()
        self.assertFalse(_same(state, view.main_state()))

    def test_mouse_mapping_applies_to_every_pane(self):
        _, view = self._view()
        view.set_quad(True)
        view.set_mouse_mapping('cad')
        self.assertEqual(['cad'] * 4,
                         [p.widget.navigationMapping for p in view.panes])
        view.toggle_help()
        self.assertIn("Ctrl+middle: pan", view.help.text())


@testing.requires_live_window
@unittest.skipUnless(ENGINE, "the multibody engine is not installed")
class VehicleUITC(_Fixture, unittest.TestCase):
    """The vehicle analyses, the edits from the model tree, and the reset
    of the results on every change."""

    def test_the_setup_page_has_the_fields_of_each_axle(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        for axle in ('front', 'rear'):
            for key in ('spring_rate', 'arb_rate'):
                self.assertIn((axle, key), vehicle.setup_spins)

    def test_switching_vehicles_keeps_old_controls_out_of_top_levels(self):
        feature = self._open(vehicle='coilover_car')
        tab = feature.analysis.vehicle
        grid = tab.setup_grid
        retired = []
        destroyed = []
        for stem in ('road_car', 'coilover_car', 'road_car'):
            children = grid.parentWidget().findChildren(
                QWidget, options=Qt.FindDirectChildrenOnly)
            controls = [widget for widget in children
                        if grid.indexOf(widget) >= 0]
            self.assertEqual(len(controls), grid.count())
            for widget in controls:
                widget.destroyed.connect(lambda: destroyed.append(1))
            tab.vehicle.setCurrentIndex(tab.vehicle.findData(stem))
            self.assertEqual(feature.session.vehicle_stem, stem)
            retired.extend(controls)
            self.assertTrue(all(widget.isHidden() for widget in controls))
            self.assertFalse(any(widget.isWindow() for widget in controls))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertEqual(len(destroyed), len(retired))
        self.assertIn(('front', 'spring_rate'), tab.setup_spins)

    def test_vehicle_frames_play_in_the_3d_view(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        self.assertEqual([], feature.frames)
        self.assertFalse(vehicle.replay.play.isEnabled())
        self._replay(feature)
        times = [float(t) for t in feature.timeline.times]
        last = len(times) - 1
        self.assertEqual(last + 1, len(feature.frames))
        names = feature.view.widget.objectNames()
        for suffix in ('_fl', '_fr', '_rl', '_rr'):
            self.assertIn('upright' + suffix, names)
        vehicle.replay.slider.setValue(0)
        self.assertIn("t = 0.00 s", vehicle.replay.label.text())
        # The view follows the frame: the chassis rolls with a_y.
        still = feature.view.model_of('chassis_fl')
        vehicle.replay.slider.setValue(last)
        roll = feature.view.model_of('chassis_fl')
        self.assertFalse(np.allclose(still, roll))
        vehicle.replay.play.setChecked(True)
        self.assertTrue(feature.anim_timer.isActive())
        self.assertEqual("Pause", vehicle.replay.play.text())
        # At the last frame: the playback starts again.
        feature._anim_tick()
        self.assertEqual(0, vehicle.replay.slider.value())
        # The playback follows the clock, not the count of the frames: it
        # shows the frame nearest to the time, and 0.2 s at half the rate
        # is 0.1 s more.
        feature._anim_tick(0.22)
        at = feature.timeline.nearest(times[0] + 0.22)
        self.assertGreater(at, 0)
        self.assertEqual(at, vehicle.replay.slider.value())
        self.assertIn(f"({at + 1} of {last + 1})",
                      vehicle.replay.label.text())
        vehicle.replay.rate.setCurrentIndex(
            vehicle.replay.rate.findData(0.5))
        feature._anim_tick(0.2)
        after = feature.timeline.nearest(times[0] + 0.32)
        self.assertGreater(after, at)
        self.assertEqual(after, vehicle.replay.slider.value())
        vehicle.replay.play.setChecked(False)
        self.assertFalse(feature.anim_timer.isActive())
        self.assertEqual("Play", vehicle.replay.play.text())
        # The keys: a frame back and on, and Play.
        feature.step_frame(-1)
        self.assertEqual(after - 1, vehicle.replay.slider.value())
        feature.step_frame(last)
        self.assertEqual(last, vehicle.replay.slider.value())
        feature.toggle_play()
        self.assertTrue(feature.anim_timer.isActive())
        feature.toggle_play()
        self.assertFalse(feature.anim_timer.isActive())

    def test_links_are_moved_not_built_again(self):
        # A frame of a replay moves the surface of each link and stretches
        # each spring; it builds no mesh.
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        view = feature.view
        self._replay(feature)
        pane = view.panes[0]
        names = view.widget.objectNames()
        for name in ('rod_tie_rod_fl', 'coil_spring_fl', 'damper_spring_rr'):
            self.assertIn(name, names)
        with mock.patch.object(_appearance, 'link_surface') as link, \
                mock.patch.object(_appearance, 'spring_surface') as spring:
            for index in range(len(feature.frames)):
                vehicle.replay.slider.setValue(index)
            link.assert_not_called()
            spring.assert_not_called()
        # Each surface runs from one end of its link to the other.
        geometries, pose = view._last_pose[:2]
        segments = {}
        for geometry in geometries:
            segments.update(geometry.link_segments(pose))
        for prefix, name in (('rod_', 'tie_rod_fl'), ('coil_', 'spring_fl'),
                             ('damper_', 'spring_rr')):
            start, end = segments[name]
            model = view.model_of(prefix + name)
            length = pane.rods[prefix + name][0]
            np.testing.assert_allclose(
                start, (model @ [0.0, 0.0, 0.0, 1.0])[:3], atol=2e-2)
            np.testing.assert_allclose(
                end, (model @ [length, 0.0, 0.0, 1.0])[:3], atol=2e-2)
        # The selected link is drawn as the highlight, not as its rod.
        feature.tree.select('Front axle', 'tie_rod')
        self.assertFalse(pane.rods['rod_tie_rod_fl'][1])
        self.assertTrue(pane.rods['rod_tie_rod_fr'][1])
        feature.tree.select('Vehicle', 'vehicle data')
        self.assertTrue(pane.rods['rod_tie_rod_fl'][1])

    def _fill(self, feature):
        """Every result the tab can show, and its 3D frames."""
        vehicle = feature.analysis.vehicle
        self._replay(feature)
        for panel in vehicle.replay_panels:
            self.assertTrue(panel.plot.labels())
        self.assertTrue(feature.frames)
        self.assertTrue(vehicle.replay.label.text())
        self.assertTrue(vehicle.replay.play.isEnabled())

    def _stale(self, feature):
        """The note of the replay page that the result is of other
        inputs, or an empty text when it is not marked."""
        banner = feature.analysis.vehicle.banner
        return "" if banner.isHidden() else banner.label.text()

    def test_a_change_marks_the_results_and_keeps_them(self):
        # Fill the result, change one input, and assert that the result
        # is still in sight and marked with the change.
        feature = self._open(vehicle='coilover_car')
        feature.ask_save = lambda p: 'temporary'
        vehicle = feature.analysis.vehicle
        tree, properties = feature.tree, feature.properties

        def edit(group, name, label, text):
            tree.select(group, name)
            properties.edit_property(label, text)

        changes = (
            # A setup field.
            ("front spring rate", lambda: vehicle.setup_spins[
                ('front', 'spring_rate')].setValue(70.0)),
            # A run input.
            ("brake bias", lambda: vehicle.bias.setValue(
                vehicle.bias.value() + 5.0)),
            # The vehicle data and both corners, from the model tree.
            ("vehicle/sprung_mass", lambda: edit(
                'Vehicle', 'vehicle data', 'sprung_mass', '1450')),
            ("front/spring/k", lambda: edit(
                'Front axle', 'spring', 'k', '66')),
            ("rear/", lambda: edit(
                'Rear axle', 'alignment', 'camber', '-1.5')),
            ("rear/", lambda: edit(
                'Rear axle', 'alignment', 'toe', '0.1')),
            ("front/", lambda: edit(
                'Front axle', 'anti-roll bar', 'k', '900')),
            ("rear/", lambda: edit(
                'Rear axle', 'link_1', 'chassis', '[10, 400, 300]')),
        )
        for text, change in changes:
            self._fill(feature)
            self.assertEqual("", self._stale(feature))
            status = vehicle.status.text()
            frames = feature.frames
            change()
            for panel in vehicle.replay_panels:
                self.assertTrue(panel.plot.labels(), text)
            self.assertIs(frames, feature.frames)
            self.assertEqual(status, vehicle.status.text())
            self.assertTrue(vehicle.replay.play.isEnabled())
            self.assertIn(text, self._stale(feature))
        # The value the result was computed with takes the mark away.
        self._fill(feature)
        bias = vehicle.bias.value()
        vehicle.bias.setValue(bias + 5.0)
        self.assertTrue(self._stale(feature))
        self.assertFalse(vehicle.banner.isHidden())
        vehicle.bias.setValue(bias)
        self.assertEqual("", self._stale(feature))
        self.assertTrue(vehicle.banner.isHidden())
        # The button of the note runs the analysis with the inputs set.
        stem = feature.session.vehicle_stem
        before = feature.results.get(stem)
        vehicle.bias.setValue(bias + 5.0)
        vehicle.banner.button.click()
        self.assertEqual("", self._stale(feature))
        self.assertIsNot(before, feature.results.get(stem))
        self.assertIn("Log replay of", vehicle.status.text())

    def test_brake_bias_defaults_and_endpoints(self):
        feature = self._open()
        tab = feature.analysis.vehicle
        vehicles = tab.vehicle
        first = vehicles.currentIndex()
        other = ('road_car' if vehicles.currentData() == 'coilover_car'
                 else 'coilover_car')
        tab.apply_defaults({'brake_bias': 0.0})
        self.assertEqual(0.0, tab.bias.value())
        vehicles.setCurrentIndex(vehicles.findData(other))
        self.assertEqual(65.0, tab.bias.value())
        tab.apply_defaults({'brake_bias': 1.0})
        self.assertEqual(100.0, tab.bias.value())
        vehicles.setCurrentIndex(first)
        self.assertEqual(0.0, tab.bias.value())
        vehicles.setCurrentIndex(vehicles.findData(other))
        self.assertEqual(100.0, tab.bias.value())

    def test_each_vehicle_keeps_its_results_and_its_inputs(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        self._fill(feature)
        plot = vehicle.replay_panels[0].plot
        vehicle.bias.setValue(80.0)
        vehicle.setup_spins[('front', 'spring_rate')].setValue(70.0)
        marked = self._stale(feature)
        self.assertTrue(marked)
        # Another vehicle: nothing of the last one is in sight.
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'road_car'))
        self.assertEqual([], plot.labels())
        self.assertEqual([], feature.frames)
        self.assertEqual("", vehicle.replay.label.text())
        self.assertFalse(vehicle.replay.play.isEnabled())
        self.assertEqual("", vehicle.status.text())
        self.assertEqual("", self._stale(feature))
        # The model in sight is its design pose.
        self.assertIs(feature._vehicle_design[1][2],
                      feature.view._last_pose[1])
        vehicle.log_run.click()
        first = vehicle.status.text()
        # The first vehicle again: its inputs, its results, and its marks
        # are there as it was left.
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'coilover_car'))
        self.assertEqual(80.0, vehicle.bias.value())
        self.assertEqual(
            70.0, vehicle.setup_spins[('front', 'spring_rate')].value())
        self.assertTrue(plot.labels())
        self.assertTrue(feature.frames)
        self.assertEqual(marked, self._stale(feature))
        # And the second one.
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'road_car'))
        self.assertEqual(first, vehicle.status.text())
        self.assertTrue(plot.labels())
        # The same inputs give the same numbers run after run.
        vehicle.log_run.click()
        self.assertEqual(first, vehicle.status.text())

    def test_a_refused_or_cancelled_edit_keeps_the_results(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        self._fill(feature)
        status = vehicle.status.text()
        feature.tree.select('Front axle', 'spring')
        asked = []
        feature.ask_save = lambda p: asked.append(p) or 'cancel'
        feature.properties.edit_property('k', '"soft"')
        self.assertIn("not changed", feature.properties.edit_status.text())
        self.assertEqual([], asked)
        feature.properties.edit_property('k', '90')
        self.assertEqual(1, len(asked))
        self.assertIn("cancelled", feature.properties.edit_status.text())
        self.assertEqual(set(), feature.session.dirty)
        self.assertEqual("60.0", dict(
            feature.properties.property_rows())['k'])
        self.assertEqual(status, vehicle.status.text())
        self.assertTrue(feature.frames)
        self.assertTrue(vehicle.replay_panels[0].plot.labels())

    def test_tree_edits_reach_the_vehicle_and_its_files(self):
        feature = self._open()
        stem = feature.open_vehicle_file(self._copy())
        folder = os.path.dirname(stem)
        sess = feature.session
        tree, properties = feature.tree, feature.properties
        vehicle = feature.analysis.vehicle
        asked = []
        feature.ask_save = lambda p: asked.append(p) or 'temporary'
        # A corner value, kept in the session: the vehicle of the next run
        # and the setup fields have it; its file does not.
        tree.select('Front axle', 'spring')
        properties.edit_property('k', '90')
        front = os.path.join(folder, 'front.json')
        self.assertEqual([front], asked)
        self.assertEqual(90e3, sess._vehicle(stem, None).front.spring_k)
        self.assertEqual(
            90.0, vehicle.setup_spins[('front', 'spring_rate')].value())
        self.assertIn("front", tree.dirty_label.text())
        self.assertEqual("90", dict(properties.property_rows())['k'])
        with open(front) as fobj:
            self.assertEqual(60.0, json.load(fobj)['spring']['k'])
        # Camber and toe of an axle, in degrees.
        tree.select('Rear axle', 'alignment')
        properties.edit_property('camber', '-2.5')
        properties.edit_property('toe', '0.2')
        ro = sess.vehicle_readouts(stem)
        self.assertAlmostEqual(-2.5, ro['rear']['camber'], places=6)
        self.assertAlmostEqual(0.2, ro['rear']['toe'], places=6)
        rows = dict(properties.property_rows())
        self.assertEqual("-2.5", rows['camber'])
        self.assertEqual("0.2", rows['toe'])
        # The wheel of the 3D view leans with it.
        spin = feature._shown[2].model.spin_axis
        self.assertAlmostEqual(math.sin(math.radians(2.5)), float(spin[2]),
                               places=9)
        # Overwrite: the change goes to the file that holds the value.
        feature.ask_save = lambda p: asked.append(p) or 'overwrite'
        tree.select('Vehicle', 'vehicle data')
        properties.edit_property('sprung_mass', '1450')
        self.assertEqual(stem, asked[-1])
        self.assertEqual("", tree.dirty_label.text())
        with open(stem) as fobj:
            self.assertEqual(1450, json.load(fobj)['sprung_mass'])
        with open(front) as fobj:
            self.assertEqual(90, json.load(fobj)['spring']['k'])
        with open(os.path.join(folder, 'rear.json')) as fobj:
            rear = json.load(fobj)
        self.assertAlmostEqual(math.sin(math.radians(2.5)),
                               rear['wheel']['spin_axis'][2], places=9)
        # Save changes writes what is kept in the session.
        feature.ask_save = lambda p: 'temporary'
        tree.select('Front axle', 'tire')
        properties.edit_property('k', '210')
        self.assertIn("front", tree.dirty_label.text())
        tree.save_button.click()
        self.assertEqual("", tree.dirty_label.text())
        with open(front) as fobj:
            self.assertEqual(210, json.load(fobj)['tire']['k'])

    def test_vehicle_runs_in_the_background(self):
        feature = self._open(vehicle='road_car')
        feature.background = True
        vehicle = feature.analysis.vehicle
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        feature.wait_vehicle_job()
        vehicle.log_length.setValue(3.0)
        vehicle.log_run.click()
        # The window is live: Cancel shows.
        self.assertTrue(feature.vehicle_job_running())
        self.assertTrue(vehicle.cancel.isVisibleTo(vehicle))
        feature.wait_vehicle_job()
        self.assertFalse(vehicle.cancel.isVisibleTo(vehicle))
        plot = vehicle.replay_panels[0].plot
        self.assertTrue(plot.labels())
        self.assertTrue(feature.frames)
        background = vehicle.status.text()
        # The same numbers as a run in place.
        feature.background = False
        vehicle.log_run.click()
        self.assertEqual(background, vehicle.status.text())
        # Cancel: nothing of the run is shown.
        feature.background = True
        vehicle.clear_results()
        vehicle.log_run.click()
        vehicle.cancel.click()
        self.assertFalse(feature.vehicle_job_running())
        self.assertEqual([], plot.labels())
        self.assertIn("cancelled", vehicle.status.text())
        # An input change while it runs keeps the run: its result comes,
        # marked as the result of the input before.
        vehicle.log_run.click()
        vehicle.bias.setValue(vehicle.bias.value() + 5.0)
        self.assertTrue(feature.vehicle_job_running())
        feature.wait_vehicle_job()
        self.assertTrue(plot.labels())
        self.assertFalse(vehicle.banner.isHidden())
        self.assertIn("brake bias", vehicle.banner.label.text())

    def test_background_run_sees_the_edits(self):
        feature = self._open(vehicle='road_car')
        feature.ask_save = lambda p: 'temporary'
        vehicle = feature.analysis.vehicle
        feature.tree.select('Vehicle', 'vehicle data')
        feature.properties.edit_property('sprung_mass', '1700')
        feature.tree.select('Front axle', 'spring')
        feature.properties.edit_property('k', '45')
        self._replay(feature)
        in_place = vehicle.status.text()
        feature.background = True
        vehicle.clear_results()
        vehicle.log_run.click()
        feature.wait_vehicle_job()
        self.assertEqual(in_place, vehicle.status.text())
        # The edits change the result: the run without them differs.
        other = self._open(vehicle='road_car')
        self._replay(other)
        self.assertNotEqual(in_place, other.analysis.vehicle.status.text())

    def test_data_assumptions_open_in_a_dialog(self):
        vehicle = self._open().analysis.vehicle
        vehicle.apply_defaults({'assumptions': ['tyre grip', 'no aero']})
        self.assertIsNone(vehicle.notes_dialog)
        vehicle.notes.click()
        dialog = vehicle.notes_dialog
        self.assertTrue(dialog.isVisible())
        self.assertTrue(dialog.edit.isReadOnly())
        self.assertEqual(['tyre grip', 'no aero'],
                         dialog.edit.toPlainText().split("\n"))
        vehicle.notes.click()
        self.assertIs(dialog, vehicle.notes_dialog)
        vehicle.apply_defaults({'assumptions': ['one']})
        self.assertEqual("one", dialog.edit.toPlainText())
        vehicle.apply_defaults({})
        self.assertFalse(dialog.isVisible())

    def test_imported_ac_car_runs_and_is_edited(self):
        # The synthetic Assetto Corsa car of the test data: converted to a
        # vehicle file with two corner files, then every vehicle analysis,
        # and its springs, dampers, camber, and toe edited in the tree.
        fixture = os.path.join(DATA, 'ac_synthetic')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = os.path.join(tmp.name, 'synthetic.json')
        feature = self._open()
        feature.ask_save = lambda p: 'temporary'
        stem = feature.import_ac_vehicle(fixture, target)
        self.assertEqual(os.path.abspath(target), stem)
        for name in ('synthetic.json', 'synthetic_front.json',
                     'synthetic_rear.json'):
            self.assertTrue(os.path.exists(os.path.join(tmp.name, name)))
        vehicle = feature.analysis.vehicle
        self.assertEqual(stem, vehicle.vehicle.currentData())
        # The brake share and the drive split of the AC files, and the
        # assumptions of the conversion.
        self.assertEqual(70.0, vehicle.bias.value())
        self.assertEqual(0.6, vehicle.drive.currentData())
        self.assertIn("Data assumptions", vehicle.notes.text())
        self.assertIn("tyre", vehicle.notes.toolTip())
        # The replay runs on it.
        self._replay(feature)
        self.assertTrue(vehicle.replay_panels[0].plot.labels())
        self.assertTrue(feature.frames)
        # Its two corners are in the tree, with the AC alignment.
        tree, properties = feature.tree, feature.properties
        sess = feature.session
        for group in ('Front axle', 'Rear axle'):
            for name in ('alignment', 'spring', 'anti-roll bar',
                         'travel stops'):
                self.assertIn((group, name), tree.names())
        before = sess._vehicle(stem, None)
        tree.select('Front axle', 'alignment')
        rows = dict(properties.property_rows())
        # STATIC_CAMBER of the AC data.
        self.assertEqual("-2", rows['camber'])
        # The spring, the damper curve, the camber, and the toe change the
        # vehicle of the next run; the rear axle stays.
        tree.select('Front axle', 'spring')
        rows = dict(properties.property_rows())
        properties.edit_property('k', f"{2.0 * float(rows['k'])}")
        force = json.loads(rows['damper / force'])
        properties.edit_property('damper / force', json.dumps(
            [2.0 * value for value in force]))
        tree.select('Front axle', 'alignment')
        properties.edit_property('camber', '-1.0')
        properties.edit_property('toe', '0.25')
        # The results before the edits stay in sight, marked.
        self.assertTrue(feature.frames)
        self.assertTrue(vehicle.replay_panels[0].plot.labels())
        self.assertIn("camber", vehicle.banner.label.text())
        after = sess._vehicle(stem, None)
        self.assertAlmostEqual(2.0 * before.front.spring_k,
                               after.front.spring_k, places=6)
        np.testing.assert_allclose(
            2.0 * np.asarray(before.front.damper_curve[1]),
            after.front.damper_curve[1])
        spin = after.front.spin_axis
        self.assertAlmostEqual(
            -1.0, -math.degrees(math.asin(spin[2])), places=9)
        self.assertAlmostEqual(
            0.25, math.degrees(math.atan2(spin[0], spin[1])), places=9)
        self.assertEqual(before.rear.spring_k, after.rear.spring_k)
        np.testing.assert_array_equal(before.rear.spin_axis,
                                      after.rear.spin_axis)
        vehicle.log_run.click()
        self.assertTrue(vehicle.replay_panels[0].plot.labels())
        # Another window opens the converted file.
        other = self._open()
        self.assertEqual(stem, other.open_vehicle_file(target))
        self.assertEqual(stem, other.analysis.vehicle.vehicle.currentData())
        self.assertIsNone(other.open_vehicle_file(
            os.path.join(fixture, 'README.md')))
        self.assertIn("not opened", other.analysis.vehicle.status.text())

    def test_run_button_waits_during_a_run(self):
        log = os.path.join(DATA, 'racechrono_synthetic', 'session_v3.csv')
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        vehicle.set_running(True)
        self.assertFalse(vehicle.log_run.isEnabled())
        vehicle.set_running(False)
        self.assertFalse(vehicle.log_run.isEnabled())
        feature.set_log(log)
        vehicle.set_running(True)
        self.assertFalse(vehicle.log_run.isEnabled())
        vehicle.set_running(False)
        self.assertTrue(vehicle.log_run.isEnabled())

    def test_telemetry_shows_missing_speed_outside_log_and_at_gaps(self):
        from solvcon.apps.suspension import _channels

        feature = self._open(vehicle='road_car')
        telemetry = feature.analysis.vehicle.telemetry
        speed = _channels.Channel('speed_log', 'Log', 'speed', 'km/h',
                                  [1, 2, 3], [10, np.nan, 30], True)
        label = telemetry.values['speed_log']
        for time in (1, 3):
            telemetry.show_time(time, {'speed_log': speed})
            self.assertIn(f"{10 * time:.1f} km/h", label.text())
        for time in (0, 2, 4):
            telemetry.show_time(time, {'speed_log': speed})
            self.assertEqual("Speed --", label.text())

    def test_wheel_loads_share_a_scale_across_corners_and_frames(self):
        feature = self._open(vehicle='road_car')
        self._replay(feature)
        tab = feature.analysis.vehicle
        out = feature.results.get(feature.session.vehicle_stem)
        loads = np.zeros_like(out['loads'], dtype='float64')
        loads[0] = [5340, 4610, 3480, 2590]
        loads[1] = [np.nan, 0, -1, 8000]
        tab.show_replay(dict(out, loads=loads))
        tab.show_replay_time(out['time'][0])
        view = tab.telemetry.wheel_loads
        view.layout().activate()
        for wheel, text, fraction in (
                ('fl', "5.34 kN", 0.6675), ('fr', "4.61 kN", 0.57625),
                ('rl', "3.48 kN", 0.435), ('rr', "2.59 kN", 0.32375)):
            key = 'load_' + wheel
            label = view.labels[key]
            self.assertEqual(text, label.text())
            center = label.geometry().center()
            self.assertEqual(wheel[1] == 'l', center.x() < view.width() / 2)
            self.assertEqual(wheel[0] == 'f', center.y() < view.height() / 2)
            bar = view.bars[key]
            self.assertAlmostEqual(fraction, bar.value() / bar.maximum())

        tab.show_replay_time(out['time'][1])
        self.assertEqual("--", view.labels['load_fl'].text())
        for key in ('load_fr', 'load_rl'):
            self.assertEqual("UNLOADED", view.labels[key].text())
            self.assertEqual(0, view.bars[key].value())
        bar = view.bars['load_rr']
        self.assertEqual(bar.maximum(), bar.value())
        tab.show_replay(dict(out, loads=loads / 2))
        self.assertEqual("4.00 kN", view.labels['load_rr'].text())
        self.assertEqual(bar.maximum(), bar.value())
        tab.clear_results()
        for key, label in view.labels.items():
            self.assertEqual("--", label.text())
            self.assertEqual(0, view.bars[key].value())

    def test_replay_readouts_follow_the_frame_and_show_partial_results(self):
        feature = self._open(vehicle='road_car')
        self._replay(feature)
        tab = feature.analysis.vehicle
        out = feature.results.get(feature.session.vehicle_stem)
        loads = out['loads'].copy()
        loads[0, 0] = 0
        tab.show_replay(dict(out, loads=loads, lift_time=0.0,
                             grip_warning="Grip unavailable",
                             stop_reason="Travel limit", comparison={}))
        tab.show_replay_time(0.0)
        values = tab.telemetry.values
        self.assertIn("UNLOADED", values['load_fl'].text())
        summary = QLabel.text(tab.status)
        self.assertIn("Travel limit", summary)
        self.assertIn(f"through {out['time'][-1]:.2f} s", summary)
        self.assertIn("lift at 0.00 s", summary)
        self.assertNotIn("Model speed", summary)
        self.assertNotIn("Grip unavailable", summary)
        tab.status.details.click()
        self.assertIn("Grip unavailable", QLabel.text(tab.status))
        self.assertIn("Model speed", QLabel.text(tab.status))
        self.assertNotIn("correlation", QLabel.text(tab.status))
        tab.replay.slider.setValue(3)
        time = feature.timeline.times[3]
        self.assertIn(f"{time:.2f} s", values['time'].text())
        self.assertNotIn("UNLOADED", values['load_fl'].text())
        for i, wheel in enumerate(('fl', 'fr', 'rl', 'rr')):
            load = np.interp(time, out['time'], loads[:, i])
            self.assertIn(f"{load / 1000:.2f} kN",
                          values['load_' + wheel].text())
        for key in ('roll', 'pitch'):
            angle = np.interp(time, out['time'], out[key]) - out[key + '0']
            self.assertIn(f"{math.degrees(angle):.2f} deg", values[key].text())
        z = np.interp(time, out['time'], out['heave'])
        self.assertIn(f"{1000 * z:.1f} mm", values['heave'].text())
        speed = np.interp(time, out['log_time'], out['logged']['speed'])
        self.assertIn(f"{3.6 * speed:.1f} km/h", values['speed_log'].text())
        tab.clear_results()
        self.assertTrue(tab.telemetry.isHidden())

    def test_log_replay_and_its_reset(self):
        log = os.path.join(DATA, 'racechrono_synthetic', 'session_v3.csv')
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        self.assertFalse(vehicle.log_run.isEnabled())
        feature.set_log(log)
        self.assertTrue(vehicle.log_run.isEnabled())
        self.assertIn("session_v3.csv", vehicle.log_label.text())
        vehicle.log_length.setValue(3.0)
        vehicle.log_run.click()
        labels = vehicle.replay_panels[0].plot.labels()
        self.assertIn("roll rate, model [deg/s]", labels)
        self.assertIn("roll rate, log [deg/s]", labels)
        self.assertTrue(vehicle.replay_panels[1].plot.labels())
        self.assertIn("roll rate: correlation", vehicle.status.text())
        times = [float(t) for t in feature.timeline.times]
        self.assertGreater(len(times), 6)
        self.assertTrue(feature.active)
        with mock.patch.object(feature, '_vehicle_run') as run:
            # A part of the replay plays alone.
            feature.on_interval((times[1], times[-2]))
            self.assertEqual(1, vehicle.replay.slider.minimum())
            self.assertEqual(len(times) - 2, vehicle.replay.slider.maximum())
            self.assertEqual((times[1], times[-2]),
                             vehicle.replay_panels[0].plot.interval)
            vehicle.replay.slider.setValue(len(times) - 2)
            feature.on_animate(True)
            feature._anim_tick()
            self.assertEqual(1, vehicle.replay.slider.value())
            self.assertEqual(times[1], vehicle.replay_panels[0].plot.cursor)
            self.assertEqual(times[1], vehicle.replay_panels[1].plot.cursor)
            feature.on_animate(False)
            # A press on a plot moves the time.
            vehicle.replay_panels[0].plot.seeked.emit(times[3] + 1e-4)
            self.assertEqual(3, vehicle.replay.slider.value())
            self.assertEqual(times[3], vehicle.replay_panels[1].plot.cursor)
            # A drag with Shift on a plot selects another part.
            vehicle.replay_panels[1].plot.selected.emit(times[2], times[4])
            self.assertEqual(2, vehicle.replay.slider.minimum())
            self.assertEqual(4, vehicle.replay.slider.maximum())
            self.assertTrue(vehicle.full_replay.isEnabled())
            vehicle.full_replay.click()
            self.assertEqual(0, vehicle.replay.slider.minimum())
            self.assertEqual(len(times) - 1, vehicle.replay.slider.maximum())
            self.assertIsNone(vehicle.replay_panels[0].plot.interval)
            self.assertFalse(vehicle.full_replay.isEnabled())
            vehicle.body_visible.setChecked(False)
            self.assertFalse(feature.view.body_visible)
            vehicle.body_visible.setChecked(True)
            run.assert_not_called()
        self.assertTrue(feature.frames)
        self.assertTrue(any("flipped" in w['message']
                            for w in feature.session.warnings))
        # A replay input marks the replay and keeps it; the value of the
        # replay takes the mark away.
        banner = vehicle.banner
        for text, change, back in (
                ("replay start", lambda: vehicle.log_start.setValue(1.0),
                 lambda: vehicle.log_start.setValue(0.0)),
                ("replay length", lambda: vehicle.log_length.setValue(4.0),
                 lambda: vehicle.log_length.setValue(3.0)),
                ("device orientation",
                 lambda: vehicle.gyro.setCurrentIndex(1),
                 lambda: vehicle.gyro.setCurrentIndex(0)),
                ("invert roll", lambda: vehicle.invert_roll.setChecked(True),
                 lambda: vehicle.invert_roll.setChecked(False)),
                ("rigid tires", lambda: vehicle.rigid_tire.setChecked(True),
                 lambda: vehicle.rigid_tire.setChecked(False))):
            vehicle.log_run.click()
            frames = feature.frames
            self.assertTrue(banner.isHidden())
            change()
            self.assertTrue(vehicle.replay_panels[0].plot.labels())
            self.assertTrue(vehicle.replay_panels[1].plot.labels())
            self.assertIs(frames, feature.frames)
            self.assertFalse(banner.isHidden())
            self.assertIn(text, banner.label.text())
            back()
            self.assertTrue(banner.isHidden())
        # Another log marks it too, and the log of the replay unmarks it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature.set_log(shutil.copy(log, os.path.join(tmp.name, 'b.csv')))
        self.assertTrue(vehicle.replay_panels[0].plot.labels())
        self.assertIn("log ", banner.label.text())
        feature.set_log(log)
        self.assertTrue(banner.isHidden())
        # The replay on rigid tires says so, and rolls less.
        vehicle.rigid_tire.setChecked(True)
        banner.button.click()
        self.assertTrue(banner.isHidden())
        self.assertIn("Rigid tires.", vehicle.status.text())
        rigid = float(vehicle.status.text().split("roll ")[1].split()[0])
        vehicle.rigid_tire.setChecked(False)
        vehicle.log_run.click()
        self.assertNotIn("Rigid tires.", vehicle.status.text())
        soft = float(vehicle.status.text().split("roll ")[1].split()[0])
        self.assertLess(abs(rigid), 0.95 * abs(soft))
        # Another vehicle has no replay; this one has it again after.
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'coilover_car'))
        self.assertEqual([], vehicle.replay_panels[0].plot.labels())
        self.assertIsNone(vehicle.replay_panels[0].plot.cursor)
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'road_car'))
        self.assertTrue(vehicle.replay_panels[0].plot.labels())
        self.assertTrue(feature.active)
        self.assertEqual(len(times), len(feature.frames))

    def test_picked_vehicle_shows_in_the_3d_view(self):
        # The picked vehicle stands in the 3D view before any run, with the
        # body model of an imported AC car; it is no result (the frames
        # stay empty).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='coilover_car')
        view = feature.view
        vehicle = feature.analysis.vehicle
        self.assertEqual(4, len(feature._shown))
        self.assertIsNone(view._shell)
        self.assertEqual([], feature.frames)
        target = os.path.join(tmp.name, 'synthetic.json')
        feature.import_ac_vehicle(os.path.join(DATA, 'ac_synthetic'), target)
        shell = view._shell
        self.assertEqual((3, 3), shell[0].shape)
        self.assertTrue(all(pane.shell is shell for pane in view.panes))
        self.assertEqual(4, len(feature._shown))
        self.assertEqual([], feature.frames)
        # A task page without a result shows the design pose, the page of
        # a result shows the result, and the setup page changes nothing.
        vehicle.tasks.setCurrentIndex(1)
        self.assertEqual([], feature.frames)
        self.assertFalse(feature.active)
        self.assertEqual(4, len(feature._shown))
        self.assertIs(shell, view._shell)
        self.assertIs(feature._vehicle_design[1][2], view._last_pose[1])
        self._replay(feature)
        count = len(feature.frames)
        self.assertTrue(count)
        vehicle.tasks.setCurrentIndex(0)
        self.assertEqual(count, len(feature.frames))
        vehicle.tasks.setCurrentIndex(1)
        self.assertTrue(feature.active)
        self.assertEqual(count, len(feature.frames))
        # A vehicle file whose body file is gone still shows, with a
        # warning.
        with open(target) as fobj:
            raw = json.load(fobj)
        raw['body'] = 'gone.kn5'
        broken = os.path.join(tmp.name, 'broken.json')
        with open(broken, 'w') as fobj:
            json.dump(raw, fobj)
        feature.open_vehicle_file(broken)
        self.assertIsNone(view._shell)
        self.assertEqual(4, len(feature._shown))
        self.assertTrue(any("body model is not shown" in w['message']
                            for w in feature.session.warnings))

    def _steer_log(self, folder):
        """A log of 4 s at 20 m/s with a steering wheel that swings 40 deg
        to each side about an offset of 1 deg, once in 2 s."""
        path = os.path.join(folder, 'steer.csv')
        with open(path, 'w') as fobj:
            fobj.write("timestamp,speed,lateral_acc,longitudinal_acc,"
                       "steering_angle\nunix time,m/s,G,G,deg\n"
                       ",100: gps,200: canbus,200: canbus,200: canbus\n")
            for k in range(400):
                turn = math.sin(math.pi * 0.01 * k)
                fobj.write(f"{1.7e9 + 0.01 * k:.2f},20.0,{0.4 * turn:.5f},"
                           f"0.0,{1.0 - 40.0 * turn:.4f}\n")
        return path

    def _front_wheel_swing(self, feature):
        """The range (deg) of the yaw of the left front wheel the 3D view
        draws over the frames of the result in sight."""
        slider = feature.analysis.vehicle.replay.slider
        yaws = []
        for index in range(len(feature.frames)):
            slider.setValue(index)
            model = feature.view.model_of('wheel_fl')
            yaws.append(math.degrees(math.atan2(model[1, 0], model[0, 0])))
        return max(yaws) - min(yaws)

    def test_setup_page_shows_the_design_pose(self):
        feature = self._open(vehicle='coilover_car')
        view = feature.view
        vehicle = feature.analysis.vehicle
        self._replay(feature)
        self.assertGreater(len(feature.frames), 2)
        vehicle.replay.slider.setValue(2)
        replayed = view._last_pose[1]
        vehicle.replay.play.setChecked(True)
        self.assertTrue(feature.anim_timer.isActive())
        vehicle.tasks.setCurrentIndex(0)
        self.assertFalse(feature.anim_timer.isActive())
        self.assertFalse(vehicle.replay.play.isChecked())
        self.assertFalse(vehicle.replay.isEnabled())
        self.assertTrue(vehicle.replay.isVisible())
        self.assertIs(feature._vehicle_design[1][2], view._last_pose[1])
        self.assertIsNot(replayed, view._last_pose[1])
        vehicle.tasks.setCurrentIndex(1)
        self.assertTrue(vehicle.replay.isEnabled())
        self.assertEqual(2, vehicle.replay.slider.value())
        self.assertIs(feature.frames[2][2], view._last_pose[1])

    def test_a_picked_curve_keeps_its_color_when_another_is_unpicked(self):
        from solvcon.apps.suspension import _channelplot, _channels
        keys = ['load_fl', 'load_fr', 'load_rl']
        panel = _channelplot.ChannelPlot(keys)
        self.addCleanup(panel.deleteLater)
        colors = {}

        def record(curves):
            colors.update({c[0]: c[3] for c in curves})
        panel.plot.set_curves = record
        panel.show_channels(_channels.replay_channels({
            'time': np.arange(3, dtype='float64'),
            'loads': np.ones((3, 4), dtype='float64')}))
        original = colors.copy()
        self.assertEqual(3, len(set(original.values())))
        panel.boxes['load_fr'].setChecked(False)
        self.assertEqual(original['load RL [kN]'], colors['load RL [kN]'])
        panel.boxes['load_fr'].setChecked(True)
        self.assertEqual(original, colors)

    def test_a_plot_takes_the_channels_of_one_unit_only(self):
        from solvcon.apps.suspension import _channelplot
        panel = _channelplot.ChannelPlot([])
        self.addCleanup(panel.deleteLater)
        self.assertTrue(all(b.isEnabled() for b in panel.boxes.values()))
        panel.boxes['roll'].setChecked(True)
        self.assertTrue(panel.boxes['wheel_angle'].isEnabled())
        self.assertTrue(panel.boxes['roll'].isEnabled())
        self.assertFalse(panel.boxes['heave'].isEnabled())
        self.assertEqual(_channelplot.OTHER_UNIT_TIP,
                         panel.boxes['heave'].toolTip())
        panel.boxes['roll'].setChecked(False)
        self.assertTrue(panel.boxes['heave'].isEnabled())
        self.assertEqual("", panel.boxes['heave'].toolTip())

    def test_the_user_picks_the_data_and_the_count_of_the_replay_plots(
            self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        feature.set_log(self._steer_log(tmp.name))
        vehicle.log_length.setValue(3.0)
        vehicle.log_run.click()
        rates, motion = vehicle.replay_panels
        self.assertEqual(['ax', 'ay'], rates.keys())
        self.assertNotIn("correlation", vehicle.status.text())
        self.assertIn("roll [deg]", motion.plot.labels())
        # The log has a steering wheel and no gyro: what a replay does
        # not have cannot be picked.
        self.assertTrue(motion.boxes['steering_wheel_log'].isEnabled())
        self.assertFalse(motion.boxes['roll_rate_log'].isEnabled())
        # The data of a plot is what its list has ticked.
        motion.boxes['steering_wheel_log'].setChecked(True)
        motion.boxes['pitch'].setChecked(False)
        self.assertIn("steering wheel, log [deg]", motion.plot.labels())
        self.assertNotIn("pitch [deg]", motion.plot.labels())
        # The grip circle has the accelerations of the replay, and its
        # dot goes with the time.
        grip = vehicle.grip_plot
        self.assertIn(grip.TRACE, grip.labels())
        self.assertGreater(grip.largest, 0.0)
        vehicle.replay.slider.setValue(3)
        first = grip.point()
        vehicle.replay.slider.setValue(40)
        self.assertNotEqual(first, grip.point())
        motion.boxes['wheel_angle'].setChecked(True)
        _, angle = motion.plot.data("front wheels [deg]")
        out = feature.results.get(feature.session.vehicle_stem)
        np.testing.assert_allclose(np.degrees(out['wheel_angle']), angle)
        # One more plot: it shows the replay, the time, and the part that
        # plays at once, and it zooms with the others.
        vehicle.replay.slider.setValue(5)
        vehicle.add_plot.click()
        added = vehicle.replay_panels[2]
        self.assertEqual(["travel FL [mm]", "travel FR [mm]",
                          "travel RL [mm]", "travel RR [mm]"],
                         added.plot.labels())
        self.assertEqual(rates.plot.cursor, added.plot.cursor)
        self.assertTrue(added.plot.selection_enabled)
        added.set_keys(['speed_log'])
        self.assertEqual(["speed, log [km/h]"], added.plot.labels())
        limits = rates.plot.model.view_limits()
        rates.plot.model.set_view_limits(pilot.PlotLimits2d(
            1.0, 2.0, limits.ymin, limits.ymax))
        rates.plot.refresh()
        for panel in vehicle.replay_panels:
            self.assertEqual((1.0, 2.0), (panel.plot.limits().xmin,
                                          panel.plot.limits().xmax))
        # The next replay shows the data picked, in as many plots.
        vehicle.log_run.click()
        self.assertEqual(3, len(vehicle.replay_panels))
        self.assertIn("steering wheel, log [deg]", motion.plot.labels())
        self.assertEqual(["speed, log [km/h]"], added.plot.labels())
        # A plot goes at its button; the dock has room for four, and the
        # last one stays.
        vehicle.add_plot.click()
        self.assertEqual(4, len(vehicle.replay_panels))
        self.assertFalse(vehicle.add_plot.isEnabled())
        for panel in list(vehicle.replay_panels[1:]):
            panel.remove.click()
        self.assertEqual([rates], vehicle.replay_panels)
        self.assertFalse(rates.remove.isEnabled())
        self.assertTrue(vehicle.add_plot.isEnabled())
        # The time still moves the plot that is left.
        vehicle.replay.slider.setValue(7)
        self.assertEqual(feature.timeline.times[7], rates.plot.cursor)

    #: The windows the app is laid out for: what a desktop leaves to a
    #: window of a 1366 x 768, a 1600 x 900, a 1920 x 1080, a 2560 x 1440,
    #: and a 3840 x 2160 screen.
    WINDOWS = ((1366, 700), (1600, 830), (1920, 1000), (2560, 1360),
               (3840, 2080))

    def test_the_track_map_dock_shows_on_the_log_replay_page_only(self):
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        main = self.mgr.mainWindow
        main.show()
        track = feature.docks[3]
        self.assertEqual("Track map", track.windowTitle())
        vehicle.tasks.setCurrentIndex(0)
        QApplication.processEvents()
        self.assertFalse(track.isVisible())
        self.assertTrue(all(d.isVisible() for d in feature.docks[:2]))
        vehicle.tasks.setCurrentIndex(1)
        QApplication.processEvents()
        self.assertTrue(track.isVisible())
        self.assertFalse(any(d.isVisible() for d in feature.docks[:2]))
        feature.reset_workspace()
        QApplication.processEvents()
        self.assertTrue(track.isVisible())
        self.assertFalse(any(d.isVisible() for d in feature.docks[:2]))
        vehicle.tasks.setCurrentIndex(0)
        feature.reset_workspace()
        QApplication.processEvents()
        self.assertFalse(track.isVisible())
        self.assertTrue(all(d.isVisible() for d in feature.docks[:2]))

    def test_every_page_is_sound_in_every_window(self):
        # The window could not be as small as the screen, so its bottom,
        # with Play, was off the screen; a check of the widgets inside
        # their dock does not see that, the dock grows with the window.
        # Here every control of every page is checked in the window: in
        # sight, with room for its text, and on a place of its own.
        import layout_audit
        from solvcon.apps.suspension import _plots, _trackview
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        main = self.mgr.mainWindow
        main.show()
        # Every page with its results, and with the most it shows over
        # them: the device options and the note of results of old inputs.
        feature.set_log(self._gps_log(tmp.name, climb=12.0))
        vehicle.log_length.setValue(3.0)
        vehicle.log_run.click()
        vehicle.log_options.setChecked(True)
        vehicle.bias.setValue(vehicle.bias.value() + 1.0)
        self.assertFalse(vehicle.banner.isHidden())
        plots = (_plots.KCPlot, _trackview.TrackView)
        for width, height in self.WINDOWS:
            main.resize(width, height)
            feature.reset_workspace()
            QApplication.processEvents()
            self.assertEqual((width, height), (main.width(), main.height()),
                             "the window cannot be this small")
            for page in range(vehicle.tasks.count()):
                vehicle.tasks.setCurrentIndex(page)
                for count in (2, 4) if 1 == page else (0,):
                    while count and len(vehicle.replay_panels) > count:
                        vehicle.replay_panels[-1].remove.click()
                    while count and len(vehicle.replay_panels) < count:
                        vehicle.add_plot.click()
                    for _ in range(3):
                        QApplication.processEvents()
                    case = (f"{vehicle.tasks.tabText(page)}, {count} "
                            f"plots, {width} x {height}")
                    self.assertEqual([], layout_audit.layout_problems(
                        main, more=plots,
                        least={_plots.KCPlot: (180, 110),
                               _trackview.TrackView: (200, 180)}), case)
                    # The timeline is on every page, and the 3D view
                    # keeps a part of the window.
                    self.assertTrue(vehicle.replay.play.isVisible(), case)
                    self.assertTrue(vehicle.replay.slider.isVisible(), case)
                    self.assertGreater(
                        feature.view.panes[0].handle.height(), 150, case)

    def test_the_mouse_and_the_keys_work_the_replay(self):
        # What a user does with the mouse and the keys, sent as events to
        # the widgets: a call of the function behind a button does not
        # show a button that is hidden, covered, or not wired.
        from PySide6.QtCore import QTimer
        from PySide6.QtTest import QTest
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        main = self.mgr.mainWindow
        main.show()
        main.resize(1920, 1000)
        feature.reset_workspace()
        feature.set_log(self._steer_log(tmp.name))
        vehicle.tasks.setCurrentIndex(1)
        QApplication.processEvents()
        QTest.mouseClick(vehicle.log_run, Qt.LeftButton)
        timeline = feature.timeline
        last = len(timeline.times) - 1
        self.assertGreater(last, 50)
        bar = vehicle.replay

        def index():
            return bar.slider.value()

        # Play and Pause, by the button.
        self.assertEqual(0, index())
        QTest.mouseClick(bar.play, Qt.LeftButton)
        QTest.qWait(500)
        self.assertTrue(feature.anim_timer.isActive())
        moved = index()
        self.assertGreater(moved, 0)
        QTest.mouseClick(bar.play, Qt.LeftButton)
        self.assertFalse(feature.anim_timer.isActive())
        stopped = index()
        QTest.qWait(200)
        self.assertEqual(stopped, index())
        # A click on a plot moves the time there, in the 3D view too.
        rates, motion = vehicle.replay_panels
        rect = rates.plot._lineplot_rect()
        mapper = rates.plot._mapper(rect)
        at = mapper(1.0, rates.plot.limits().ymin)
        QTest.mouseClick(rates.plot, Qt.LeftButton, Qt.NoModifier,
                         QPoint(int(round(at.x())), rect.center().y()))
        self.assertAlmostEqual(1.0, timeline.times[index()], delta=0.05)
        self.assertEqual(timeline.times[index()], motion.plot.cursor)
        self.assertEqual(index(), feature._drawn)
        # A click on the groove of the slider, right of its handle.
        before = index()
        QTest.mouseClick(bar.slider, Qt.LeftButton, Qt.NoModifier,
                         QPoint(bar.slider.width() - 10,
                                bar.slider.height() // 2))
        self.assertGreater(index(), before)
        # The click opens the list in a loop of its own, so the picks
        # are made from a timer that waits for the list.
        seen = {}

        def pick():
            menu = motion.data.menu()
            if seen or not menu.isVisible():
                return
            box = motion.boxes['steering_wheel_log']
            point = QPoint(8, box.height() // 2)
            screen = menu.screen().availableGeometry()
            seen['on screen'] = screen.contains(menu.geometry())
            seen['reachable'] = menu.geometry().contains(
                box.mapToGlobal(point))
            QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier, point)
            seen['ticked'] = box.isChecked()
            seen['still open'] = menu.isVisible()
            menu.close()

        timer = QTimer()
        timer.timeout.connect(pick)
        timer.start(50)
        self.addCleanup(timer.stop)
        QTest.mouseClick(motion.data, Qt.LeftButton)
        for _ in range(40):
            if seen:
                break
            QTest.qWait(50)
        timer.stop()
        self.assertEqual({'on screen': True, 'reachable': True,
                          'ticked': True, 'still open': True}, seen)
        self.assertIn("steering wheel, log [deg]", motion.plot.labels())
        # One more plot and one less, by the buttons over the plots.
        QTest.mouseClick(vehicle.add_plot, Qt.LeftButton)
        QApplication.processEvents()
        self.assertEqual(3, len(vehicle.replay_panels))
        QTest.mouseClick(vehicle.replay_panels[2].remove, Qt.LeftButton)
        QApplication.processEvents()
        self.assertEqual(2, len(vehicle.replay_panels))

    def test_the_keys_step_and_play_the_replay(self):
        from PySide6.QtTest import QTest
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        main = self.mgr.mainWindow
        main.show()
        feature.set_log(self._steer_log(tmp.name))
        vehicle.tasks.setCurrentIndex(1)
        vehicle.log_run.click()
        vehicle.replay.slider.setValue(20)
        # A shortcut needs the keyboard, which a display without a window
        # manager does not hand out.
        main.activateWindow()
        main.raise_()
        QTest.qWaitForWindowActive(main, 3000)
        vehicle.log_run.setFocus()
        QApplication.processEvents()
        if not (vehicle.log_run.hasFocus() and main.isActiveWindow()):
            self.skipTest("the platform did not grant the keyboard")
        # With the analyses in focus the arrows step a frame, and Space
        # plays and stops.
        QTest.keyClick(vehicle.log_run, Qt.Key_Left)
        self.assertEqual(19, vehicle.replay.slider.value())
        QTest.keyClick(vehicle.log_run, Qt.Key_Right)
        self.assertEqual(20, vehicle.replay.slider.value())
        QTest.keyClick(vehicle.log_run, Qt.Key_Space)
        self.assertTrue(feature.anim_timer.isActive())
        QTest.keyClick(vehicle.log_run, Qt.Key_Space)
        self.assertFalse(feature.anim_timer.isActive())

    def test_a_vehicle_without_a_steering_ratio_says_so_and_takes_one(self):
        # The front wheels of a replay turn by the steering wheel of the
        # log over the steering ratio of the vehicle.  A vehicle file
        # without the ratio did not steer and said so only in the summary
        # of the result: the replay page says it before the run and takes
        # the ratio, and the wheels of the 3D view then turn.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        feature.ask_save = lambda p: 'temporary'
        vehicle = feature.analysis.vehicle
        self.assertFalse(vehicle.steer_note.isHidden())
        self.assertEqual(0.0, vehicle.steer_ratio.value())
        feature.set_log(self._steer_log(tmp.name))
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        self.assertIn("Not steered", vehicle.status.text())
        self.assertIn("steer_ratio", vehicle.status.text())
        # What is left is the toe change of the roll.
        self.assertLess(self._front_wheel_swing(feature), 1.0)
        # The ratio is a value of the vehicle file: it is kept as an edit
        # of the model tree is, and the replay before it is marked.
        vehicle.steer_ratio.setValue(16.0)
        self.assertTrue(vehicle.steer_note.isHidden())
        self.assertEqual(16.0, vehicle.steer_ratio.value())
        self.assertEqual(16.0, feature.session.vehicle_data(
            feature.session.vehicle_stem)['steer_ratio'])
        self.assertIn("vehicle/steer_ratio", vehicle.banner.label.text())
        vehicle.banner.button.click()
        self.assertIn("Steered by the log (steering ratio 16",
                      vehicle.status.text())
        # 40 deg to each side at the steering wheel: 2.5 deg at the wheel.
        out = feature.results.get(feature.session.vehicle_stem)
        asked = math.degrees(float(np.ptp(out['wheel_angle'])))
        self.assertAlmostEqual(5.0, asked, delta=0.1)
        self.assertAlmostEqual(asked, self._front_wheel_swing(feature),
                               delta=0.6)
        # A ratio that is no ratio changes nothing.
        vehicle.steer_ratio.setValue(0.0)
        self.assertEqual(16.0, vehicle.steer_ratio.value())
        # A vehicle with a ratio shows it.
        feature.import_ac_vehicle(os.path.join(DATA, 'ac_synthetic'),
                                  os.path.join(tmp.name, 'synthetic.json'))
        self.assertTrue(vehicle.steer_note.isHidden())
        self.assertEqual(15.0, vehicle.steer_ratio.value())

    def test_a_log_with_the_steering_angle_steers_the_replay(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open()
        vehicle = feature.analysis.vehicle
        feature.import_ac_vehicle(os.path.join(DATA, 'ac_synthetic'),
                                  os.path.join(tmp.name, 'synthetic.json'))
        log = self._steer_log(tmp.name)
        feature.set_log(log)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        # 40 deg of steering wheel at the STEER_RATIO 15 of the AC data.
        self.assertIn("Steered by the log (steering ratio 15: front wheels "
                      "-2.7 to +2.7 deg, rack -6.1 to +6.1 mm)",
                      vehicle.status.text())
        vehicle.replay_panels[1].boxes['wheel_angle'].setChecked(True)
        self.assertIn("front wheels [deg]",
                      vehicle.replay_panels[1].plot.labels())
        self.assertTrue(feature.frames)
        notes = " | ".join(w['message'] for w in feature.session.warnings)
        self.assertIn("zero offset -1.00 deg removed", notes)
        # A log without it leaves the rack alone, and says so.
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        vehicle.log_run.click()
        self.assertIn("Not steered: the log has no steering angle",
                      vehicle.status.text())

    def _gps_log(self, folder, climb=None, laps=False):
        """A log of 6 s on a circle of 300 m at 20 m/s: positions,
        speed, and the lateral acceleration of the turn; with ``climb``
        (m) also an altitude that rises by it from 230 m."""
        path = os.path.join(folder, 'circle.csv' if climb is None
                            else 'climb.csv')
        earth, lat0 = 6371008.8, math.radians(24.1)
        high = climb is not None
        with open(path, 'w') as fobj:
            fobj.write("timestamp,latitude,longitude,"
                       + ("lap_number," if laps else "")
                       + ("altitude," if high else "")
                       + "speed,lateral_acc,longitudinal_acc\n"
                       "unix time,deg,deg," + ("," if laps else "")
                       + ("m," if high else "")
                       + "m/s,G,G\n,100: gps,100: gps,"
                       + ("," if laps else "")
                       + ("100: gps," if high else "")
                       + "100: gps,calc,calc\n")
            for k in range(601):
                angle = 20.0 * 0.01 * k / 300.0
                lat = 24.1 + math.degrees(300.0 * math.sin(angle) / earth)
                lon = 120.9 + math.degrees(
                    300.0 * math.cos(angle) / (earth * math.cos(lat0)))
                alt = f"{230.0 + climb * k / 600.0:.3f}," if high else ""
                lap = (1 if k < 203 else 2 if k < 416 else 3)
                number = f"{lap}," if laps else ""
                fobj.write(f"{1.7e9 + 0.01 * k:.2f},{lat:.9f},{lon:.9f},"
                           f"{number}"
                           f"{alt}20.0,{20.0 ** 2 / 300.0 / 9.80665:.5f},"
                           "0.0\n")
        return path

    def test_log_path_is_drawn_and_follows_the_replay(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = self._gps_log(tmp.name)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        plot = vehicle.track_plot
        # The map is a 3D view in its own dock.
        self.assertIs(plot, feature.docks[3].widget())
        self.assertIsNotNone(plot.pane)
        self.assertIsNone(plot.track())

        def drawn():
            return set(plot.pane.widget.objectNames())

        # The path is there with the log, before any replay.
        feature.set_log(log)
        track = plot.track()
        self.assertAlmostEqual(6.0, track['time'][-1], places=6)
        center = (track['x'].mean(), track['y'].mean())
        self.assertIn("6 s of driving", vehicle.status.text())
        self.assertIsNone(plot.replay_window)
        self.assertIsNone(plot.cursor_point())
        self.assertEqual([], feature.frames)
        # A point every 2 m of the 120 m driven.
        self.assertTrue(55 <= len(track['time']) <= 62)
        self.assertTrue(any(name.startswith('path_') for name in drawn()))
        self.assertFalse({'window', 'marker'} & drawn())
        # This log has no altitude: the map is flat and says so.
        self.assertIsNone(track['z'])
        self.assertIn("no altitude", plot.legend.text())
        self.assertFalse(plot.exaggeration.isEnabled())
        # The replay marks its part of the path and the place of the 3D
        # frame.
        vehicle.log_start.setValue(1.0)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        self.assertIs(track, plot.track())
        self.assertEqual((1.0, 3.0), plot.replay_window)
        self.assertTrue(18 <= len(plot.window_points()) <= 22)
        self.assertTrue({'window', 'marker'} <= drawn())
        times = feature.timeline.times

        def place(time):
            return (float(np.interp(time, track['time'], track['x'])),
                    float(np.interp(time, track['time'], track['y'])))

        self.assertEqual(place(1.0), plot.cursor_point()[:2])
        vehicle.replay.slider.setValue(len(times) - 1)
        self.assertEqual(place(1.0 + times[-1]), plot.cursor_point()[:2])
        self.assertAlmostEqual(3.0, 1.0 + times[-1], places=6)
        self.assertNotEqual(place(1.0), plot.cursor_point()[:2])
        # The marker of the 3D map stands at that place.
        marker = np.array(plot.pane.widget.objectModel('marker')).reshape(
            4, 4)
        np.testing.assert_allclose(place(3.0), marker[:2, 3], atol=1e-2)
        # A replay input change: the replay stays, and so do its marks.
        vehicle.log_start.setValue(2.0)
        self.assertIs(track, plot.track())
        self.assertEqual((1.0, 3.0), plot.replay_window)
        self.assertIsNotNone(plot.cursor_point())
        # Another vehicle keeps the path of the log; it has no replay to
        # mark.
        vehicle.log_run.click()
        self.assertEqual((2.0, 4.0), plot.replay_window)
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'coilover_car'))
        self.assertIs(track, plot.track())
        self.assertIsNone(plot.replay_window)
        self.assertIsNone(plot.cursor_point())
        self.assertFalse({'window', 'marker'} & drawn())
        # Another log: the path of the last one goes; a log without a GPS
        # position says so.
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        self.assertIsNone(plot.track())
        self.assertIn("no GPS position", plot._note)
        self.assertIn("no GPS position", plot.message.text())
        # In the background: the path of the last log goes at once, and a
        # replay started while the new path is still read brings the path.
        feature.background = True
        feature.set_log(log)
        feature.wait_vehicle_job()
        self.assertIsNotNone(plot.track())
        again = shutil.copy(log, os.path.join(tmp.name, 'again.csv'))
        feature.set_log(again)
        self.assertTrue(feature.vehicle_job_running())
        self.assertIsNone(plot.track())
        self.assertFalse(vehicle.log_run.isEnabled())
        vehicle.cancel.click()
        vehicle.log_run.click()
        feature.wait_vehicle_job()
        self.assertEqual((2.0, 4.0), plot.replay_window)
        np.testing.assert_allclose(center, (plot.track()['x'].mean(),
                                            plot.track()['y'].mean()))

    def test_lap_replays_only_its_samples_until_a_manual_edit(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        feature.set_log(self._gps_log(tmp.name, laps=True))
        picker = vehicle.log_lap
        self.assertFalse(picker.isHidden())
        picker.setCurrentText("Lap 2")
        self.assertAlmostEqual(2.03, vehicle.log_start.value(), places=5)
        self.assertAlmostEqual(2.12, vehicle.log_length.value(), places=5)
        vehicle.log_run.click()
        np.testing.assert_allclose(vehicle.track_plot.replay_window,
                                   (2.03, 4.15), atol=1e-6)
        vehicle.log_length.setValue(1.0)
        self.assertEqual("Custom", picker.currentText())
        picker.setCurrentText("Lap 3")
        self.assertAlmostEqual(1.84, vehicle.log_length.value(), places=5)
        vehicle.log_start.setValue(0.0)
        self.assertEqual("Custom", picker.currentText())
        feature.set_log(self._gps_log(tmp.name, climb=2.0))
        self.assertTrue(picker.isHidden())
        self.assertEqual(0, picker.count())

    def test_the_map_shows_the_height_of_the_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        plot = vehicle.track_plot
        # 12 m up over the 120 m driven.
        feature.set_log(self._gps_log(tmp.name, climb=12.0))
        track = plot.track()
        # The height above the lowest point, smoothed over the distance.
        self.assertAlmostEqual(0.0, float(track['z'].min()), places=6)
        self.assertTrue(8.0 < float(track['z'].max()) <= 12.0)
        self.assertTrue(np.all(np.diff(track['z']) >= -1e-9))
        self.assertTrue(plot.exaggeration.isEnabled())
        self.assertEqual('speed', plot.color_by.currentData())
        self.assertIn("km/h", plot.legend.text())
        self.assertEqual(-1, plot.color_by.findData('roll'))
        plot.color_by.setCurrentIndex(plot.color_by.findData('height'))
        self.assertIn("height 0 (blue) to", plot.legend.text())
        names = set(plot.pane.widget.objectNames())
        self.assertTrue({'ground', 'curtain'} <= names)
        # The place of the replay stands at the height drawn: the height
        # times the exaggeration.
        vehicle.log_start.setValue(3.0)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        vehicle.replay.slider.setValue(len(feature.frames) - 1)
        point = plot.cursor_point()
        self.assertGreater(point[2], 4.0)

        def marker_height():
            return np.array(plot.pane.widget.objectModel(
                'marker')).reshape(4, 4)[2, 3]

        self.assertAlmostEqual(plot.exaggeration.value() * point[2],
                               marker_height(), places=2)
        plot.exaggeration.setValue(2.0)
        self.assertAlmostEqual(2.0 * point[2], marker_height(), places=2)
        plot.color_by.setCurrentIndex(plot.color_by.findData('roll'))
        self.assertIn("Roll", plot.legend.text())
        plot.color_by.setCurrentIndex(plot.color_by.findData('transfer'))
        self.assertIn("kN", plot.legend.text())
        # The camera of the user survives the frames of the replay.
        plot.pane.widget.zoomCamera(2.0)
        state = plot.pane.state()
        vehicle.replay.slider.setValue(0)
        vehicle.replay.slider.setValue(3)
        self.assertTrue(_same(state, plot.pane.state()))
        vehicle.mark_replay({'path': 'another.csv'})
        self.assertEqual(-1, plot.color_by.findData('transfer'))
        self.assertIsNone(plot.replay_window)

    def test_the_wheel_zooms_the_map_and_the_marker_keeps_its_size(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        plot = vehicle.track_plot
        widget = plot.pane.widget
        handle = plot.pane.handle

        def distance():
            state = plot.pane.state()
            return float(np.linalg.norm(state.position - state.target))

        def wheel(notches, pos=None):
            pos = QPointF(handle.rect().center()) if pos is None else pos
            QApplication.sendEvent(handle, QWheelEvent(
                pos, QPointF(handle.mapToGlobal(pos.toPoint())), QPoint(),
                QPoint(0, 120 * notches), Qt.NoButton, Qt.NoModifier,
                Qt.NoScrollPhase, False))
            QApplication.processEvents()

        # With the path alone, before any replay: a notch of the wheel
        # is a step, not a jump to a limit, and it goes back.  The limits
        # of the zoom were those of an empty scene, 20 m at most.
        feature.set_log(self._gps_log(tmp.name, climb=12.0))
        fitted = distance()
        self.assertGreater(fitted, 100.0)
        wheel(1)
        self.assertTrue(0.8 * fitted < distance() < 0.95 * fitted)
        wheel(-3)
        self.assertTrue(1.1 * fitted < distance() < 1.4 * fitted)
        # Fit shows all of the path again, for the shape the map has now.
        plot.fit.click()
        fitted = distance()
        self.assertGreater(fitted, 100.0)
        # A zoom on a part of the path away from the middle keeps that
        # part under the cursor: it left the view, because the zoom held
        # a point of the plane through the camera target, not of the
        # path.
        corner = _track.path_points(plot.track(),
                                    plot.exaggeration.value())[3]

        def pixel():
            return np.array(widget.projectPoint(
                *[float(v) for v in corner])[:2])

        held = pixel()
        middle = handle.rect().center()
        self.assertGreater(
            np.hypot(held[0] - middle.x(), held[1] - middle.y()), 30.0)
        wheel(8, QPointF(float(held[0]), float(held[1])))
        np.testing.assert_allclose(held, pixel(), atol=3.0)
        self.assertLess(distance(), 0.5 * fitted)
        plot.fit.click()
        # The marker of the place is a share of its distance to the
        # camera, so it is as large on the screen far and near, and a
        # pole stands on its place.
        vehicle.log_start.setValue(3.0)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        self.assertIn('marker_pole', set(widget.objectNames()))

        def marker_share():
            model = np.array(widget.objectModel('marker')).reshape(4, 4)
            away = np.linalg.norm(plot.pane.state().position - model[:3, 3])
            return float(np.linalg.norm(model[:3, 0]) / away)

        far = marker_share()
        self.assertTrue(0.05 < far < 0.1)
        wheel(4)
        self.assertLess(distance(), 0.7 * fitted)
        self.assertAlmostEqual(far, marker_share(), delta=0.02 * far)

    def test_the_plots_and_the_timeline_fit_the_dock_without_scrolling(self):
        # The plots of a task page and the timeline of the 3D frames are
        # in sight together: the page with plots does not scroll.
        from PySide6.QtWidgets import QScrollArea
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        main = self.mgr.mainWindow
        main.show()
        # What a desktop leaves of a 1920 x 1080 screen: the two plots a
        # replay starts with fit, under the note of a vehicle without a
        # steering ratio too.  A lower window scrolls them.
        main.resize(1920, 1000)
        feature.reset_workspace()
        QApplication.processEvents()
        self.assertEqual((1920, 1000), (main.width(), main.height()))
        # The page of the setup fields scrolls, and the plots of a
        # replay among themselves when they are too many for the page.
        self.assertEqual({vehicle.tasks.widget(0), vehicle.replay_scroll},
                         set(feature.analysis.findChildren(QScrollArea)))
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        vehicle.log_length.setValue(3.0)
        vehicle.log_run.click()
        QApplication.processEvents()
        dock = feature.docks[2]

        def top(widget):
            return widget.mapTo(dock, QPoint(0, 0)).y()

        plots = [panel.plot for panel in vehicle.replay_panels]
        self.assertEqual(2, len(plots))
        # Two plots fit: nothing scrolls.
        self.assertFalse(vehicle.steer_note.isHidden())
        self.assertFalse(
            vehicle.replay_scroll.verticalScrollBar().isVisible())
        self.assertTrue(vehicle.grip_plot.isVisible())
        # The circle of the grip is beside the plots, not under them.
        self.assertGreater(
            vehicle.grip_plot.mapTo(dock, QPoint(0, 0)).x(),
            plots[0].mapTo(dock, QPoint(0, 0)).x() + plots[0].width() - 1)
        for widget in (*plots, vehicle.replay.slider, vehicle.replay.play):
            self.assertTrue(widget.isVisible())
            self.assertGreaterEqual(top(widget), 0)
            self.assertLessEqual(top(widget) + widget.height(),
                                 dock.height())
        for plot in plots:
            self.assertGreaterEqual(plot.height(), 120)
        # The timeline is below the plots, on every task page.
        self.assertGreater(top(vehicle.replay),
                           top(vehicle.replay_panels[1].plot))
        vehicle.tasks.setCurrentIndex(0)
        QApplication.processEvents()
        self.assertTrue(vehicle.replay.slider.isVisible())
        self.assertLessEqual(top(vehicle.replay) + vehicle.replay.height(),
                             dock.height())


def _navigation_hit(view, pixel):
    from solvcon.apps.suspension import _navigation
    return _navigation.cube_hit(view.main_state(), view.cube.center(),
                                view.cube.SIZE, pixel)


def _same(a, b):
    from solvcon.apps.suspension import _navigation
    return _navigation.same_state(a, b, tol=1.e-5)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
