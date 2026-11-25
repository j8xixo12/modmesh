# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The vehicle suspension app in a live pilot window: the model tree edits
the vehicle and both axles, every change of an input drops the results of
the old input, the analyses draw their plots and their 3D frames, and the
3D view navigates.

The engine is a build option, so these tests skip where it is not built.
"""

import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from solvcon import testing

try:
    from solvcon import pilot
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    if pilot.enable:
        from solvcon.apps.suspension import _app, _engine, _window
except ImportError:
    pilot = None

ENGINE = None
if pilot is not None and pilot.enable:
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

    def test_only_the_vehicle_analyses_are_there(self):
        from PySide6.QtWidgets import QTabWidget
        feature = self._open()
        self.assertEqual(
            ["Vehicle model", "Vehicle properties", "Vehicle analysis"],
            [dock.windowTitle() for dock in feature.docks])
        tabs = feature.analysis.findChildren(QTabWidget)
        self.assertEqual([feature.analysis.vehicle.tasks], tabs)
        self.assertEqual(
            ["Setup", "Handling", "Braking / traction", "Log replay"],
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

    def test_messages_do_not_take_space_until_a_problem_occurs(self):
        feature = self._open()
        panel = feature.analysis
        self.assertFalse(panel.messages.isChecked())
        panel.warnings.show_entries([{
            'level': 'error', 'message': 'The model could not be solved.'}])
        self.assertTrue(panel.messages.isChecked())
        self.assertIn('1 need attention', panel.messages.text())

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
        tab.run.click()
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
        tab.run.click()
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

    def test_handling_and_vehicle_tuning(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        vehicle.run.click()
        self.assertIn("LLTD", vehicle.status.text())
        self.assertIn("understeer", vehicle.status.text())
        self.assertIn("roll [deg]", vehicle.roll_plot.labels())
        self.assertIn(('rear', 'arb_rate'), vehicle.setup_spins)
        vehicle.handling.click()
        self.assertIn("Limit lateral acceleration", vehicle.status.text())
        vehicle.reference.click()
        vehicle.setup_spins[('rear', 'arb_rate')].setValue(80.0)
        vehicle.setup_spins[('front', 'arb_rate')].setValue(5.0)
        vehicle.handling.click()
        self.assertIn("rear axle saturates first", vehicle.status.text())
        self.assertIn("reference", vehicle.handling_plot.labels())

    def test_vehicle_braking_and_traction(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        vehicle.bias.setValue(80.0)
        vehicle.drive.setCurrentIndex(vehicle.drive.findData(1.0))
        vehicle.longitudinal.click()
        text = vehicle.status.text()
        self.assertIn("the front axle locks first", text)
        self.assertIn("the front wheels spin first", text)
        self.assertIn("anti-dive", text)
        self.assertIn("front", vehicle.brake_plot.labels())

    def test_vehicle_frames_play_in_the_3d_view(self):
        feature = self._open(vehicle='coilover_car')
        vehicle = feature.analysis.vehicle
        self.assertEqual([], feature.frames)
        self.assertFalse(vehicle.replay.play.isEnabled())
        vehicle.run.click()
        self.assertEqual(5, len(feature.frames))
        names = feature.view.widget.objectNames()
        for suffix in ('_fl', '_fr', '_rl', '_rr'):
            self.assertIn('upright' + suffix, names)
        vehicle.replay.slider.setValue(0)
        self.assertIn("0.00 g", vehicle.replay.label.text())
        # The view follows the frame: the chassis rolls with a_y.
        vehicle.replay.slider.setValue(4)
        roll = feature.view.model_of('chassis_fl')
        self.assertGreater(abs(roll[2, 1]), 1e-3)
        vehicle.replay.play.setChecked(True)
        self.assertTrue(feature.anim_timer.isActive())
        feature._anim_tick()
        self.assertEqual(0, vehicle.replay.slider.value())
        vehicle.replay.play.setChecked(False)
        self.assertFalse(feature.anim_timer.isActive())

    def _fill(self, feature):
        """Every result the tab can show, and its 3D frames."""
        vehicle = feature.analysis.vehicle
        vehicle.run.click()
        vehicle.handling.click()
        vehicle.longitudinal.click()
        vehicle.step.click()
        for plot in (vehicle.roll_plot, vehicle.handling_plot,
                     vehicle.brake_plot, vehicle.yaw_plot):
            self.assertTrue(plot.labels())
        self.assertTrue(feature.frames)
        self.assertTrue(vehicle.replay.label.text())
        self.assertTrue(vehicle.replay.play.isEnabled())

    def _assert_dropped(self, feature, note, reference=False):
        """Nothing of a result is left: no curve, no frame, no frame
        label, no cursor; the status says ``note``.  ``reference``: the
        chosen reference curve stays."""
        vehicle = feature.analysis.vehicle
        self.assertEqual(['reference'] if reference else [],
                         vehicle.handling_plot.labels())
        for plot in (vehicle.roll_plot, vehicle.brake_plot, vehicle.yaw_plot,
                     vehicle.replay_rate_plot, vehicle.replay_angle_plot):
            self.assertEqual([], plot.labels())
        self.assertEqual([], feature.frames)
        self.assertEqual("", vehicle.replay.label.text())
        self.assertFalse(vehicle.replay.play.isEnabled())
        self.assertFalse(vehicle.replay.slider.isEnabled())
        self.assertEqual([], vehicle.pose_times)
        self.assertIsNone(vehicle.last_handling)
        self.assertIn(note, vehicle.status.text())
        # The model in sight is the design pose, not the last result.
        self.assertIs(feature._vehicle_design[1][2],
                      feature.view._last_pose[1])

    def test_every_change_of_the_vehicle_drops_its_results(self):
        feature = self._open(vehicle='coilover_car')
        feature.ask_save = lambda p: 'temporary'
        vehicle = feature.analysis.vehicle
        tree, properties = feature.tree, feature.properties

        def edit(group, name, label, text):
            tree.select(group, name)
            properties.edit_property(label, text)

        changes = (
            # A setup field.
            ("setup changed", lambda: vehicle.setup_spins[
                ('front', 'spring_rate')].setValue(70.0)),
            # The run inputs.
            ("input changed", lambda: vehicle.speed.setValue(
                vehicle.speed.value() + 10.0)),
            ("input changed", lambda: vehicle.rack.setValue(
                vehicle.rack.value() + 1.0)),
            ("input changed", lambda: vehicle.bias.setValue(
                vehicle.bias.value() + 5.0)),
            ("input changed", lambda: vehicle.drive.setCurrentIndex(
                vehicle.drive.currentIndex() + 1)),
            # The vehicle data and both corners, from the model tree.
            ("vehicle changed", lambda: edit(
                'Vehicle', 'vehicle data', 'sprung_mass', '1450')),
            ("vehicle changed", lambda: edit(
                'Front axle', 'spring', 'k', '66')),
            ("vehicle changed", lambda: edit(
                'Rear axle', 'alignment', 'camber', '-1.5')),
            ("vehicle changed", lambda: edit(
                'Rear axle', 'alignment', 'toe', '0.1')),
            ("vehicle changed", lambda: edit(
                'Front axle', 'anti-roll bar', 'k', '900')),
            ("vehicle changed", lambda: edit(
                'Rear axle', 'link_1', 'chassis', '[10, 400, 300]')),
        )
        for note, change in changes:
            self._fill(feature)
            vehicle.reference.click()
            change()
            self._assert_dropped(feature, note, reference=True)
        # Another vehicle: nothing of the last one stays, the reference
        # neither.
        self._fill(feature)
        vehicle.reference.click()
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'road_car'))
        self.assertIsNone(vehicle.reference_handling)
        self._assert_dropped(feature, "")
        self.assertEqual("", vehicle.status.text())
        # The same inputs give the same numbers run after run.
        vehicle.run.click()
        first = vehicle.status.text()
        vehicle.handling.click()
        vehicle.run.click()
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
        self.assertTrue(vehicle.yaw_plot.labels())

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
        vehicle.run.click()
        # The window is live: the run button waits, Cancel shows.
        self.assertTrue(feature.vehicle_job_running())
        self.assertFalse(vehicle.run.isEnabled())
        self.assertTrue(vehicle.cancel.isVisibleTo(vehicle))
        feature.wait_vehicle_job()
        self.assertTrue(vehicle.run.isEnabled())
        self.assertTrue(vehicle.roll_plot.labels())
        self.assertTrue(feature.frames)
        background = vehicle.status.text()
        # The same numbers as a run in place.
        feature.background = False
        vehicle.run.click()
        self.assertEqual(background, vehicle.status.text())
        # Cancel: nothing of the run is shown.
        feature.background = True
        vehicle.clear_results()
        vehicle.step.click()
        vehicle.cancel.click()
        self.assertFalse(feature.vehicle_job_running())
        self.assertEqual([], vehicle.yaw_plot.labels())
        self.assertIn("cancelled", vehicle.status.text())
        # An input change while it runs drops the run.
        vehicle.step.click()
        vehicle.speed.setValue(vehicle.speed.value() + 10.0)
        self.assertFalse(feature.vehicle_job_running())
        self.assertEqual([], vehicle.yaw_plot.labels())

    def test_background_run_sees_the_edits(self):
        feature = self._open(vehicle='road_car')
        feature.ask_save = lambda p: 'temporary'
        vehicle = feature.analysis.vehicle
        feature.tree.select('Vehicle', 'vehicle data')
        feature.properties.edit_property('sprung_mass', '1700')
        feature.tree.select('Front axle', 'spring')
        feature.properties.edit_property('k', '45')
        vehicle.run.click()
        in_place = vehicle.status.text()
        feature.background = True
        vehicle.clear_results()
        vehicle.run.click()
        feature.wait_vehicle_job()
        self.assertEqual(in_place, vehicle.status.text())
        # The edits change the result: the run without them differs.
        other = self._open(vehicle='road_car')
        other.analysis.vehicle.run.click()
        self.assertNotEqual(in_place, other.analysis.vehicle.status.text())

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
        # Every analysis runs on it.
        vehicle.run.click()
        self.assertTrue(vehicle.roll_plot.labels())
        vehicle.handling.click()
        self.assertTrue(vehicle.handling_plot.labels())
        vehicle.longitudinal.click()
        self.assertTrue(vehicle.brake_plot.labels())
        vehicle.step.click()
        self.assertTrue(vehicle.yaw_plot.labels())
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
        self.assertIn("vehicle changed", vehicle.status.text())
        self.assertEqual([], feature.frames)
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
        vehicle.handling.click()
        self.assertTrue(vehicle.handling_plot.labels())
        # Another window opens the converted file.
        other = self._open()
        self.assertEqual(stem, other.open_vehicle_file(target))
        self.assertEqual(stem, other.analysis.vehicle.vehicle.currentData())
        self.assertIsNone(other.open_vehicle_file(
            os.path.join(fixture, 'README.md')))
        self.assertIn("not opened", other.analysis.vehicle.status.text())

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
        labels = vehicle.replay_rate_plot.labels()
        self.assertIn("roll rate, model", labels)
        self.assertIn("roll rate, log", labels)
        self.assertTrue(vehicle.replay_angle_plot.labels())
        self.assertIn("roll rate: correlation", vehicle.status.text())
        times = vehicle.pose_times
        self.assertGreater(len(times), 3)
        with mock.patch.object(feature, '_vehicle_run') as run:
            vehicle.select_interval(times[1], times[-2])
            self.assertEqual(1, vehicle.replay.slider.minimum())
            self.assertEqual(len(times) - 2, vehicle.replay.slider.maximum())
            vehicle.replay.slider.setValue(len(times) - 2)
            feature.on_animate(True)
            feature._anim_tick()
            self.assertEqual(1, vehicle.replay.slider.value())
            self.assertEqual(times[1], vehicle.replay_rate_plot.cursor)
            self.assertEqual(times[1], vehicle.replay_angle_plot.cursor)
            vehicle.replay.play.setChecked(False)
            feature.on_animate(False)
            vehicle.full_replay.click()
            self.assertEqual(len(times) - 1, vehicle.replay.slider.maximum())
            vehicle.body_visible.setChecked(False)
            self.assertFalse(feature.view.body_visible)
            vehicle.body_visible.setChecked(True)
            run.assert_not_called()
        self.assertTrue(feature.frames)
        self.assertTrue(any("flipped" in w['message']
                            for w in feature.session.warnings))
        # Every replay input clears the replay: the window, the mount.
        for change in (lambda: vehicle.log_start.setValue(1.0),
                       lambda: vehicle.gyro.setCurrentIndex(1),
                       lambda: vehicle.invert_roll.setChecked(True),
                       lambda: vehicle.rigid_tire.setChecked(True),
                       lambda: feature.set_log(log)):
            vehicle.log_run.click()
            self.assertTrue(vehicle.replay_rate_plot.labels())
            change()
            self.assertEqual([], vehicle.replay_rate_plot.labels())
            self.assertEqual([], vehicle.replay_angle_plot.labels())
            self.assertEqual([], feature.frames)
        # The replay on rigid tires says so, and rolls less.
        self.assertTrue(vehicle.rigid_tire.isChecked())
        vehicle.log_run.click()
        self.assertIn("Rigid tires.", vehicle.status.text())
        rigid = float(vehicle.status.text().split("roll ")[1].split()[0])
        vehicle.rigid_tire.setChecked(False)
        vehicle.log_run.click()
        self.assertNotIn("Rigid tires.", vehicle.status.text())
        soft = float(vehicle.status.text().split("roll ")[1].split()[0])
        self.assertLess(abs(rigid), 0.95 * abs(soft))
        # Another vehicle clears it too.
        vehicle.log_run.click()
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'coilover_car'))
        self.assertEqual([], vehicle.replay_rate_plot.labels())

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
        # An input change clears the results, not the model in sight.
        vehicle.run.click()
        self.assertTrue(feature.frames)
        vehicle.speed.setValue(vehicle.speed.value() + 10.0)
        self.assertEqual([], feature.frames)
        self.assertEqual(4, len(feature._shown))
        self.assertIs(shell, view._shell)
        # The pose in sight is the design pose, not the last result.
        self.assertIs(feature._vehicle_design[1][2], view._last_pose[1])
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

    def test_a_log_with_the_steering_angle_steers_the_replay(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        feature = self._open()
        vehicle = feature.analysis.vehicle
        feature.import_ac_vehicle(os.path.join(DATA, 'ac_synthetic'),
                                  os.path.join(tmp.name, 'synthetic.json'))
        log = os.path.join(tmp.name, 'steer.csv')
        with open(log, 'w') as fobj:
            fobj.write("timestamp,speed,lateral_acc,longitudinal_acc,"
                       "steering_angle\nunix time,m/s,G,G,deg\n"
                       ",100: gps,200: canbus,200: canbus,200: canbus\n")
            for k in range(400):
                turn = math.sin(math.pi * 0.01 * k)
                fobj.write(f"{1.7e9 + 0.01 * k:.2f},20.0,{0.4 * turn:.5f},"
                           f"0.0,{1.0 - 40.0 * turn:.4f}\n")
        feature.set_log(log)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        # 40 deg of steering wheel at the STEER_RATIO 15 of the AC data.
        self.assertIn("Steered by the log (steering ratio 15: front wheels "
                      "-2.7 to +2.7 deg, rack -6.1 to +6.1 mm)",
                      vehicle.status.text())
        self.assertIn("front wheels [deg]",
                      vehicle.replay_angle_plot.labels())
        self.assertTrue(feature.frames)
        notes = " | ".join(w['message'] for w in feature.session.warnings)
        self.assertIn("zero offset -1.00 deg removed", notes)
        # A log without it leaves the rack alone, and says so.
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        vehicle.log_run.click()
        self.assertIn("Not steered: the log has no steering angle",
                      vehicle.status.text())

    def _gps_log(self, folder):
        """A log of 6 s on a circle of 300 m at 20 m/s: positions,
        speed, and the lateral acceleration of the turn."""
        path = os.path.join(folder, 'circle.csv')
        earth, lat0 = 6371008.8, math.radians(24.1)
        with open(path, 'w') as fobj:
            fobj.write("timestamp,latitude,longitude,speed,lateral_acc,"
                       "longitudinal_acc\nunix time,deg,deg,m/s,G,G\n"
                       ",100: gps,100: gps,100: gps,calc,calc\n")
            for k in range(601):
                angle = 20.0 * 0.01 * k / 300.0
                lat = 24.1 + math.degrees(300.0 * math.sin(angle) / earth)
                lon = 120.9 + math.degrees(
                    300.0 * math.cos(angle) / (earth * math.cos(lat0)))
                fobj.write(f"{1.7e9 + 0.01 * k:.2f},{lat:.9f},{lon:.9f},"
                           f"20.0,{20.0 ** 2 / 300.0 / 9.80665:.5f},0.0\n")
        return path

    def test_log_path_is_drawn_and_follows_the_replay(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = self._gps_log(tmp.name)
        feature = self._open(vehicle='road_car')
        vehicle = feature.analysis.vehicle
        plot = vehicle.track_plot
        self.assertIsNone(plot.track())
        # The path is there with the log, before any replay.
        feature.set_log(log)
        track = plot.track()
        self.assertAlmostEqual(6.0, track['time'][-1], places=6)
        center = (track['x'].mean(), track['y'].mean())
        self.assertIn("6 s of driving", vehicle.status.text())
        self.assertIsNone(plot.window)
        self.assertIsNone(plot.cursor_point())
        self.assertEqual([], feature.frames)
        # A point every 2 m of the 120 m driven.
        self.assertTrue(55 <= len(track['time']) <= 62)
        # The replay marks its part of the path and the place of the 3D
        # frame.
        vehicle.log_start.setValue(1.0)
        vehicle.log_length.setValue(2.0)
        vehicle.log_run.click()
        self.assertIs(track, plot.track())
        self.assertEqual((1.0, 3.0), plot.window)
        xs, _ = plot.window_points()
        self.assertTrue(18 <= len(xs) <= 22)
        times = vehicle.pose_times

        def place(time):
            return (float(np.interp(time, track['time'], track['x'])),
                    float(np.interp(time, track['time'], track['y'])))

        self.assertEqual(place(1.0), plot.cursor_point())
        vehicle.replay.slider.setValue(len(times) - 1)
        self.assertEqual(place(1.0 + times[-1]), plot.cursor_point())
        self.assertAlmostEqual(3.0, 1.0 + times[-1], places=6)
        self.assertNotEqual(place(1.0), plot.cursor_point())
        # A replay input change: the marks of the old replay go, the path
        # of the log stays.
        vehicle.log_start.setValue(2.0)
        self.assertIs(track, plot.track())
        self.assertIsNone(plot.window)
        self.assertIsNone(plot.cursor_point())
        # Another vehicle keeps the path of the log too.
        vehicle.log_run.click()
        self.assertEqual((2.0, 4.0), plot.window)
        vehicle.vehicle.setCurrentIndex(vehicle.vehicle.findData(
            'coilover_car'))
        self.assertIs(track, plot.track())
        self.assertIsNone(plot.window)
        self.assertIsNone(plot.cursor_point())
        # Another log: the path of the last one goes; a log without a GPS
        # position says so.
        feature.set_log(os.path.join(DATA, 'racechrono_synthetic',
                                     'session_v3.csv'))
        self.assertIsNone(plot.track())
        self.assertIn("no GPS position", plot._note)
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
        vehicle.log_run.click()
        feature.wait_vehicle_job()
        self.assertEqual((2.0, 4.0), plot.window)
        np.testing.assert_allclose(center, (plot.track()['x'].mean(),
                                            plot.track()['y'].mean()))

    def test_a_short_dock_scrolls_instead_of_clipping(self):
        # The analyses sit in a scroll area: a short dock keeps the page at
        # its readable height and scrolls.
        from PySide6.QtWidgets import QScrollArea
        feature = self._open()
        page = feature.analysis.vehicle.parent().parent()
        self.assertIsInstance(page, QScrollArea)
        self.assertTrue(page.widgetResizable())
        self.mgr.mainWindow.show()
        self.mgr.mainWindow.resize(900, 520)
        QApplication.processEvents()
        self.assertGreaterEqual(page.widget().height(),
                                _window.PAGE_MIN_HEIGHT)
        if page.viewport().height() < _window.PAGE_MIN_HEIGHT:
            self.assertGreater(page.verticalScrollBar().maximum(), 0)


def _navigation_hit(view, pixel):
    from solvcon.apps.suspension import _navigation
    return _navigation.cube_hit(view.main_state(), view.cube.center(),
                                view.cube.SIZE, pixel)


def _same(a, b):
    from solvcon.apps.suspension import _navigation
    return _navigation.same_state(a, b, tol=1.e-5)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
