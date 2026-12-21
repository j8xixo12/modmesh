# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The vehicle session without the GUI: the model tree it shows, the edits
of the vehicle data and of the corner of each axle, and the analyses.

The engine is a build option, so these tests skip where it is not built.
"""

import csv
import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from solvcon.apps import suspension
from solvcon.apps.suspension import _engine, _jobs, _scene, _session
from solvcon.multibody.suspension import replay

try:
    ENGINE = _engine.load()
except _engine.EngineUnavailable as exc:
    ENGINE = None
    WHY = str(exc)
else:
    WHY = ""

requires_engine = unittest.skipUnless(ENGINE, f"no engine: {WHY}")


class WheelMeshTC(unittest.TestCase):
    """The wheel of the 3D view: a tire of revolution with a rounded
    section and grooves, and a rim with a barrel, flanges, hub, and
    spokes."""

    def test_tire_section(self):
        radius, rim, width = 330.0, 0.62 * 330.0, 0.6 * 330.0
        cols = _scene.tire_columns(radius, rim, width)
        ys = [y for y, _, _ in cols]
        self.assertEqual(sorted(ys), ys)
        self.assertAlmostEqual(-0.5 * width, ys[0])
        self.assertAlmostEqual(0.5 * width, ys[-1])
        tops = np.array([top for _, _, top in cols])
        self.assertAlmostEqual(radius, tops.max(), delta=0.01)
        # The sidewalls fall to the bead, just above the rim.
        self.assertAlmostEqual(rim + 5.0, tops[0])
        self.assertAlmostEqual(rim + 5.0, tops[-1])
        # The center groove (4 percent of the width) is 5 mm deep.
        center = [top for y, _, top in cols
                  if abs(y) <= 0.02 * width + 1e-9]
        self.assertTrue(center)
        for top in center:
            self.assertAlmostEqual(radius - 5.0, top, delta=0.01)

    def test_revolve_shares_the_nodes(self):
        # Only the outer shell is a boundary: inside and outside surfaces
        # of every strip and the two end walls, nothing between the cells.
        cols = _scene.tire_columns(330.0, 204.6, 198.0)
        builder = _scene.MeshBuilder()
        builder.revolve((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), cols, nseg=96)
        mesh = builder.build()
        self.assertEqual(96 * len(cols) * 2, len(builder.nodes))
        self.assertEqual(96 * (len(cols) - 1), mesh.ncell)
        self.assertEqual(96 * (2 * (len(cols) - 1) + 2), mesh.nbound)
        nodes = np.array(builder.nodes)
        self.assertLessEqual(np.hypot(nodes[:, 0], nodes[:, 2]).max(),
                             330.0 + 1e-9)
        with self.assertRaises(ValueError):
            builder.revolve((0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                            [(0.0, 2.0, 1.0), (1.0, 2.0, 3.0)])

    def test_wheel_meshes_ride_with_the_upright(self):
        from solvcon.multibody.suspension.model import CornerModel
        geom = _scene.CornerGeometry(CornerModel.load("race_front_corner"))
        meshes = geom.body_meshes()
        self.assertIn('wheel', meshes)
        self.assertIn('rim', meshes)
        self.assertEqual(1.0, geom.outboard())
        pose = {body: (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
                for body in ('chassis', 'upright', 'rocker', 'rack')}
        poses = geom.object_poses(pose)
        self.assertIs(poses['wheel'], pose['upright'])
        self.assertIs(poses['rim'], pose['upright'])

    def test_knuckle_turns_around_the_tire(self):
        # A ball joint above the tire (the Audi upper links) is reached by
        # a swan neck past the inboard flange, not a bar through the tread.
        from solvcon.multibody.suspension.model import CornerModel
        geom = _scene.CornerGeometry(CornerModel.load(
            "virtual_kingpin_front"))
        local = geom.upright_local('upper_front_outer')
        self.assertFalse(geom.in_wheel(local))
        self.assertTrue(any(geom.in_wheel(s * local)
                            for s in np.linspace(0.0, 1.0, 65)))
        path = geom.knuckle_path(local)
        self.assertEqual(4, len(path))
        np.testing.assert_allclose(local, path[-1])
        for start, end in zip(path[:-1], path[1:]):
            for s in np.linspace(0.0, 1.0, 65):
                self.assertFalse(geom.in_wheel(start + s * (end - start)))
        # A pickup inside the barrel keeps its straight bar.
        low = geom.upright_local('lower_front_outer')
        self.assertEqual(2, len(geom.knuckle_path(low)))

    def test_no_knuckle_bar_enters_the_wheel(self):
        # No knuckle bar of a library model enters the tire or the rim; the
        # rim grows to hold the ball joints inside its barrel.
        from solvcon.multibody.suspension import model
        for path in sorted(model.DATA_DIR.glob('*.json')):
            geom = _scene.CornerGeometry(model.CornerModel.load(path))
            for name in geom.upright_points:
                if 'wheel_center' == name:
                    continue
                bar = geom.knuckle_path(geom.upright_local(name))
                for start, end in zip(bar[:-1], bar[1:]):
                    for s in np.linspace(0.0, 1.0, 41):
                        self.assertFalse(
                            geom.in_wheel(start + s * (end - start)),
                            f"{path.stem}: knuckle bar of {name}")


class AlignmentTC(unittest.TestCase):
    """Camber and toe of a corner file are the direction of its wheel spin
    axis (the left wheel: + y outboard)."""

    def test_angles_of_a_spin_axis(self):
        # The converter of Assetto Corsa data: camber -3.4 deg, 0.2756 deg
        # toe-in.
        camber, toe = math.radians(-3.4), math.radians(0.2756)
        corner = {'wheel': {'spin_axis': [
            math.sin(toe) * math.cos(camber),
            math.cos(toe) * math.cos(camber), -math.sin(camber)]}}
        angles = _session.alignment(corner)
        self.assertAlmostEqual(-3.4, angles['camber'], places=9)
        self.assertAlmostEqual(0.2756, angles['toe'], places=9)

    def test_one_angle_changes_and_the_other_stays(self):
        corner = {'wheel': {'spin_axis': [0.0, 1.0, 0.0]}}
        _session.set_alignment(corner, 'camber', -2.5)
        _session.set_alignment(corner, 'toe', 0.3)
        _session.set_alignment(corner, 'camber', -1.0)
        angles = _session.alignment(corner)
        self.assertAlmostEqual(-1.0, angles['camber'], places=9)
        self.assertAlmostEqual(0.3, angles['toe'], places=9)
        self.assertAlmostEqual(1.0, float(np.linalg.norm(
            corner['wheel']['spin_axis'])), places=12)

    def test_a_bad_angle_is_refused(self):
        corner = {'wheel': {'spin_axis': [0.0, 1.0, 0.0]}}
        with self.assertRaisesRegex(ValueError, "within 30 deg"):
            _session.set_alignment(corner, 'camber', 45.0)
        with self.assertRaisesRegex(ValueError, "no alignment angle"):
            _session.set_alignment(corner, 'caster', 1.0)
        self.assertEqual([0.0, 1.0, 0.0], corner['wheel']['spin_axis'])


@requires_engine
class VehicleEditTC(unittest.TestCase):
    """The model tree of a vehicle and the edits of its values: an edit is
    kept in the session, reaches the vehicle the analyses build, and is
    written by save to the file that holds the value."""

    def _session(self):
        sess = _session.SuspensionSession(ENGINE)
        sess.set_vehicle('coilover_car')
        return sess

    def _copy(self, tmp, inline_rear=False):
        """A copy of the coilover car and its corner files in ``tmp``; the
        rear corner in the vehicle file with ``inline_rear``."""
        from solvcon.multibody.suspension import car, model
        with open(os.path.join(car.DATA_DIR, 'coilover_car.json')) as fobj:
            data = json.load(fobj)
        for axle in _session.AXLES:
            source = model.DATA_DIR / f"{data[axle]}.json"
            if inline_rear and 'rear' == axle:
                with open(source) as fobj:
                    data[axle] = json.load(fobj)
                continue
            shutil.copy(source, os.path.join(tmp, f"{axle}.json"))
            data[axle] = f"{axle}.json"
        path = os.path.join(tmp, 'car.json')
        with open(path, 'w') as fobj:
            json.dump(data, fobj)
        return path

    def test_tree_has_the_vehicle_and_both_axles(self):
        sess = _session.SuspensionSession(ENGINE)
        self.assertEqual([], sess.outline())
        sess.set_vehicle('coilover_car')
        out = sess.outline()
        self.assertEqual(['Vehicle', 'Front axle', 'Rear axle'],
                         [group for group, _ in out])
        for group in ('Front axle', 'Rear axle'):
            names = [name for name, _ in dict(out)[group]]
            for name in ('alignment', 'spring', 'anti-roll bar', 'tire',
                         'upright'):
                self.assertIn(name, names, group)
        self.assertIn('strut', [n for n, _ in dict(out)['Front axle']])
        self.assertIn('link_5', [n for n, _ in dict(out)['Rear axle']])
        # Every editable row names its part and has a unit column.
        rows = sess.editable('Front axle', 'spring')
        self.assertIn(('k', ('front', 'spring', 'k'), "N/mm", "60.0"),
                      rows)
        rows = sess.editable('Vehicle', 'vehicle data')
        self.assertIn(('sprung_mass', ('vehicle', 'sprung_mass'), "kg"),
                      [row[:3] for row in rows])

    def test_spring_edit_reaches_one_axle_of_the_vehicle(self):
        sess = self._session()
        before = sess.vehicle_readouts('coilover_car')
        sess.edit(('front', 'spring', 'k'), '120')
        self.assertEqual({('coilover_car', 'front')}, sess.dirty)
        vm = sess._vehicle('coilover_car', None)
        self.assertEqual(120.0e3, vm.front.spring_k)
        self.assertEqual(
            120.0, sess.vehicle_setup('coilover_car')['front']['spring_rate'])
        after = sess.vehicle_readouts('coilover_car')
        # The wheel rate follows the spring: k MR^2 doubles.
        mr = before['front']['motion_ratio']
        self.assertAlmostEqual(
            60.0 * mr * mr, after['front']['wheel_rate']
            - before['front']['wheel_rate'], delta=0.5)
        self.assertEqual(before['rear'], after['rear'])
        # The files are as they were.
        other = _session.SuspensionSession(ENGINE)
        self.assertEqual(
            60.0, other.axle_data('coilover_car', 'front')['spring']['k'])

    def test_camber_and_toe_edits_are_the_static_alignment(self):
        sess = self._session()
        before = sess.vehicle_readouts('coilover_car')
        rows = dict((row[0], row) for row in sess.editable('Rear axle',
                                                           'alignment'))
        self.assertEqual(('rear', '__alignment__', 'camber'),
                         rows['camber'][1])
        self.assertEqual("deg", rows['camber'][2])
        sess.edit(('rear', '__alignment__', 'camber'), '-2.5')
        sess.edit(('rear', '__alignment__', 'toe'), '0.2')
        out = sess.vehicle_readouts('coilover_car')
        self.assertTrue(out['completed'], out['message'])
        # The K&C rig of the engine reads the edited angles.
        self.assertAlmostEqual(-2.5, out['rear']['camber'], places=6)
        self.assertAlmostEqual(0.2, out['rear']['toe'], places=6)
        # The other axle keeps its alignment.
        self.assertEqual(before['front']['camber'], out['front']['camber'])
        self.assertEqual(before['front']['toe'], out['front']['toe'])

    def test_a_bad_edit_keeps_the_vehicle(self):
        sess = self._session()
        for path, text, why in (
                (('front', 'spring', 'k'), '"soft"', "takes a number"),
                (('front', 'spring', 'k'), '0', "must be positive"),
                (('front', 'spring', 'chassis'), '[1, 2]',
                 "a list of 3 values"),
                (('vehicle', 'front_fraction'), '1.5', "between 0 and 1"),
                (('front', '__alignment__', 'camber'), '60',
                 "within 30 deg"),
                # A tie rod without a length.
                (('front', 'links', 'tie_rod', 'upright'),
                 '[-194.68, 370.0, 308.2529]', "does not assemble"),
                (('front', 'wheel', 'spin_axis'), '[0, 0, 0]',
                 "no direction"),
                (('rear', 'upright', 'mass'), '-1', "must be positive")):
            with self.assertRaises(ValueError, msg=str(path)) as caught:
                sess.edit(path, text)
            self.assertIn(why, str(caught.exception))
        self.assertEqual(set(), sess.dirty)
        self.assertEqual({}, sess.axle_raw)
        self.assertEqual({}, sess.vehicle_raw)

    def test_a_cancelled_edit_is_restored(self):
        sess = self._session()
        sess.edit(('vehicle', 'sprung_mass'), '1400')
        state = sess.edit_state()
        sess.edit(('front', 'spring', 'k'), '90')
        sess.edit(('vehicle', 'sprung_mass'), '1300')
        sess.restore_edits(state)
        self.assertEqual({('coilover_car', 'vehicle')}, sess.dirty)
        self.assertEqual(1400, sess.vehicle_data('coilover_car')
                         ['sprung_mass'])
        self.assertEqual(
            60.0, sess.axle_data('coilover_car', 'front')['spring']['k'])

    def test_save_writes_each_part_to_its_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess = _session.SuspensionSession(ENGINE)
            stem = sess.add_vehicle_file(self._copy(tmp))
            sess.set_vehicle(stem)
            front = os.path.join(tmp, 'front.json')
            self.assertEqual(front, sess.part_file(stem, 'front'))
            self.assertEqual(stem, sess.part_file(stem, 'vehicle'))
            sess.edit(('front', 'spring', 'k'), '75')
            sess.edit(('vehicle', 'cg_height'), '500')
            self.assertEqual([front, stem], sess.save())
            self.assertEqual(set(), sess.dirty)
            with open(front) as fobj:
                self.assertEqual(75, json.load(fobj)['spring']['k'])
            with open(stem) as fobj:
                data = json.load(fobj)
            self.assertEqual(500, data['cg_height'])
            # The vehicle file still names its corner files.
            self.assertEqual('front.json', data['front'])
            with open(os.path.join(tmp, 'rear.json')) as fobj:
                self.assertEqual(50.0, json.load(fobj)['spring']['k'])
            # Another session reads the saved values.
            other = _session.SuspensionSession(ENGINE)
            other.add_vehicle_file(stem)
            self.assertEqual(75.0e3,
                             other._vehicle(stem, None).front.spring_k)
            self.assertEqual([], sess.save())

    def test_an_inline_corner_is_saved_in_the_vehicle_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess = _session.SuspensionSession(ENGINE)
            stem = sess.add_vehicle_file(self._copy(tmp, inline_rear=True))
            sess.set_vehicle(stem)
            self.assertIsNone(sess.axle_file(stem, 'rear'))
            self.assertEqual(stem, sess.part_file(stem, 'rear'))
            sess.edit(('rear', 'spring', 'k'), '44')
            self.assertEqual([stem], sess.save())
            with open(stem) as fobj:
                self.assertEqual(44, json.load(fobj)['rear']['spring']['k'])

    def test_a_child_process_session_has_the_edits(self):
        sess = self._session()
        sess.edit(('front', 'spring', 'k'), '120')
        child = _jobs._rebuild(_jobs.session_state(sess))
        self.assertEqual('coilover_car', child.vehicle_stem)
        self.assertEqual(120.0e3,
                         child._vehicle('coilover_car', None).front.spring_k)


@requires_engine
class VehicleAnalysisTC(unittest.TestCase):
    """The analyses of the session (validated in the tests of the
    suspension package)."""

    def test_vehicle_setup_and_readouts(self):
        sess = _session.SuspensionSession(ENGINE)
        setups = sess.vehicle_setup('coilover_car')
        self.assertEqual(60.0, setups['front']['spring_rate'])
        self.assertIn('arb_rate', setups['rear'])
        ro = sess.vehicle_readouts('coilover_car', setups)
        self.assertTrue(ro['completed'], ro['message'])
        self.assertGreater(ro['front']['roll_stiffness'],
                           ro['front']['roll_stiffness_springs'])


@requires_engine
class LogReplayTC(unittest.TestCase):
    """The replay of a RaceChrono log on a vehicle: a log whose gyro roll
    rate is the roll rate of the model itself meets it (the pipeline of
    the reader, the windowing, the signs, and the comparison)."""

    DATA = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir,
                        'data', 'multibody', 'racechrono_synthetic')

    def test_output_record_count_and_quantized_coverage(self):
        sess = suspension.SuspensionSession(ENGINE)
        store = suspension.ResultStore()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'short.csv')
            for end in (.02, .0299999999):
                with self.subTest(end=end):
                    with open(path, 'w') as fobj:
                        fobj.write("time (s),lateral_acc (m/s^2)\n"
                                   f"0,0\n0.01,0\n{end},0\n")
                    out = sess.run_log_replay('road_car', path, 0., end)
                    self.assertTrue(out['completed'], out['message'])
                    np.testing.assert_allclose(out['time'], [0., .01, .02])
                    store.put('road_car', out)
                    self.assertTrue(store.can_pin('road_car'))
                    self.assertEqual(3, out['expected_records'])
                    if end == .02:
                        for key, value in list(out.items()):
                            if isinstance(value, np.ndarray) \
                                    and value.ndim and len(value) == 3:
                                out[key] = value[[0, 2]]
                        store.put('road_car', out)
                        self.assertFalse(store.can_pin('road_car'))

    def test_oversized_csv_field_is_a_read_error(self):
        sess = suspension.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'oversized.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),speed (m/s)\n0,")
                fobj.write("9" * (csv.field_size_limit() + 1))
            result = sess.read_log(path)
        self.assertFalse(result['completed'])
        self.assertIn("CSV", result['message'])
        self.assertEqual(['error'], [w['level'] for w in sess.warnings])

    def test_driver_data_without_positions_or_replay(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'pedals.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),lap_number,brake_pos (%),speed (km/h)\n"
                           "0,1,0,36\n1,1,80,18\n2,2,0,36\n3,2,10,54\n")
            result = sess.read_log(path)
            failed = sess.run_log_replay('road_car', path)
        self.assertTrue(result['completed'])
        self.assertFalse(result['track']['completed'])
        self.assertEqual([(1, 0., 1.), (2, 2., 3.)], result['track']['laps'])
        self.assertFalse(failed['completed'])
        self.assertIn("no lateral acceleration", failed['message'])
        np.testing.assert_equal(result['driver']['data']['speed'],
                                [10., 5., 10., 15.])

    def test_retain_model_and_inputs_across_setup_changes(self):
        sess = suspension.SuspensionSession(ENGINE)
        store = suspension.ResultStore()
        path = os.path.join(self.DATA, 'session_v3.csv')
        stem = 'coilover_car'
        setups = sess.vehicle_setup(stem)
        original = setups['front']['tire_rate']
        for slot, rate in [('A', original), ('B', original + 20.)]:
            setups['front']['tire_rate'] = rate
            out = sess.run_log_replay(stem, path, 0., .5, setups=setups)
            self.assertTrue(out['completed'], out['message'])
            store.put(stem, out)
            store.pin(stem, slot)
        a, b = store.pair(stem)
        self.assertEqual(sess.model_data(stem), a['inputs']['model'])
        self.assertEqual(original, a['inputs']['setups']['front']['tire_rate'])
        self.assertEqual((0., .5), b['inputs']['window'])
        self.assertEqual(original, sess.vehicle_setup(stem)['front'][
            'tire_rate'])
        curves = store.responses(stem)
        self.assertIn('load_fl', curves)
        self.assertGreater(abs(curves['roll'][2].values).max(), 0.)

    def test_unknown_setup_axle_does_not_replay_the_baseline(self):
        sess = suspension.SuspensionSession(ENGINE)
        path = os.path.join(self.DATA, 'session_v3.csv')
        out = sess.run_log_replay('coilover_car', path, 0., .2,
                                  setups={'frnot': {'spring_rate': 50.}})
        self.assertFalse(out['completed'])
        self.assertIn('frnot', out['message'])

    def test_replay_includes_the_last_sample_of_the_selected_lap(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'lap.csv')
            with open(path, 'w') as fobj:
                fobj.write('time (s),lap_number,lateral_acc (m/s^2)\n'
                           '0,1,0\n0.0046,2,0\n0.05,2,1\n0.105,2,2\n'
                           '0.106,3,3\n')
            _, start, end = sess.read_log(path)['driver']['laps'][0]
            out = sess.run_log_replay('road_car', path, start, end - start)
        self.assertTrue(out['completed'], out['message'])
        self.assertFalse(out['clipped'])
        np.testing.assert_equal(out['replay_input']['ay'], [0., 1., 2.])

    def test_custom_replay_keeps_both_unix_time_boundaries(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'unix.csv')
            with open(path, 'w') as fobj:
                fobj.write('timestamp,lateral_acc,brake_pos\n'
                           'unix time,m/s^2,%\n'
                           '1700000000,0,0\n1700000093.2999999,1,10\n'
                           '1700000093.3,2,20\n1700000093.329,3,30\n'
                           '1700000093.4,4,40\n1700000093.4000001,5,50\n')
            out = sess.run_log_replay('road_car', path, 93.3, .1)
        self.assertTrue(out['completed'], out['message'])
        self.assertFalse(out['clipped'])
        self.assertEqual(93.3, out['start'])
        np.testing.assert_equal(out['replay_input']['ay'], [2., 3., 4.])
        np.testing.assert_equal(out['logged']['brake_pos'], [20., 30., 40.])
        self.assertEqual(.1, out['time'][-1])

    def test_sampling_limits_on_the_log_clock(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'clock.csv')
            with open(path, 'w') as fobj:
                fobj.write('time (s),lateral_acc (m/s^2)\n'
                           '0,0\n1.22,0\n2.22,0\n3.2200001,0\n'
                           '65536,0\n65536.01,0\n')
            for start, length in ((1.22, 1.), (65536., .01)):
                with self.subTest(start=start):
                    out = sess.run_log_replay('road_car', path, start, length)
                    self.assertTrue(out['completed'], out['message'])
                    self.assertFalse(out['clipped'])
                    self.assertEqual(length, out['time'][-1])
            gap = sess.run_log_replay('road_car', path, 2.22, 1.0000001)
            self.assertFalse(gap['completed'])
            self.assertIn('gap in replay inputs', gap['message'])

    def test_replay_uses_the_vehicle_shares_unless_overridden(self):
        sess = _session.SuspensionSession(ENGINE)
        path = os.path.join(self.DATA, 'session_v3.csv')
        data = sess.model_data('road_car')
        data.update(brake_bias=.5487654, drive_split=.2)
        with tempfile.TemporaryDirectory() as tmp:
            vehicle = os.path.join(tmp, 'car.json')
            with open(vehicle, 'w') as fobj:
                json.dump(data, fobj)
            default = sess.run_log_replay('road_car', path, 0, .2)
            saved = sess.run_log_replay(vehicle, path, 0, .2)
            override = sess.run_log_replay(vehicle, path, 0, .2,
                                           brake_bias=0., drive_split=0.)
        for out, brake, drive in ((saved, .5487654, .2), (override, 0., 0.),
                                  (default, .65, 0.)):
            self.assertTrue(out['completed'], out['message'])
            self.assertEqual(brake, out['inputs']['options']['brake_bias'])
            self.assertEqual(drive, out['inputs']['options']['drive_split'])

    def test_window_ending_or_starting_in_a_time_gap_is_clipped(self):
        sess = _session.SuspensionSession(ENGINE)
        store = suspension.ResultStore()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'gap.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),lateral_acc (G)\n"
                           "0,0\n0.1,0\n0.2,0\n5,0\n5.1,0\n5.2,0\n")
            for start, length, clipped in (
                    (0., 3., True), (2., 3.2, True),
                    (0., .2, False), (5., .2, False), (.01, .19, False)):
                with self.subTest(start=start, length=length):
                    out = sess.run_log_replay('road_car', path, start, length)
                    self.assertTrue(out['completed'], out['message'])
                    self.assertEqual(clipped, out['clipped'])
                    store.put('road_car', out)
                    self.assertEqual(not clipped, store.can_pin('road_car'))

    def test_clipped_window_and_sparse_pedals_are_diagnostic_only(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'short.csv')
            with open(path, 'w') as fobj:
                fobj.write('time (s),lateral_acc (G),longitudinal_acc (G),'
                           'brake_pos (%),brake_pressure (bar),gear\n'
                           '0,0,0,0,0,3\n0.1,0,-0.7,40,0,3\n'
                           '0.2,0,-0.7,,,\n0.3,0,-0.7,60,2,2\n')
            out = sess.run_log_replay('road_car', path, 0., 1.)
        self.assertTrue(out['completed'], out['message'])
        self.assertTrue(out['clipped'])
        self.assertFalse(out['stop_reason'])
        self.assertTrue(any('zero in 1/2' in s for s in out['notes']))
        np.testing.assert_equal(out['logged']['gear'], [3, 3, np.nan, 2])
        np.testing.assert_equal(out['logged']['brake_pressure'],
                                [0, 0, np.nan, 200000])
        store = suspension.ResultStore()
        store.put('road_car', out)
        self.assertFalse(store.can_pin('road_car'))

    def test_delayed_can_and_partial_run(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'can.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),latitude,longitude,lateral_acc (G),"
                           "speed (m/s),gyro_x (rad/s),gyro_z (rad/s)\n"
                           "0,24,120,,20,,\n5,24,120.1,,20,,\n"
                           "10.492,24,120.2,0,20,,\n"
                           "10.592,24,120.3,0,20,1,3\n"
                           "10.692,24,120.4,0,20,2,4\n")
            early = sess.run_log_replay('road_car', path, 0, 5)
            self.assertFalse(early['completed'])
            self.assertEqual(['error'], [w['level'] for w in sess.warnings])
            self.assertIn('10.492', early['message'])
            partial = {
                'time': np.array([0., .15], dtype='float64'),
                'stop_reason': 'diverged at 0.157 s', 'lift_time': .1,
                'grip_warning': 'demand exceeds tire grip at 0.090 s',
                'roll_rate': np.zeros(2, dtype='float64'),
            }
            with mock.patch.object(replay, 'acceleration_replay',
                                   return_value=partial):
                out = sess.run_log_replay('road_car', path, 0, 11)
        self.assertTrue(out['completed'], out['message'])
        self.assertEqual(10.492, out['start'])
        self.assertEqual(.1, out['lift_time'])
        np.testing.assert_allclose(out['replay_input']['time'], [0., .1, .2])
        self.assertEqual((0., 11.), out['inputs']['window'])
        self.assertNotIn('yaw_stiffness', out['inputs'])
        self.assertFalse(any('restrains yaw' in note for note in out['notes']))
        self.assertEqual(0., out['track']['time'][0])
        np.testing.assert_allclose(out['log_time'], [0, .1])
        np.testing.assert_equal(out['logged']['speed'], [20, 20])
        self.assertNotIn('yaw_rate', out['logged'])
        self.assertNotIn('roll_rate', out['measured'])
        self.assertFalse(out['comparison'])
        messages = ' '.join(w['message'] for w in sess.warnings
                            if w['level'] == 'warning')
        self.assertIn('no longitudinal acceleration', messages)
        self.assertIn('clipped', messages)
        self.assertIn('partial replay through 0.150 s: diverged at 0.157 s',
                      messages)
        self.assertEqual(1, messages.count(out['grip_warning']))
        lift = [note for note in out['notes']
                if 'Real wheel lift cannot be inferred' in note]
        self.assertEqual(1, len(lift))
        self.assertIn('0.100 s from replay start', lift[0])
        self.assertEqual(1, messages.count(lift[0]))

    def test_wheel_unload_at_start_and_no_unload(self):
        sess = _session.SuspensionSession(ENGINE)
        path = os.path.join(self.DATA, 'session_v3.csv')
        for onset in (0., None):
            with self.subTest(onset=onset):
                run = {'time': np.array([0., .1], dtype='float64'),
                       'lift_time': onset,
                       'roll_rate': np.zeros(2, dtype='float64'),
                       'pitch_rate': np.zeros(2, dtype='float64')}
                with mock.patch.object(replay, 'acceleration_replay',
                                       return_value=run):
                    out = sess.run_log_replay('road_car', path, 0., .2)
                self.assertTrue(out['completed'], out['message'])
                notes = [note for note in out['notes']
                         if 'Real wheel lift cannot be inferred' in note]
                warnings = [w for w in sess.warnings
                            if 'Real wheel lift cannot be inferred'
                            in w['message']]
                self.assertEqual(int(onset is not None), len(notes))
                self.assertEqual(len(notes), len(warnings))
                if notes:
                    self.assertIn('0.000 s from replay start', notes[0])
                    self.assertIn('zero normal load', notes[0])
                    self.assertIn('longitudinal force split', notes[0])
                    self.assertIn('lateral damping', notes[0])
                    self.assertEqual('warning', warnings[0]['level'])
                    self.assertIn(notes[0], warnings[0]['message'])

    def test_optional_gaps_keep_log_time(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'gyro.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),lateral_acc (G),gyro_x (rad/s),"
                           "gyro_z (rad/s)\n0,0,,\n0.1,0,1,3\n0.2,0,2,4\n")
            run = {'time': np.array([0., .21], dtype='float64'),
                   'roll_rate': np.zeros(2, dtype='float64')}
            with mock.patch.object(replay, 'acceleration_replay',
                                   return_value=run):
                out = sess.run_log_replay('road_car', path, 0, 1)
        self.assertTrue(out['completed'], out['message'])
        np.testing.assert_equal(out['measured']['roll_rate'], [np.nan, 1, 2])
        np.testing.assert_equal(out['logged']['yaw_rate'], [np.nan, 3, 4])
        self.assertAlmostEqual(out['comparison']['roll_rate']['rms_measured'],
                               math.sqrt(2.5))

    def test_gap_in_required_input(self):
        sess = _session.SuspensionSession(ENGINE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'gap.csv')
            with open(path, 'w') as fobj:
                fobj.write("time (s),lateral_acc (G)\n"
                           "0,0\n0.1,0\n1,\n2,0\n2.1,0\n")
            out = sess.run_log_replay('road_car', path, 0, 3)
        self.assertFalse(out['completed'])
        self.assertIn('gap', out['message'])

    def test_the_model_roll_rate_comes_back(self):
        import csv
        sess = _session.SuspensionSession(ENGINE)
        source = os.path.join(self.DATA, 'session_v3.csv')
        first = sess.run_log_replay('road_car', source, 1.0, 4.0)
        self.assertTrue(first['completed'], first['message'])
        self.assertTrue(any(w['level'] == 'warning' and
                            "flipped" in w['message']
                            for w in sess.warnings))
        self.assertTrue(any(w['level'] == 'info' and
                            "gyro yaw rate matches" in w['message']
                            for w in sess.warnings))
        self.assertTrue(first['notes'])
        for note in first['notes']:
            self.assertIs(type(note), str)
        with open(source, newline='') as fobj:
            rows = list(csv.reader(fobj))
        head = next(k for k, row in enumerate(rows)
                    if row and 'timestamp' == row[0])
        col = rows[head].index('x_rate_of_rotation')
        t0 = float(rows[head + 3][0])
        deg = 180.0 / np.pi
        for row in rows[head + 3:]:
            if row[col]:
                t = float(row[0]) - t0 - 1.0
                rate = np.interp(t, first['time'], first['roll_rate'])
                row[col] = (f"{rate * deg:.5f}"
                            if 0.0 <= t <= first['time'][-1] else "0")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'own.csv')
            with open(path, 'w', newline='') as fobj:
                csv.writer(fobj).writerows(rows)
            out = sess.run_log_replay('road_car', path, 1.0, 4.0)
        c = out['comparison']['roll_rate']
        self.assertGreater(c['correlation'], 0.99)
        self.assertAlmostEqual(c['gain'], 1.0, delta=0.02)
        self.assertAlmostEqual(c['lag'], 0.0, delta=0.06)
        self.assertTrue(out['poses'])
        # A window past the end of the log fails with a message.
        late = sess.run_log_replay('road_car', source, 50.0, 4.0)
        self.assertFalse(late['completed'])
        self.assertIn("no samples", late['message'])


@requires_engine
class SteeredReplayTC(unittest.TestCase):
    """The front wheels of a log replay follow the steering wheel angle of
    the log by the steering ratio of the vehicle."""

    AC = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir,
                      'data', 'multibody', 'ac_synthetic')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sess = _session.SuspensionSession(ENGINE)
        self.stem = self.sess.import_ac_vehicle(
            self.AC, os.path.join(tmp.name, 'synthetic.json'))
        self.sess.set_vehicle(self.stem)
        # A 1 Hz steering wheel sine of 40 deg about a sensor zero of 1
        # deg, logged + to the right; the lateral acceleration is small, so
        # the body does not roll the wheels (roll steer).
        self.log = os.path.join(tmp.name, 'steer.csv')
        with open(self.log, 'w') as fobj:
            fobj.write("timestamp,speed,lateral_acc,longitudinal_acc,"
                       "steering_angle\nunix time,m/s,G,G,deg\n"
                       ",100: gps,200: canbus,200: canbus,200: canbus\n")
            for k in range(400):
                turn = math.sin(math.pi * 0.01 * k)
                fobj.write(f"{1.7e9 + 0.01 * k:.2f},20.0,{0.02 * turn:.5f},"
                           f"0.0,{1.0 - 40.0 * turn:.4f}\n")

    @staticmethod
    def _front_wheels(pose):
        """The mean heading (rad, + left) of the front wheels."""
        from solvcon.multibody.suspension.metrics import rot
        angles = []
        for name in ('front_left', 'front_right'):
            forward = rot(pose['corners'][name]['upright'][1]) @ [1., 0., 0.]
            angles.append(math.atan2(forward[1], forward[0]))
        return 0.5 * sum(angles)

    def test_start_in_a_turn_under_braking(self):
        with open(self.log, 'w') as fobj:
            fobj.write("time (s),speed (m/s),lateral_acc (m/s^2),"
                       "longitudinal_acc (m/s^2),steering_angle (deg)\n"
                       "0,22,0,0,0\n79.9,21,0,0,0\n"
                       "80,20,-7,-3,-45\n80.1,19.7,-7,-3,-45\n"
                       "80.2,19.4,-7,-3,-45\n")
        out = self.sess.run_log_replay(self.stem, self.log, 80., .2)
        self.assertTrue(out['completed'], out['message'])
        self.assertTrue(out['steered'])
        self.assertFalse(out['clipped'])
        self.assertFalse(out['stop_reason'])
        self.assertEqual(80., out['start'])
        self.assertEqual(0., out['time'][0])
        self.assertAlmostEqual(.2, out['time'][-1])
        np.testing.assert_allclose(out['ay'], -7.)
        np.testing.assert_allclose(out['ax'], -3.)
        np.testing.assert_allclose(np.degrees(out['wheel_angle']), -3.)
        self.assertLess(out['roll0'], 0.)
        self.assertGreater(out['pitch0'], 0.)
        self.assertGreater(out['loads'][0, 0], out['loads'][0, 1])

    def test_front_wheels_turn_by_the_steering_ratio(self):
        out = self.sess.run_log_replay(self.stem, self.log, 0.0, 2.0)
        self.assertTrue(out['completed'], out['message'])
        self.assertTrue(out['steered'])
        # STEER_RATIO of the AC data.
        self.assertEqual(15.0, out['steer_ratio'])
        deg = 180.0 / math.pi
        got = np.array([self._front_wheels(p) for p in out['poses']]) * deg
        got -= got[0]
        t = np.asarray(out['pose_times'])
        # The sign is the one of a_y (+ in a left turn), the zero is gone.
        want = 40.0 / 15.0 * np.sin(math.pi * t)
        np.testing.assert_allclose(
            want, np.interp(t, out['time'], out['wheel_angle']) * deg,
            atol=0.01)
        self.assertGreater(got.max(), 2.6)
        # The wheels of the model are where the steering wheel puts them,
        # at every frame: no lag and no overshoot of the rack.
        np.testing.assert_allclose(want, got, atol=0.01)

    def test_requested_angle_follows_the_rack_between_log_samples(self):
        with open(self.log, 'w') as fobj:
            fobj.write("time (s),speed (m/s),lateral_acc (m/s^2),"
                       "longitudinal_acc (m/s^2),steering_angle (deg)\n"
                       "0,20,0,0,0\n.1,20,0,0,15\n.2,20,0,0,0\n")
        out = self.sess.run_log_replay(self.stem, self.log, 0., .2)
        self.assertTrue(out['completed'], out['message'])
        angle = np.degrees(out['wheel_angle'])
        self.assertAlmostEqual(angle[10], 1.)
        self.assertGreater(angle[5], .5)
        np.testing.assert_allclose(angle, out['rack'] / out['rack'][10],
                                   atol=1e-12)

    def test_yaw_fixture_assumption_is_reported(self):
        out = self.sess.run_log_replay(self.stem, self.log, 0.0, 0.5)
        self.assertTrue(out['completed'], out['message'])
        stiffness = out['yaw_stiffness']
        peak = float(np.max(np.abs(out['yaw_moment'])))
        self.assertEqual(stiffness, out['inputs']['yaw_stiffness'])
        notes = [note for note in out['notes'] if 'restrains yaw' in note]
        self.assertEqual(1, len(notes))
        self.assertIn(f"{stiffness:.3g} N m/rad", notes[0])
        self.assertIn(f"{peak:.3g} N m", notes[0])
        self.assertIn("fixture reaction", notes[0])
        self.assertIn("not measured", notes[0])
        messages = [w for w in self.sess.warnings
                    if notes[0] in w['message']]
        self.assertEqual(1, len(messages))
        self.assertEqual('info', messages[0]['level'])

    def test_a_vehicle_without_the_ratio_is_not_steered(self):
        sess = self.sess
        with open(self.stem) as fobj:
            data = json.load(fobj)
        del data['steer_ratio']
        with open(self.stem, 'w') as fobj:
            json.dump(data, fobj)
        out = sess.run_log_replay(self.stem, self.log, 0.0, 0.5)
        self.assertTrue(out['completed'], out['message'])
        self.assertFalse(out['steered'])
        self.assertEqual("the vehicle file has no steer_ratio",
                         out['unsteered'])
        self.assertEqual(0.0, float(np.abs(out['wheel_angle']).max()))
        self.assertEqual(0.0, float(np.abs(out['rack']).max()))
        # The tree shows the missing ratio and takes one.
        rows = dict((row[0], row) for row in sess.editable('Vehicle',
                                                           'vehicle data'))
        self.assertEqual("null", rows['steer_ratio'][3])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            sess.edit(('vehicle', 'steer_ratio'), '0')
        sess.edit(('vehicle', 'steer_ratio'), '16')
        out = sess.run_log_replay(self.stem, self.log, 0.0, 0.5)
        self.assertTrue(out['steered'])
        self.assertAlmostEqual(
            40.0 / 16.0, math.degrees(out['wheel_angle'].max()), places=2)


class EngineTC(unittest.TestCase):

    def test_a_build_without_the_engine_is_reported(self):
        import solvcon.multibody

        with mock.patch.object(solvcon.multibody, 'HAS_MULTIBODY', False):
            with self.assertRaisesRegex(_engine.EngineUnavailable,
                                        "HAS_MULTIBODY is false"):
                _engine.load()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
