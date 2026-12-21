# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The results the app keeps: an input change marks a result as the result
of other inputs and never drops it, the value it was computed with takes
the mark away, and a new run replaces it."""

import copy
import pathlib
import tempfile
import unittest

import numpy as np

from solvcon.apps.suspension import _results, _session


class ResultStoreTC(unittest.TestCase):

    def test_the_last_result_of_each_vehicle_stays(self):
        store = _results.ResultStore()
        self.assertIsNone(store.get('car'))
        first, other = object(), object()
        store.put('car', first)
        store.put('truck', other)
        self.assertIs(first, store.get('car'))
        self.assertIs(other, store.get('truck'))
        # A new run replaces the result.
        again = object()
        store.put('car', again)
        self.assertIs(again, store.get('car'))

    def test_a_change_marks_the_result_and_keeps_it(self):
        store = _results.ResultStore()
        out = object()
        store.put('car', out)
        self.assertFalse(store.stale('car'))
        store.change('car', 'log_start', "replay start", "0.0 s", "5.0 s")
        self.assertIs(out, store.get('car'))
        self.assertTrue(store.stale('car'))
        self.assertEqual("replay start 0.0 s -> 5.0 s",
                         store.describe('car'))
        # A second change of the input: the mark keeps the value of the
        # result.
        store.change('car', 'log_start', "replay start", "5.0 s", "9.0 s")
        self.assertEqual("replay start 0.0 s -> 9.0 s",
                         store.describe('car'))
        # The value of the result again: no mark.
        store.change('car', 'log_start', "replay start", "9.0 s", "0.0 s")
        self.assertFalse(store.stale('car'))
        self.assertEqual("", store.describe('car'))

    def test_a_change_marks_only_the_vehicle_it_names(self):
        store = _results.ResultStore()
        store.put('car', object())
        store.put('truck', object())
        store.change('car', 'log_start', "replay start", "0.0 s", "5.0 s")
        self.assertTrue(store.stale('car'))
        self.assertFalse(store.stale('truck'))
        # A vehicle without a result takes no mark: a later result of it
        # is computed with the inputs of then.
        store.change('bus', 'log_start', "replay start", "0.0 s", "5.0 s")
        self.assertFalse(store.stale('bus'))
        store.put('bus', object())
        self.assertFalse(store.stale('bus'))

    def test_a_new_run_takes_the_marks_away(self):
        store = _results.ResultStore()
        store.put('car', object())
        store.change('car', 'log_start', "replay start", "0.0 s", "5.0 s")
        store.put('car', object())
        self.assertFalse(store.stale('car'))

    def test_compare_marks_every_input_that_differs(self):
        store = _results.ResultStore()
        store.put('car', object())
        before = {'bias': ("brake bias", "65 % front"),
                  'log_start': ("replay start", "0.0 s"),
                  'setup/front/spring_rate': ("front spring rate",
                                              "60 N/mm")}
        now = dict(before, bias=("brake bias", "70 % front"))
        store.compare('car', before, now)
        self.assertEqual("brake bias 65 % front -> 70 % front",
                         store.describe('car'))
        # A field that is gone or new counts as a change.
        later = dict(now)
        del later['setup/front/spring_rate']
        later['setup/rear/arb_rate'] = ("rear anti-roll bar", "20 N m/deg")
        store.compare('car', now, later)
        self.assertIn("front spring rate 60 N/mm -> none",
                      store.describe('car'))
        self.assertIn("rear anti-roll bar none -> 20 N m/deg",
                      store.describe('car'))


class ResultSnapshotTC(unittest.TestCase):

    @staticmethod
    def replay():
        time = np.array([0., 1.], dtype='float64')
        ax = np.array([1., 2.], dtype='float64')
        ay = np.array([3., 4.], dtype='float64')
        return {'completed': True, 'path': '/log.csv', 'start': 0.,
                'time': time.copy(), 'ax': ax.copy(), 'ay': ay.copy(),
                'replay_input': {'time': time, 'ax': ax, 'ay': ay,
                                 'speed': 20.}}

    def setUp(self):
        self.store = _results.ResultStore()
        self.inputs = {'setups': {'front': [1]}, 'model': 'car',
                       'options': {'bias': 0.6}}

    def put_pin(self, slot, out=None, stem='car'):
        out = self.replay() if out is None else out
        self.store.put(stem, out, self.inputs)
        self.store.pin(stem, slot)

    def pinned_a(self):
        saved = self.store.snapshot('car', 'A')
        if saved is None:
            self.fail("the retained run in A was lost")
        return saved

    def test_originals_and_snapshots_are_independent(self):
        out = self.replay()
        self.store.put('car', out, self.inputs)
        out['ax'][0] = 9.
        self.inputs['setups']['front'][0] = 9
        self.store.pin('car', 'A')
        snap = self.pinned_a()
        self.assertEqual(snap['out']['ax'][0], 1.)
        self.assertEqual(snap['inputs']['setups']['front'], [1])
        snap['out']['ax'][0] = 8.
        self.assertEqual(self.pinned_a()['out']['ax'][0], 1.)
        self.store.put('car', self.replay(), self.inputs)
        self.assertEqual(self.pinned_a()['inputs']['setups']['front'], [1])
        self.assertIsNone(self.store.snapshot('truck', 'A'))

    def test_pair_separation_and_repin(self):
        self.put_pin('A')
        self.put_pin('B')
        a, b = self.store.pair('car')
        a['out']['ax'][0] = 8.
        self.assertEqual(b['out']['ax'][0], 1.)
        self.put_pin('A', stem='truck')
        with self.assertRaisesRegex(ValueError, 'both A and B'):
            self.store.pair('truck')
        self.inputs['model'] = 'new'
        self.put_pin('A')
        self.assertEqual(self.store.pair('car')[0]['inputs']['model'], 'new')
        self.assertEqual(self.store.pair('car')[1]['inputs']['model'], 'car')

    def test_reject_incomplete_and_mismatched_runs(self):
        self.put_pin('A')
        variants = []
        for key, value in (('path', '/other'), ('start', 0.00001),
                           ('time', np.array([0., 1.00001], dtype='float64')),
                           ('ax', np.array([1., 2.00001], dtype='float64')),
                           ('ay', np.array([3., np.nan], dtype='float64'))):
            out = self.replay()
            out[key] = value
            variants.append(out)
        for key, value in (('time', np.array([0., 1.00001], dtype='float64')),
                           ('ax', np.array([1., 2.00001], dtype='float64')),
                           ('ay', np.array([3., np.inf], dtype='float64')),
                           ('speed', 20.00001),
                           ('speed_samples', np.array([19., 21.],
                                                      dtype='float64')),
                           ('steering_wheel',
                            np.array([0., 0.], dtype='float64'))):
            out = self.replay()
            out['replay_input'][key] = value
            variants.append(out)
        out = self.replay()
        del out['replay_input']['ax']
        variants.append(out)
        for out in variants:
            with self.subTest(out=out), self.assertRaises(ValueError):
                self.put_pin('B', out)
                self.store.pair('car')

    def test_invalid_samples_cannot_overwrite_a_good_slot(self):
        self.put_pin('A')
        out = self.replay()
        out['replay_input']['time'][1] = 0.
        self.store.put('car', out, self.inputs)
        self.assertFalse(self.store.can_pin('car'))
        with self.assertRaisesRegex(ValueError, 'increase'):
            self.store.pin('car', 'A')
        self.put_pin('B')
        a, b = self.store.pair('car')
        self.assertEqual(1., a['out']['replay_input']['time'][1])
        self.assertEqual(1., b['out']['replay_input']['time'][1])

    def test_embedded_inputs_must_match_explicit_inputs(self):
        self.inputs.update(tire_factor=1., sources={'speed': 'gps'},
                           window=(0., 1.))
        self.put_pin('A')
        self.put_pin('B')
        for key, value in (('tire_factor', 0.8),
                           ('sources', {'speed': 'wheel'})):
            with self.subTest(key=key):
                embedded = copy.deepcopy(self.inputs)
                embedded[key] = value
                out = dict(self.replay(), inputs=embedded)
                self.store.put('car', out, self.inputs)
                self.assertIs(out, self.store.get('car'))
                self.assertFalse(self.store.can_pin('car'))
                with self.assertRaisesRegex(ValueError, 'inputs differ'):
                    self.store.pin('car', 'A')
                a, b = self.store.pair('car')
                self.assertEqual(a['inputs'], self.inputs)
                self.assertEqual(b['inputs'], self.inputs)

    def test_matching_and_single_input_sources_can_be_pinned(self):
        self.inputs.update(tire_factor=1., sources={'speed': 'gps'},
                           window=(0., 1.))
        for mode in ('matching', 'explicit', 'embedded'):
            with self.subTest(mode=mode):
                out = self.replay()
                if mode != 'explicit':
                    out['inputs'] = copy.deepcopy(self.inputs)
                if mode == 'embedded':
                    self.store.put('car', out)
                else:
                    self.store.put('car', out, self.inputs)
                self.assertTrue(self.store.can_pin('car'))
                self.store.pin('car', 'A')
                self.assertEqual(self.pinned_a()['inputs'], self.inputs)

    def test_incomplete_output_cannot_replace_a_good_slot(self):
        self.put_pin('A')
        grid = np.arange(101, dtype='float64') * .01
        for times in (grid[:10], grid[:-1], grid[1:], np.delete(grid, 50)):
            with self.subTest(times=times):
                out = self.replay()
                out['time'] = times
                out['ax'] = np.zeros(len(times), dtype='float64')
                out['ay'] = np.zeros(len(times), dtype='float64')
                self.store.put('car', out, self.inputs)
                self.assertIs(out, self.store.get('car'))
                self.assertFalse(self.store.can_pin('car'))
                with self.assertRaisesRegex(ValueError,
                                            'replay.*(coverage|times)'):
                    self.store.pin('car', 'A')
                self.assertEqual(1., self.pinned_a()['out']['time'][-1])

    def test_regular_output_allows_driver_tail_and_other_rates(self):
        for end in (.1004, .1, .1 - 1e-15):
            with self.subTest(end=end):
                out = self.replay()
                out['time'] = np.arange(11, dtype='float64') * .01
                out['ax'] = np.zeros(11, dtype='float64')
                out['ay'] = np.zeros(11, dtype='float64')
                raw = out['replay_input']
                raw['time'] = np.array([0., .037, end], dtype='float64')
                raw['ax'] = np.zeros(3, dtype='float64')
                raw['ay'] = np.zeros(3, dtype='float64')
                self.store.put('car', out, self.inputs)
                self.assertTrue(self.store.can_pin('car'))
                self.store.pin('car', 'A')

    def test_output_count_and_coverage_are_independent(self):
        out = self.replay()
        out['expected_records'] = 3
        self.store.put('car', out, self.inputs)
        self.assertFalse(self.store.can_pin('car'))
        out['expected_records'] = 2
        out['replay_input']['time'][-1] = 2.
        self.store.put('car', out, self.inputs)
        self.assertFalse(self.store.can_pin('car'))
        out['replay_input']['time'][-1] = 1.999999999
        self.store.put('car', out, self.inputs)
        self.assertTrue(self.store.can_pin('car'))

    def test_invalid_model_response_cannot_overwrite_a_good_slot(self):
        self.put_pin('A')
        for key, values in (('roll_rate', [0., np.nan]),
                            ('loads', [[0., 1., 2.], [2., 3., 4.]]),
                            ('travel', [[0., 1., 2., 3.]])):
            with self.subTest(key=key):
                out = self.replay()
                out[key] = values
                self.store.put('car', out, self.inputs)
                self.assertFalse(self.store.can_pin('car'))
                with self.assertRaisesRegex(ValueError, "model response"):
                    self.store.pin('car', 'A')
                self.assertNotIn(key, self.pinned_a()['out'])

    def test_run_metadata_must_match_even_for_identical_samples(self):
        self.put_pin('A')
        for key, value in (('window', (0., 2.)), ('sources', {'speed': 'gps'}),
                           ('gyro_axes', ('z', 'x', 'y')),
                           ('gyro_signs', (1, -1, 1)),
                           ('yaw_stiffness', 1000.)):
            with self.subTest(key=key):
                self.inputs[key] = value
                self.put_pin('B')
                with self.assertRaisesRegex(ValueError, key):
                    self.store.pair('car')
                del self.inputs[key]

    def test_yaw_stiffness_values_must_match(self):
        self.inputs['yaw_stiffness'] = 1000.
        self.put_pin('A')
        self.put_pin('B')
        self.store.pair('car')
        for value in (2000., None):
            with self.subTest(value=value):
                self.inputs['yaw_stiffness'] = value
                self.put_pin('B')
                with self.assertRaisesRegex(ValueError, 'yaw_stiffness'):
                    self.store.pair('car')
        del self.inputs['yaw_stiffness']
        self.put_pin('B')
        with self.assertRaisesRegex(ValueError, 'yaw_stiffness'):
            self.store.pair('car')

    def test_output_yaw_stiffness_must_match(self):
        self.inputs['yaw_stiffness'] = 1000.
        self.put_pin('A', dict(self.replay(), yaw_stiffness=1000.))
        self.put_pin('B', dict(self.replay(), yaw_stiffness=1000.))
        self.store.pair('car')
        self.put_pin('B', self.replay())
        with self.assertRaisesRegex(ValueError, 'yaw_stiffness'):
            self.store.pair('car')
        out = dict(self.replay(), yaw_stiffness=2000.)
        self.store.put('car', out, self.inputs)
        with self.assertRaisesRegex(ValueError, 'yaw_stiffness'):
            self.store.pin('car', 'A')

        del self.inputs['yaw_stiffness']
        for stiffness in (0., -1., np.nan, np.inf):
            with self.subTest(stiffness=stiffness):
                out = dict(self.replay(), yaw_stiffness=stiffness)
                self.store.put('car', out, self.inputs)
                with self.assertRaisesRegex(ValueError, 'invalid.*stiffness'):
                    self.store.pin('car', 'A')
        self.assertEqual(1000., self.pinned_a()['out']['yaw_stiffness'])

        self.put_pin('A', dict(self.replay(), yaw_stiffness=1000.))
        self.put_pin('B', dict(self.replay(), yaw_stiffness=2000.))
        with self.assertRaisesRegex(ValueError, 'yaw_stiffness'):
            self.store.pair('car')

    def test_invalid_yaw_moment_cannot_overwrite_a_good_slot(self):
        self.put_pin('A', dict(self.replay(), yaw_moment=[0., 1.]))
        for values in ([0.], [0., 1., 2.], [0., np.nan], [np.inf, 0.]):
            with self.subTest(values=values):
                self.store.put('car', dict(self.replay(), yaw_moment=values),
                               self.inputs)
                self.assertFalse(self.store.can_pin('car'))
                with self.assertRaisesRegex(ValueError, 'yaw_moment'):
                    self.store.pin('car', 'A')
                self.assertEqual([0., 1.],
                                 self.pinned_a()['out']['yaw_moment'])

    def test_a_new_log_at_the_same_path_is_a_different_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'drive.csv'
            path.write_text('time (s),speed (m/s)\n0,20\n1,20\n')
            out = self.replay()
            out.update(path=str(path), revision=_session.log_revision(path))
            self.put_pin('A', out)
            path.write_text('time (s),speed (m/s)\n0,20\n1,20\n2,20\n')
            self.assertTrue(self.store.stale('car'))
            self.assertIn('log file', self.store.describe('car'))
            self.assertFalse(self.store.can_pin('car'))
            with self.assertRaisesRegex(ValueError, 'log'):
                self.store.pin('car', 'B')
            self.assertIsNone(self.store.summary('car', 'B'))
            out['revision'] = _session.log_revision(path)
            self.put_pin('B', out)
            self.assertFalse(self.store.stale('car'))
        self.assertFalse(self.store.can_pin('car'))
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.store.pair('car')

    def test_saved_pair_checks_its_own_log_even_after_another_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'saved.csv'
            path.write_text('time (s),speed (m/s)\n0,20\n1,20\n')
            out = dict(self.replay(), path=str(path), heave=[0., .001],
                       revision=_session.log_revision(path))
            self.put_pin('A', out)
            self.put_pin('B', out)
            self.store.change('car', 'bias', 'brake bias', 60, 70)
            self.assertIn('heave', self.store.responses('car'))
            self.store.put('car', self.replay(), self.inputs)
            self.assertTrue(self.store.can_pin('car'))
            for change in ('replace', 'remove'):
                with self.subTest(change=change):
                    if change == 'replace':
                        path.write_text('time (s),speed (m/s)\n0,10\n')
                    else:
                        path.unlink()
                    for read in (self.store.pair, self.store.responses):
                        with self.assertRaisesRegex(ValueError, 'saved log'):
                            read('car')
                    for slot in ('A', 'B'):
                        self.assertIsNotNone(self.store.summary('car', slot))

    def test_failed_partial_or_stale_result_cannot_replace_a_slot(self):
        self.put_pin('A')
        self.assertTrue(self.store.can_pin('car'))
        latest = self.store.get('car')
        self.store.begin_replay('car')
        self.assertFalse(self.store.can_pin('car'))
        self.assertIs(latest, self.store.get('car'))
        self.put_pin('B')
        self.store.change('car', 'bias', 'brake bias', 60, 70)
        with self.assertRaisesRegex(ValueError, 'complete replay'):
            self.store.pin('car', 'A')
        for out in ({'completed': True, 'stop_reason': 'failed'},
                    dict(self.replay(), clipped=True),
                    {'completed': False}):
            self.store.put('car', out, self.inputs)
            with self.assertRaisesRegex(ValueError, 'complete replay'):
                self.store.pin('car', 'A')
        self.assertEqual('/log.csv', self.pinned_a()['out']['path'])
        with self.assertRaisesRegex(ValueError, 'complete replay'):
            self.store.pin('truck', 'A')
        with self.assertRaisesRegex(ValueError, 'slot'):
            self.store.snapshot('car', 'C')

    def test_identical_mean_speed_does_not_imply_matching_samples(self):
        for slot, speeds in [('A', [19., 21.]), ('B', [20., 20.])]:
            out = self.replay()
            out['replay_input']['speed_samples'] = speeds
            self.put_pin(slot, out)
        with self.assertRaisesRegex(ValueError, 'speed_samples'):
            self.store.responses('car')

    def test_model_response_uses_display_units_and_own_initial_pose(self):
        for slot, offset, scale in [('A', .1, 1), ('B', .2, 3)]:
            out = self.replay()
            out.update(roll0=offset, roll=[offset, offset + np.deg2rad(scale)],
                       rack=[0., .002], wheel_angle=[0., .05],
                       travel=np.full((2, 4), scale * .001, dtype='float64'),
                       loads=np.full((2, 4), scale * 1000., dtype='float64'))
            self.put_pin(slot, out)
        result = self.store.responses('car')
        for key in ('ax', 'ay', 'rack', 'wheel_angle'):
            self.assertNotIn(key, result)
        np.testing.assert_allclose(result['roll'][2].values, [0., 2.])
        for key, unit in (('travel_fr', 'mm'), ('load_rr', 'kN')):
            a, b, delta = result[key]
            self.assertEqual(delta.unit, unit)
            np.testing.assert_allclose(delta.values, [2., 2.])
            np.testing.assert_allclose(b.values - a.values, delta.values)
        result['load_rr'][0].time[:] = 0.
        result['load_rr'][1].values[:] = 0.
        a, b, _ = self.store.responses('car')['load_rr']
        self.assertEqual(1., a.time[-1])
        self.assertEqual(3., b.values[0])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
