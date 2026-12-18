# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The results the app keeps: an input change marks a result as the result
of other inputs and never drops it, the value it was computed with takes
the mark away, and a new run replaces it."""

import unittest

from solvcon.apps.suspension import _results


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

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
