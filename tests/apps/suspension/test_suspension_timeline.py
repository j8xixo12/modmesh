# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The timeline of the 3D frames: the playback follows the clock, not the
count of the frames drawn, and stays in the part that plays."""

import unittest

import numpy as np

from solvcon.apps.suspension import _timeline


class TimelineTC(unittest.TestCase):

    def test_an_empty_timeline_shows_nothing(self):
        line = _timeline.Timeline()
        self.assertEqual(0, line.count)
        self.assertEqual(0, line.index)
        self.assertEqual(0, line.advance(1.0))
        self.assertEqual(0, line.seek_index(3))
        self.assertEqual((0.0, 0.0), line.interval())

    def test_nearest_frame_of_uneven_times(self):
        line = _timeline.Timeline([0.0, 0.1, 0.5, 2.0])
        self.assertEqual(0, line.nearest(-1.0))
        self.assertEqual(1, line.nearest(0.29))
        self.assertEqual(2, line.nearest(0.31))
        self.assertEqual(2, line.nearest(1.2))
        self.assertEqual(3, line.nearest(1.3))
        self.assertEqual(3, line.nearest(9.0))

    def test_playback_follows_the_clock(self):
        # 10 s at 100 frames a second.
        line = _timeline.Timeline(np.arange(1001) * 0.01)
        # A display that draws every 16 ms and one that takes 250 ms a
        # frame are at the same time after one second.
        for step in (0.016, 0.25):
            line.seek(0.0)
            clock = 0.0
            while clock < 1.0 - 1e-9:
                line.advance(step)
                clock += step
            self.assertAlmostEqual(clock, line.time, places=9)
            self.assertEqual(line.nearest(clock), line.index)
        # The slow display skipped frames instead of slowing the motion.
        line.seek(0.0)
        self.assertEqual(25, line.advance(0.25))

    def test_rate_scales_the_clock(self):
        line = _timeline.Timeline(np.arange(101) * 0.1)
        line.rate = 0.25
        line.advance(2.0)
        self.assertAlmostEqual(0.5, line.time)
        line.rate = 4.0
        line.advance(1.0)
        self.assertAlmostEqual(4.5, line.time)

    def test_playback_starts_again_at_the_end(self):
        line = _timeline.Timeline(np.arange(11) * 0.1)
        self.assertEqual(10, line.seek_index(10))
        # At the end: the next tick is the start.
        self.assertEqual(0, line.advance(1e-6))
        line.seek(0.9)
        line.advance(0.3)
        self.assertAlmostEqual(0.2, line.time)

    def test_a_part_plays_alone(self):
        line = _timeline.Timeline(np.arange(11) * 0.1)
        self.assertTrue(line.whole())
        line.seek_index(9)
        line.set_interval(0.2, 0.6)
        self.assertFalse(line.whole())
        self.assertEqual((2, 6), (line.first, line.last))
        np.testing.assert_allclose((0.2, 0.6), line.interval())
        # The time shown moved into the part, and stays there.
        self.assertEqual(6, line.index)
        self.assertEqual(2, line.seek_index(0))
        self.assertEqual(6, line.seek(5.0))
        self.assertEqual(2, line.advance(1e-6))
        line.advance(0.5)
        self.assertAlmostEqual(0.3, line.time, places=5)
        # The ends in any order; a part of one frame is all of it.
        line.set_interval(0.6, 0.2)
        self.assertEqual((2, 6), (line.first, line.last))
        line.set_interval(0.31, 0.32)
        self.assertTrue(line.whole())
        line.set_interval(0.2, 0.6)
        line.clear_interval()
        self.assertTrue(line.whole())

    def test_new_times_start_from_the_first_frame(self):
        line = _timeline.Timeline(np.arange(11) * 0.1)
        line.set_interval(0.2, 0.6)
        line.set_times(_timeline.Timeline.untimed(4))
        self.assertTrue(line.whole())
        self.assertEqual(0, line.index)
        np.testing.assert_allclose(
            np.arange(4) * _timeline.FRAME_STEP, line.times)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
