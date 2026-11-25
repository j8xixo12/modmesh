# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The plots of the app: the previous curve is the dashed one, the cursor
reads the curves where the 3D pose is, and the map of a log path marks the
replayed part and the place of the 3D frame."""

import unittest

from solvcon import testing

try:
    from solvcon import pilot
    if pilot.enable:
        from solvcon.apps.suspension import _plots
except ImportError:
    pilot = None


@testing.requires_pilot
class KCPlotTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def _plot(self):
        plot = _plots.KCPlot("Camber", "Wheel travel [mm]", "Camber [deg]")
        self.addCleanup(plot.deleteLater)
        plot.set_curves([
            ("previous", [-10.0, 0.0, 10.0], [1.0, 0.0, -1.0],
             _plots.PREVIOUS_COLOR, True),
            ("current", [-10.0, 0.0, 10.0], [0.5, -0.5, -1.5],
             _plots.CURRENT_COLOR, False)])
        return plot

    def test_only_the_previous_curve_is_dashed(self):
        plot = self._plot()
        self.assertEqual(["previous", "current"], plot.labels())
        self.assertTrue(plot.dashed("previous"))
        self.assertFalse(plot.dashed("current"))
        self.assertEqual(([-10.0, 0.0, 10.0], [0.5, -0.5, -1.5]),
                         plot.data("current"))

    def test_new_curves_replace_the_old(self):
        # A sweep over another variable must not leave the curves of the
        # last one behind.
        plot = self._plot()
        plot.set_curves([("current", [0.0, 1.0], [2.0, 3.0],
                          _plots.CURRENT_COLOR, False)])
        self.assertEqual(["current"], plot.labels())
        self.assertFalse(plot.dashed("previous"))

    def test_cursor_reads_each_curve(self):
        plot = self._plot()
        self.assertIsNone(plot.marker("current"))
        plot.set_cursor(5.0)
        self.assertAlmostEqual(-0.5, plot.marker("previous"))
        self.assertAlmostEqual(-1.0, plot.marker("current"))
        plot.set_cursor(50.0)
        self.assertIsNone(plot.marker("current"))
        # Painting with the cursor outside the curves draws no marker and
        # does not fail.
        plot.resize(320, 200)
        plot.grab()


@testing.requires_pilot
class TrackPlotTC(unittest.TestCase):
    """The map of a log path: the replayed part and the place marker are
    read from the path by time, and the map has one scale and north up."""

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def _plot(self):
        plot = _plots.TrackPlot()
        self.addCleanup(plot.deleteLater)
        plot.resize(400, 300)
        # An L: 200 m to the east in 20 s, then 100 m to the north in 10 s.
        plot.set_track({'time': [0.0, 20.0, 30.0], 'x': [0.0, 200.0, 200.0],
                        'y': [0.0, 0.0, 100.0]})
        return plot

    def test_replayed_part_and_place_marker(self):
        plot = self._plot()
        self.assertEqual(0, len(plot.window_points()[0]))
        self.assertIsNone(plot.cursor_point())
        plot.set_window((10.0, 25.0))
        xs, ys = plot.window_points()
        self.assertEqual([200.0], list(xs))
        self.assertEqual([0.0], list(ys))
        plot.set_cursor(10.0)
        self.assertEqual((100.0, 0.0), plot.cursor_point())
        plot.set_cursor(25.0)
        self.assertEqual((200.0, 50.0), plot.cursor_point())
        # A time off the path has no place.
        plot.set_cursor(31.0)
        self.assertIsNone(plot.cursor_point())
        # Another path: the marks of the last one go.
        plot.set_track({'time': [0.0, 1.0], 'x': [0.0, 1.0],
                        'y': [0.0, 1.0]})
        self.assertIsNone(plot.window)
        self.assertIsNone(plot.cursor)
        plot.set_track(None, "no path")
        self.assertIsNone(plot.track())
        self.assertIsNone(plot.cursor_point())

    def test_map_has_one_scale_and_north_up(self):
        plot = self._plot()
        to_screen = plot._mapper()
        origin, east, north = (to_screen(0.0, 0.0), to_screen(100.0, 0.0),
                               to_screen(0.0, 100.0))
        self.assertGreater(east.x(), origin.x())
        self.assertEqual(east.y(), origin.y())
        self.assertLess(north.y(), origin.y())
        self.assertEqual(north.x(), origin.x())
        self.assertAlmostEqual(east.x() - origin.x(),
                               origin.y() - north.y(), places=9)
        # The path fills the widget inside the margin, and is centered.
        left, right = to_screen(0.0, 0.0), to_screen(200.0, 100.0)
        self.assertAlmostEqual(plot.MARGIN, left.x(), places=6)
        self.assertAlmostEqual(400 - plot.MARGIN, right.x(), places=6)
        self.assertAlmostEqual(300.0, left.y() + right.y(), places=6)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
