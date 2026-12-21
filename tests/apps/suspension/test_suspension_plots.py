# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The plots of the app: the previous curve is the dashed one, the cursor
reads the curves where the 3D pose is, and a plot of a replay moves the
time and selects the part that plays."""

import typing
import unittest
from unittest.mock import Mock

import numpy as np

from solvcon import pilot, testing

if typing.TYPE_CHECKING or pilot.enable:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from solvcon.apps.suspension import (
        _channelplot, _channels, _comparison, _plots)


def _zoom(plot, pos):
    QApplication.sendEvent(plot, QWheelEvent(
        pos, QPointF(plot.mapToGlobal(pos.toPoint())), QPoint(),
        QPoint(0, 360), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))


@testing.requires_pilot
class ChannelPlotTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def test_rate_color_follows_quantity_and_lift_follows_replay(self):
        panel = _channelplot.ChannelPlot(['pitch_rate', 'roll_rate'])
        self.addCleanup(panel.deleteLater)
        time = [0., 1.]
        out = {'time': time, 'log_time': time, 'roll_rate': time,
               'pitch_rate': time, 'measured': {'roll_rate': time},
               'lift_time': 0.0}
        panel.show_channels(_channels.replay_channels(out))
        plot = panel.plot
        roll = plot._series_color(plot.model.series(1))
        self.assertNotEqual(roll, plot._series_color(plot.model.series(0)))
        panel.set_keys(['roll_rate', 'roll_rate_log'])
        self.assertEqual(roll, plot._series_color(plot.model.series(0)))
        self.assertEqual(roll, plot._series_color(plot.model.series(1)))
        self.assertTrue(plot.dashed(plot.labels()[1]))
        self.assertEqual(0.0, plot.lift_time)
        panel.grab()
        self.assertGreater(panel.legend.y(), plot.geometry().bottom())
        panel.show_channels({})
        self.assertIsNone(plot.lift_time)

    def test_missing_gyro_rates_can_be_unchecked_to_pick_speed(self):
        title, rates = _channels.DEFAULT_PLOTS[0]
        panel = _channelplot.ChannelPlot(rates, title)
        self.addCleanup(panel.deleteLater)
        time = np.array([0.0, 1.0], dtype='float64')
        replay = dict(time=time, log_time=time, roll_rate=time,
                      pitch_rate=time, logged=dict(speed=time),
                      measured=dict(roll_rate=time, pitch_rate=time))
        panel.show_channels(_channels.replay_channels(replay))
        del replay['measured']
        panel.show_channels(_channels.replay_channels(replay))
        self.assertEqual(panel.keys(), list(rates))
        self.assertFalse(panel.boxes['speed_log'].isEnabled())

        for key in rates:
            panel.boxes[key].click()
        self.assertEqual(panel.keys(), [])
        self.assertFalse(panel.boxes['roll_rate_log'].isEnabled())
        panel.boxes['speed_log'].click()
        self.assertEqual(panel.keys(), ['speed_log'])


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
class ReplayPlotTC(unittest.TestCase):
    """A plot over the time of a replay: a press or a drag moves the time,
    a drag with Shift selects the part that plays."""

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def _plot(self):
        plot = _plots.ReplayPlot("Rates", "Time [s]", "deg/s")
        self.addCleanup(plot.deleteLater)
        plot.resize(400, 240)
        plot.set_curves([("roll rate", [0.0, 5.0, 10.0], [0.0, 1.0, 0.0],
                          _plots.CURRENT_COLOR, False)])
        plot.selection_enabled = True
        plot.grab()
        return plot

    def _drag(self, plot, start, end, modifier=None):
        """Press at the time ``start``, move to ``end``, and release."""
        if modifier is None:
            modifier = Qt.KeyboardModifier.NoModifier
        rect = plot._lineplot_rect()
        mapper = plot._mapper(rect)
        low = plot.limits().ymin

        def at(time):
            return QPoint(int(round(mapper(time, low).x())),
                          rect.center().y())

        QTest.mousePress(plot, Qt.LeftButton, modifier, at(start))
        QTest.mouseMove(plot, at(end))
        QTest.mouseRelease(plot, Qt.LeftButton, modifier, at(end))

    def test_a_press_and_a_drag_move_the_time(self):
        plot = self._plot()
        seeked, selected = [], []
        plot.seeked.connect(seeked.append)
        plot.selected.connect(lambda a, b: selected.append((a, b)))
        self._drag(plot, 2.0, 6.0)
        self.assertGreaterEqual(len(seeked), 2)
        self.assertAlmostEqual(2.0, seeked[0], delta=0.1)
        self.assertAlmostEqual(6.0, seeked[-1], delta=0.1)
        self.assertEqual([], selected)
        self.assertIsNone(plot.interval)

    def test_a_drag_with_shift_selects_the_part_that_plays(self):
        plot = self._plot()
        seeked, selected = [], []
        plot.seeked.connect(seeked.append)
        plot.selected.connect(lambda a, b: selected.append((a, b)))
        # From right to left: the part comes out in order.
        self._drag(plot, 7.0, 3.0, Qt.ShiftModifier)
        self.assertEqual([], seeked)
        self.assertEqual(1, len(selected))
        self.assertAlmostEqual(3.0, selected[0][0], delta=0.1)
        self.assertAlmostEqual(7.0, selected[0][1], delta=0.1)

    def test_a_plot_without_a_replay_moves_nothing(self):
        plot = self._plot()
        plot.selection_enabled = False
        seeked = []
        plot.seeked.connect(seeked.append)
        self._drag(plot, 2.0, 6.0)
        self.assertEqual([], seeked)

    def test_the_cursor_moves_over_a_kept_picture(self):
        # The curves are drawn once and kept: the cursor of each replay
        # frame does not draw them again.
        plot = self._plot()
        picture = plot._picture
        self.assertIsNotNone(picture)
        plot.set_cursor(4.0)
        plot.grab()
        self.assertIs(picture, plot._picture)
        plot.set_curves([("roll rate", [0.0, 10.0], [0.0, 2.0],
                          _plots.CURRENT_COLOR, False)])
        plot.grab()
        self.assertIsNot(picture, plot._picture)

    def test_plots_that_share_the_time_zoom_and_pan_together(self):
        # Two plots of one replay with the wheel over one of them showed
        # different parts of the time.
        rate, angle = self._plot(), self._plot()
        angle.set_curves([("roll", [0.0, 5.0, 10.0], [0.0, 30.0, 0.0],
                           _plots.CURRENT_COLOR, False)])
        for plot in (rate, angle):
            plot.share_time((rate, angle))

        def span(plot):
            limits = plot.limits()
            return (limits.xmin, limits.xmax)

        def ordinates(plot):
            limits = plot.limits()
            return (limits.ymin, limits.ymax)

        whole = span(rate)
        self.assertEqual(whole, span(angle))
        ordinate = ordinates(angle)
        # The wheel under the curves, on the time axis: the time only.
        rect = rate._lineplot_rect()
        pos = QPointF(rect.center().x(), rect.bottom() + 10)
        _zoom(rate, pos)
        self.assertLess(span(rate)[1] - span(rate)[0], whole[1] - whole[0])
        self.assertEqual(span(rate), span(angle))
        self.assertEqual(ordinate, ordinates(angle))
        # A pan of the other plot moves the first one too.
        self._drag(angle, 5.0, 4.0, Qt.ControlModifier)
        self.assertNotEqual(whole, span(angle))
        self.assertEqual(span(angle), span(rate))
        # A double click shows all of it again, in both.
        QTest.mouseDClick(rate, Qt.LeftButton, Qt.NoModifier,
                          rect.center())
        self.assertEqual(whole, span(rate))
        self.assertEqual(whole, span(angle))


@testing.requires_pilot
class OverlayTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def test_equal_axes_survive_zoom_pan_and_resize(self):
        plot = _comparison._Overlay()
        self.addCleanup(plot.deleteLater)
        plot.equal_axes = True
        plot.resize(500, 300)
        x = np.array([-3.0, 0.0, 7.0], dtype='float64')
        y = np.array([-2.0, 4.0, 1.0], dtype='float64')
        plot.set_curves([("trace", x, y, _plots.CURRENT_COLOR, False)])
        plot.grab()

        def scale():
            limits, rect = plot.limits(), plot._lineplot_rect()
            dx = (limits.xmax - limits.xmin) / rect.width()
            dy = (limits.ymax - limits.ymin) / rect.height()
            self.assertAlmostEqual(dx, dy)
            return dx

        initial = scale()
        rect = plot._lineplot_rect()
        pos = QPointF(rect.left() + rect.width() * 0.3,
                      rect.top() + rect.height() * 0.4)
        anchor = plot._to_data(pos)
        _zoom(plot, pos)
        self.assertLess(scale(), initial)
        np.testing.assert_allclose(anchor, plot._to_data(pos))

        start = pos.toPoint()
        end = start + QPoint(30, 20)
        before = plot._to_data(QPointF(start))
        QTest.mousePress(plot, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(plot, end)
        QTest.mouseRelease(plot, Qt.MouseButton.LeftButton, pos=end)
        np.testing.assert_allclose(before, plot._to_data(QPointF(end)))
        zoomed = scale()

        plot.resize(300, 500)
        plot.refresh()
        plot.grab()
        scale()
        plot.resize(500, 300)
        plot.grab()
        self.assertAlmostEqual(zoomed, scale())
        QTest.mouseDClick(plot, Qt.MouseButton.LeftButton,
                          pos=plot._lineplot_rect().center())
        scale()
        limits = plot.limits()
        self.assertLessEqual(limits.xmin, x.min())
        self.assertGreaterEqual(limits.xmax, x.max())
        self.assertLessEqual(limits.ymin, y.min())
        self.assertGreaterEqual(limits.ymax, y.max())


@testing.requires_pilot
class ScreenPointsTC(unittest.TestCase):
    """The samples of a curve on the screen: where the mapper of the plot
    puts them, and a long series cut to what its pixel columns show."""

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def _plot(self, xs, ys):
        plot = _plots.KCPlot("Roll", "Time [s]", "deg")
        self.addCleanup(plot.deleteLater)
        plot.resize(400, 240)
        plot.set_curves([("roll", xs, ys, _plots.CURRENT_COLOR, False)])
        plot.grab()
        return plot

    def test_the_points_are_where_the_mapper_puts_them(self):
        xs = np.linspace(0.0, 10.0, 50)
        ys = np.sin(xs)
        plot = self._plot(xs, ys)
        rect = plot._lineplot_rect()
        mapper = plot._mapper(rect)
        across, down, _ = plot._screen_points("roll", rect)
        self.assertEqual(50, len(across))
        for at in (0, 17, 49):
            point = mapper(xs[at], ys[at])
            self.assertAlmostEqual(point.x(), across[at], places=6)
            self.assertAlmostEqual(point.y(), down[at], places=6)
        # A sample that is not a number is left out.
        ys[5] = np.nan
        plot.set_curves([("roll", xs, ys, _plots.CURRENT_COLOR, False)])
        self.assertEqual(49, len(plot._screen_points("roll", rect)[0]))

    def test_missing_samples_break_the_line(self):
        for count in (11, 40001):
            with self.subTest(count=count):
                xs = np.linspace(0.0, 10.0, count, dtype='float64')
                ys = np.sin(xs)
                ys[count // 2] = np.nan
                plot = self._plot(xs, ys)
                rect = plot._lineplot_rect()
                mapper = plot._mapper(rect)
                painter = Mock()
                plot._draw_series(painter, rect, mapper)
                lines = painter.drawPolyline.call_args_list
                self.assertEqual(2, len(lines))
                gap = mapper(5.0, 0.0).x()
                self.assertLess(lines[0].args[0].last().x(), gap)
                self.assertGreater(lines[1].args[0].first().x(), gap)

    def test_isolated_samples_in_a_long_trace_are_drawn_as_dots(self):
        xs = np.linspace(0.0, 10.0, 20001, dtype='float64')
        ys = np.full(xs.shape, np.nan, dtype='float64')
        ys[::5] = np.sin(xs[::5])
        plot = self._plot(xs, ys)
        rect = plot._lineplot_rect()
        mapper = plot._mapper(rect)
        painter = Mock()
        plot._draw_series(painter, rect, mapper)
        dots = [call.args[0] for call in painter.drawEllipse.call_args_list]
        self.assertEqual(len(xs[::5]), len(dots))
        self.assertFalse(painter.drawPolyline.called)
        for dot, x, y in zip(dots, xs[::5], ys[::5]):
            expected = mapper(x, y)
            self.assertAlmostEqual(expected.x(), dot.x())
            self.assertAlmostEqual(expected.y(), dot.y())

    def test_dense_line_keeps_an_isolated_sample_and_its_gaps(self):
        xs = np.linspace(0.0, 10.0, 40001, dtype='float64')
        ys = np.sin(xs)
        middle = len(xs) // 2
        ys[middle - 1] = ys[middle + 1] = np.nan
        plot = self._plot(xs, ys)
        rect = plot._lineplot_rect()
        mapper = plot._mapper(rect)
        painter = Mock()
        plot._draw_series(painter, rect, mapper)
        point = mapper(xs[middle], ys[middle])
        dots = [call.args[0] for call in painter.drawEllipse.call_args_list]
        self.assertEqual(1, len(dots))
        self.assertAlmostEqual(point.x(), dots[0].x())
        self.assertAlmostEqual(point.y(), dots[0].y())
        lines = [call.args[0] for call in painter.drawPolyline.call_args_list]
        self.assertTrue(any(line.last().x() < point.x() for line in lines))
        self.assertTrue(any(line.first().x() > point.x() for line in lines))
        for line in lines:
            self.assertTrue(line.last().x() < point.x()
                            or line.first().x() > point.x())

    def test_nearest_sparse_sample_near_cursor_but_not_in_gap(self):
        xs = np.arange(101, dtype='float64')
        ys = np.full(xs.shape, np.nan, dtype='float64')
        ys[::5] = xs[::5] * 2.0
        plot = self._plot(xs, ys)
        rect = plot._lineplot_rect()
        limits = plot.limits()
        quarter_pixel = (limits.xmax - limits.xmin) / rect.width() * 0.25
        for offset in (-quarter_pixel, quarter_pixel):
            plot.set_cursor(xs[50] + offset)
            self.assertEqual(ys[50], plot.nearest_sample("roll"))
        plot.set_cursor(xs[52])
        self.assertIsNone(plot.nearest_sample("roll"))

    def test_a_long_series_keeps_the_extent_of_each_column(self):
        # 100 samples for each pixel column, with one spike.
        xs = np.linspace(0.0, 10.0, 40000)
        ys = np.sin(xs)
        ys[12345] = 7.0
        plot = self._plot(xs, ys)
        rect = plot._lineplot_rect()
        across, down, _ = plot._screen_points("roll", rect)
        self.assertLessEqual(len(across), 4 * rect.width())
        self.assertGreater(len(across), rect.width())
        # The spike is drawn, at its place.
        spike = plot._mapper(rect)(xs[12345], 7.0)
        at = int(np.argmin(down))
        self.assertAlmostEqual(spike.y(), down[at], places=6)
        self.assertAlmostEqual(spike.x(), across[at], delta=1.0)
        self.assertTrue(np.all(np.diff(across) >= 0.0))

    def test_dense_markers_keep_the_time_of_a_single_gear_change(self):
        time = np.arange(10000, dtype='float64') * .001
        gear = np.full_like(time, 3., dtype='float64')
        gear[1234] = 4.
        plot = self._plot(time, gear)
        plot.set_markers(["roll"])
        rect = plot._lineplot_rect()
        across, down, _ = plot._screen_points("roll", rect)
        point = plot._mapper(rect)(time[1234], 4.)
        self.assertAlmostEqual(point.x(), across[down.argmin()])
        self.assertAlmostEqual(point.y(), down.min())

    def test_a_zoom_draws_the_part_in_sight(self):
        xs = np.linspace(0.0, 10.0, 1001)
        plot = self._plot(xs, np.sin(xs))
        rect = plot._lineplot_rect()
        limits = plot.model.view_limits()
        plot.model.set_view_limits(pilot.PlotLimits2d(
            4.0, 5.0, limits.ymin, limits.ymax))
        plot.refresh()
        across, _, _ = plot._screen_points("roll", rect)
        # The 101 samples in sight and one to each side.
        self.assertTrue(101 <= len(across) <= 104)
        self.assertLess(across[0], rect.left() + 1)
        self.assertGreater(across[-1], rect.right() - 1)


@testing.requires_pilot
class GripCirclePlotTC(unittest.TestCase):
    """The grip circle of a replay: the accelerations of the car seen
    from above, round, with the dot of the time shown."""

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def _plot(self):
        plot = _plots.GripCirclePlot()
        self.addCleanup(plot.deleteLater)
        plot.resize(500, 300)
        # Braking at 1 g, then a left turn at 0.6 g, then driving on at
        # 0.3 g.
        plot.set_trace([0.0, 1.0, 2.0], [-1.0, 0.0, 0.3], [0.0, 0.6, 0.0])
        plot.grab()
        return plot

    def test_the_trace_is_the_car_seen_from_above(self):
        plot = self._plot()
        right, forward = plot.data(plot.TRACE)
        # A left turn is to the left: the lateral axis is to the right.
        self.assertEqual([0.0, -0.6, 0.0], right)
        self.assertEqual([-1.0, 0.0, 0.3], forward)
        self.assertAlmostEqual(1.0, plot.largest)
        for radius in (0.5, 1.0, 1.5):
            x, y = plot.data(f"{radius:g} g")
            np.testing.assert_allclose(radius, np.hypot(x, y))

    def test_recent_second_interpolates_both_ends(self):
        plot = self._plot()
        plot.set_time(1.5)
        np.testing.assert_allclose(
            [(-0.3, -0.5), (-0.6, 0.0), (-0.3, 0.15)],
            plot.recent_trace())
        plot.grab()

    def test_a_g_is_as_long_on_both_axes(self):
        plot = self._plot()
        for size in ((500, 300), (260, 420)):
            plot.resize(*size)
            plot.grab()
            limits = plot.limits()
            rect = plot._lineplot_rect()
            self.assertAlmostEqual(
                (limits.xmax - limits.xmin) / rect.width(),
                (limits.ymax - limits.ymin) / rect.height())
            # All of the circle is in sight, about the middle.
            self.assertGreater(min(limits.xmax, limits.ymax), 1.5)
            self.assertAlmostEqual(0.0, limits.xmin + limits.xmax)
            self.assertAlmostEqual(0.0, limits.ymin + limits.ymax)

    def test_zoom_from_the_axis_keeps_the_rings_round(self):
        plot = self._plot()
        rect = plot._lineplot_rect()
        pos = QPointF(rect.center().x(), rect.bottom() + 10)
        anchor = plot._to_data(pos)
        width = plot.limits().xmax - plot.limits().xmin
        _zoom(plot, pos)
        limits = plot.limits()
        self.assertLess(limits.xmax - limits.xmin, width)
        self.assertAlmostEqual((limits.xmax - limits.xmin) / rect.width(),
                               (limits.ymax - limits.ymin) / rect.height())
        np.testing.assert_allclose(anchor, plot._to_data(pos))

    def test_the_dot_is_at_the_time_shown(self):
        plot = self._plot()
        self.assertIsNone(plot.point())
        plot.set_time(0.5)
        np.testing.assert_allclose((-0.3, -0.5), plot.point())
        plot.set_time(5.0)
        self.assertIsNone(plot.point())
        plot.set_trace(None, None, None)
        self.assertEqual([], plot.labels())
        self.assertIsNone(plot.point())


@testing.requires_pilot
class LegendTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pilot.RManager.instance.setUp()

    def test_the_names_of_many_curves_stay_inside_a_low_plot(self):
        # Five names in one column were higher than a low plot and ran
        # out of its frame.
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QPainter, QPixmap
        plot = _plots.KCPlot("Motion", "Time [s]", "deg")
        self.addCleanup(plot.deleteLater)
        plot.set_curves([(f"curve {k}", [0.0, 1.0], [0.0, float(k)],
                          _plots.CURRENT_COLOR, False) for k in range(5)])
        rect = QRect(60, 22, 500, 40)
        boxes = []

        class Painter(QPainter):
            def fillRect(self, box, color):
                boxes.append(QRect(box))
                super().fillRect(box, color)

        picture = QPixmap(600, 100)
        painter = Painter(picture)
        plot._draw_legend(painter, rect)
        painter.end()
        self.assertGreater(len(boxes), 1)
        for box in boxes:
            self.assertTrue(rect.contains(box))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
