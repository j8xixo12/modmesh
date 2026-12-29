# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The plots of the app: the previous curve is the dashed one, the cursor
reads the curves where the 3D pose is, and a plot of a replay moves the
time and selects the part that plays."""

import unittest
from unittest.mock import Mock

import numpy as np

from solvcon import testing

try:
    from solvcon import pilot
    if pilot.enable:
        from PySide6.QtCore import QPoint, QPointF, QRect, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QTabWidget
        from solvcon.apps.suspension import _channelplot, _channels, _plots
except ImportError:
    pilot = None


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

    def test_dynamic_picks_survive_an_intervening_legacy_replay(self):
        panel = _channelplot.ChannelPlot(['fx_rr'])
        self.addCleanup(panel.deleteLater)
        time = [0.0, 1.0]
        wheels = np.ones((2, 4), dtype='float64')
        legacy = _channels.replay_channels(dict(time=time, heave=time))
        dynamic = _channels.replay_channels(dict(
            time=time, heave=time, tire_fx=wheels, tire_fy=wheels,
            utilization=wheels))
        panel.show_channels(dynamic)
        self.assertTrue(panel.boxes['fx_rr'].isChecked())
        self.assertTrue(panel.boxes['fy_fr'].isEnabled())
        self.assertFalse(panel.boxes['use_rl'].isEnabled())
        self.assertEqual([], [key for key in panel.boxes
                              if key.startswith('omega_')])
        panel.boxes['fy_fr'].click()
        self.assertEqual(["long. force RR [kN]", "lat. force FR [kN]"],
                         panel.plot.labels())

        panel.show_channels(legacy)
        self.assertNotIn('fx_rr', panel.boxes)
        self.assertEqual(['fx_rr', 'fy_fr'], panel.keys())
        self.assertEqual([], panel.plot.labels())
        panel.show_channels(dynamic)
        self.assertTrue(panel.boxes['fx_rr'].isChecked())
        self.assertTrue(panel.boxes['fy_fr'].isChecked())

        panel.show_channels(legacy)
        panel.boxes['heave'].click()
        panel.show_channels(dynamic)
        self.assertEqual(['heave'], panel.keys())
        self.assertEqual(["heave [mm]"], panel.plot.labels())
        self.assertFalse(panel.boxes['fx_rr'].isEnabled())

    def test_full_dynamic_menu_fits_a_small_display_and_stays_open(self):
        panel = _channelplot.ChannelPlot([])
        self.addCleanup(panel.deleteLater)
        menu = panel.data.menu()
        self.addCleanup(menu.close)
        original_board = menu.actions()[0].defaultWidget()
        legacy_size = menu.sizeHint()
        wheels = np.ones((2, 4), dtype='float64')
        time = [0.0, 1.0]
        out = dict.fromkeys(
            ('roll', 'pitch', 'heave', 'roll_rate', 'pitch_rate', 'ax',
             'ay', 'wheel_angle', 'rack', 'vehicle_speed', 'yaw_rate',
             'steering_wheel', 'throttle', 'brake', 'clutch', 'gear', 'rpm',
             'steering_torque'), time)
        out.update(time=time, log_time=time, roll0=0.0, pitch0=0.0,
                   measured=dict(roll_rate=time, pitch_rate=time),
                   logged=dict(speed=time, yaw_rate=time,
                               steering_wheel=time))
        out.update(dict.fromkeys(
            ('travel', 'wheel_rate', 'wheel_steer', 'tire_fx', 'tire_fy',
             'aligning', 'utilization', 'slip_x', 'slip_y', 'slip_vx',
             'slip_vy', 'brake_torque', 'drive_torque'), wheels))
        out['loads'] = 2000.0 * wheels
        out.update(dict.fromkeys(
            ('tread_c', 'carcass_c', 'gas_c', 'tire_kpa', 'tire_wear',
             'grip_factor'), wheels))
        channels = _channels.replay_channels(out)
        legacy_keys = {key for key, *_ in _channels.CHANNELS}
        catalog = _channels.CHANNELS + _channels.OPTIONAL_CHANNELS
        self.assertEqual({key for key, *_ in catalog}, channels.keys())
        panel.show_channels(channels)
        self.assertEqual(channels.keys(), panel.boxes.keys())

        menu.popup(QPoint(0, 0))
        QApplication.processEvents()
        self.assertTrue(QRect(0, 0, 800, 480).contains(menu.geometry()))
        tabs = original_board.findChild(QTabWidget)
        tab_bar = tabs.tabBar()
        tab_names = [tabs.tabText(index) for index in range(tabs.count())]
        self.assertEqual(["Replay", "Motion", "Drive", "Tire forces",
                          "Tire slip", "Wheel torques", "Tire thermal"],
                         tab_names)

        def open_tab(name):
            index = tab_names.index(name)
            QTest.mouseClick(tab_bar, Qt.LeftButton, Qt.NoModifier,
                             tab_bar.tabRect(index).center())
            self.assertEqual(index, tabs.currentIndex())
            self.assertTrue(menu.isVisible())

        def click_box(key):
            box = panel.boxes[key]
            self.assertTrue(box.isVisible())
            self.assertTrue(box.isEnabled())
            point = QPoint(8, box.height() // 2)
            QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier, point)
            self.assertTrue(menu.isVisible())

        for name in tab_names:
            open_tab(name)
            expected = legacy_keys if name == "Replay" else {
                key for key, channel in channels.items()
                if channel.group == name}
            visible = {key for key, box in panel.boxes.items()
                       if box.isVisible()}
            self.assertEqual(expected, visible)
            for key in visible:
                with self.subTest(key=key):
                    box = panel.boxes[key]
                    self.assertTrue(box.isEnabled())
                    rect = QRect(box.mapToGlobal(QPoint()), box.size())
                    self.assertTrue(menu.geometry().contains(rect))

        open_tab("Tire thermal")
        thermal_units = {
            'tread_c': "deg C", 'carcass_c': "deg C", 'gas_c': "deg C",
            'tire_kpa': "kPa", 'tire_wear': "%", 'grip_factor': "1",
        }
        self.assertEqual(24, len(_channels.THERMAL_CHANNELS))
        for prefix, unit in thermal_units.items():
            for wheel in ('fl', 'fr', 'rl', 'rr'):
                key = f'{prefix}_{wheel}'
                with self.subTest(key=key):
                    self.assertEqual(unit, channels[key].unit)
                    self.assertIn(f'[{unit}]', panel.boxes[key].text())
                    click_box(key)
                    self.assertEqual([key], panel.keys())
                    click_box(key)
                    self.assertEqual([], panel.keys())

        open_tab("Tire slip")
        click_box('sy_rr')
        self.assertEqual(['sy_rr'], panel.keys())
        click_box('sy_rr')
        open_tab("Replay")
        click_box('load_fl')
        open_tab("Tire forces")
        click_box('fy_fr')
        self.assertFalse(panel.boxes['use_fr'].isEnabled())
        self.assertEqual(['load_fl', 'fy_fr'], panel.keys())
        self.assertEqual(["load FL [kN]", "lat. force FR [kN]"],
                         panel.plot.labels())
        self.assertEqual((time, [2.0, 2.0]), panel.plot.data("load FL [kN]"))
        self.assertEqual((time, [0.001, 0.001]),
                         panel.plot.data("lat. force FR [kN]"))
        plot = panel.plot
        for index, color in enumerate((_plots.CURRENT_COLOR,
                                       _plots.PREVIOUS_COLOR)):
            self.assertEqual(_plots.display_color(color, plot.palette()),
                             plot._series_color(plot.model.series(index)))
        menu.close()

        panel.show_channels({})
        self.assertEqual(legacy_size, menu.sizeHint())
        self.assertEqual(len(_channels.CHANNELS), len(panel.boxes))

    def test_catalog_colors_are_direct_and_preserve_wheel_identity(self):
        colors = _channelplot.COLORS
        corners = dict(fl=_plots.CURRENT_COLOR, fr=_plots.PREVIOUS_COLOR,
                       rl=(40, 130, 70), rr=(120, 60, 170))
        for key, *_ in _channels.CHANNELS + _channels.OPTIONAL_CHANNELS:
            with self.subTest(key=key):
                self.assertIn(key, colors)
                suffix = key.rsplit('_', 1)[-1]
                if suffix in corners:
                    self.assertEqual(corners[suffix], colors[key])
                elif suffix == 'log':
                    self.assertEqual(colors[key.removesuffix('_log')],
                                     colors[key])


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
            modifier = Qt.NoModifier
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
        QApplication.sendEvent(rate, QWheelEvent(
            pos, QPointF(rate.mapToGlobal(pos.toPoint())), QPoint(),
            QPoint(0, 360), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase,
            False))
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
