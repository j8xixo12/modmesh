# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The data of a log replay a plot can show: each channel in its unit at
its own times, only the channels the replay has, and the plots a replay
starts with."""

import math
import unittest

import numpy as np

from solvcon.apps.suspension import _channels


def _replay():
    """A replay result of three model samples and two log samples."""
    return {
        'time': np.array([0.0, 0.5, 1.0]),
        'log_time': np.array([0.0, 1.0]),
        'roll': np.radians([1.0, 2.0, 3.0]), 'roll0': math.radians(1.0),
        'pitch': np.zeros(3), 'pitch0': 0.0,
        'heave': np.array([0.0, 0.001, 0.002]),
        'roll_rate': np.radians([0.0, 10.0, 20.0]),
        'pitch_rate': np.zeros(3),
        'ax': np.zeros(3), 'ay': np.full(3, 9.80665),
        'wheel_angle': np.zeros(3), 'rack': np.zeros(3),
        'travel': np.array([[0.0, 0.01, 0.02, 0.03]] * 3),
        'loads': np.array([[1000.0, 2000.0, 3000.0, 4000.0]] * 3),
        'measured': {'roll_rate': np.radians([5.0, 15.0])},
        'logged': {'speed': np.array([10.0, 20.0])},
    }


class ReplayChannelsTC(unittest.TestCase):

    def test_a_channel_is_in_its_unit_at_its_own_times(self):
        channels = _channels.replay_channels(_replay())
        roll = channels['roll']
        self.assertEqual("roll [deg]", roll.label)
        # From the roll at the start, in deg.
        np.testing.assert_allclose([0.0, 1.0, 2.0], roll.values)
        np.testing.assert_allclose([0.0, 0.5, 1.0], roll.time)
        self.assertFalse(roll.logged)
        np.testing.assert_allclose([0.0, 1.0, 2.0],
                                   channels['heave'].values)
        np.testing.assert_allclose(1.0, channels['ay'].values)
        # A wheel is a column: the right rear one is the last.
        np.testing.assert_allclose(30.0, channels['travel_rr'].values)
        np.testing.assert_allclose(4.0, channels['load_rr'].values)
        self.assertEqual("load RR [kN]", channels['load_rr'].label)
        # A channel of the log is at the times of the log.
        rate = channels['roll_rate_log']
        self.assertTrue(rate.logged)
        np.testing.assert_allclose([0.0, 1.0], rate.time)
        np.testing.assert_allclose([5.0, 15.0], rate.values)
        np.testing.assert_allclose([36.0, 72.0],
                                   channels['speed_log'].values)

    def test_only_the_channels_of_the_replay_are_there(self):
        channels = _channels.replay_channels(_replay())
        # This log has no pitch rate, no yaw rate, no steering wheel.
        for key in ('pitch_rate_log', 'yaw_rate_log',
                    'steering_wheel_log'):
            self.assertNotIn(key, channels)
        keys = [row[0] for row in _channels.CHANNELS]
        self.assertEqual([key for key in keys if key in channels],
                         list(channels))
        self.assertEqual(len(keys), len(set(keys)))

    def test_the_starting_plots_name_known_channels(self):
        keys = {row[0] for row in _channels.CHANNELS}
        for _, plot in _channels.DEFAULT_PLOTS:
            self.assertTrue(set(plot) <= keys)

    def test_dynamic_channels_use_model_samples_and_display_units(self):
        out = _replay()
        model = np.arange(1.0, 4.0, dtype='float64')
        wheels = np.arange(1.0, 13.0, dtype='float64').reshape(3, 4)
        scalar_fields = (
            ('vehicle_speed', 'speed', "km/h", 3.6),
            ('yaw_rate', 'yaw_rate', "deg/s", 180.0 / math.pi),
            ('steering_wheel', 'steering_wheel', "deg", 180.0 / math.pi),
            ('throttle', 'throttle', "%", 100.0),
            ('brake', 'pedal', "%", 100.0),
            ('clutch', 'clutch', "%", 100.0),
            ('rpm', 'rpm', "rpm", 1.0),
            ('gear', 'gear', "1", 1.0),
            ('steering_torque', 'steering_torque', "N m", 1.0),
        )
        wheel_fields = (
            ('wheel_rate', 'omega', "rad/s", 1.0),
            ('wheel_steer', 'steer', "deg", 180.0 / math.pi),
            ('tire_fx', 'fx', "kN", 1e-3),
            ('tire_fy', 'fy', "kN", 1e-3),
            ('aligning', 'mz', "N m", 1.0),
            ('utilization', 'use', "%", 100.0),
            ('slip_x', 'slipx', "1", 1.0),
            ('slip_y', 'slipy', "1", 1.0),
            ('slip_vx', 'sx', "m/s", 1.0),
            ('slip_vy', 'sy', "m/s", 1.0),
            ('brake_torque', 'brake', "N m", 1.0),
            ('drive_torque', 'drive', "N m", 1.0),
        )
        expected = {}
        for index, (field, key, unit, scale) in enumerate(scalar_fields):
            out[field] = model + 10.0 * index
            expected[key] = (unit, out[field] * scale)
        for index, (field, prefix, unit, scale) in enumerate(wheel_fields):
            out[field] = wheels + 20.0 * index
            for column, wheel in enumerate(('fl', 'fr', 'rl', 'rr')):
                values = out[field][:, column] * scale
                expected[f'{prefix}_{wheel}'] = (unit, values)

        legacy = _channels.replay_channels(_replay())
        channels = _channels.replay_channels(out)
        self.assertEqual([*legacy, *expected], list(channels))
        for key, (unit, values) in expected.items():
            with self.subTest(key=key):
                channel = channels[key]
                self.assertEqual(unit, channel.unit)
                self.assertFalse(channel.logged)
                np.testing.assert_array_equal(out['time'], channel.time)
                np.testing.assert_allclose(values, channel.values)
        self.assertIn("carcass state", channels['slipx_fl'].label)

    def test_partial_dynamic_replay_only_adds_available_fields(self):
        out = _replay()
        legacy = _channels.replay_channels(out)
        out['tire_fx'] = np.zeros((3, 4), dtype='float64')
        channels = _channels.replay_channels(out)
        self.assertEqual(['fx_fl', 'fx_fr', 'fx_rl', 'fx_rr'],
                         [key for key in channels if key not in legacy])

    def test_before_replay_keeps_the_starting_plots(self):
        self.assertEqual(_channels.DEFAULT_PLOTS,
                         _channels.default_plots(None))

    def test_without_gyro_show_acceleration_and_body_motion(self):
        out = _replay()
        del out['measured']
        plots = _channels.default_plots(out)
        self.assertEqual((('ax', 'ay'), ('roll', 'pitch')),
                         tuple(keys for _, keys in plots))

    def test_only_compare_measured_rates(self):
        out = _replay()
        self.assertEqual(('roll_rate', 'roll_rate_log'),
                         _channels.default_plots(out)[0][1])
        out['measured']['pitch_rate'] = np.zeros(2, dtype='float64')
        self.assertEqual(_channels.DEFAULT_PLOTS[0],
                         _channels.default_plots(out)[0])

    def test_the_axis_names_each_unit_once(self):
        channels = _channels.replay_channels(_replay())
        self.assertEqual("deg, mm", _channels.axis_label(
            [channels['roll'], channels['pitch'], channels['heave']]))
        self.assertEqual("", _channels.axis_label([]))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
