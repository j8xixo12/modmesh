# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The geometry of the 3D map of a log path: the height drawn, the color
bands, the lines to the ground, the replayed part, and the place of a
time; and the height of a path smoothed over the distance driven."""

import unittest

import numpy as np

from solvcon.apps.suspension import _session, _track


def _ramp_track():
    """An L: 200 m to the east in 20 s climbing 10 m, then 100 m to the
    north in 10 s on the level."""
    return {'time': np.array([0.0, 10.0, 20.0, 30.0]),
            'x': np.array([0.0, 100.0, 200.0, 200.0]),
            'y': np.array([0.0, 0.0, 0.0, 100.0]),
            'z': np.array([0.0, 5.0, 10.0, 10.0])}


class TrackGeometryTC(unittest.TestCase):

    def test_points_carry_the_height_times_the_exaggeration(self):
        track = _ramp_track()
        points = _track.path_points(track, 5.0)
        np.testing.assert_allclose([0.0, 25.0, 50.0, 50.0], points[:, 2])
        np.testing.assert_allclose(track['x'], points[:, 0])
        np.testing.assert_allclose(track['y'], points[:, 1])
        # A path without a height is flat, whatever the exaggeration.
        flat = dict(track, z=None)
        np.testing.assert_allclose(0.0, _track.path_points(flat, 5.0)[:, 2])
        np.testing.assert_allclose(0.0, _track.values(flat, 'height'))

    def test_values_of_the_colors(self):
        track = _ramp_track()
        np.testing.assert_allclose(track['z'],
                                   _track.values(track, 'height'))
        # 10 m/s on every segment.
        np.testing.assert_allclose(10.0, _track.values(track, 'speed'))
        with self.assertRaises(KeyError):
            _track.values(track, 'color')
        self.assertEqual({key for key, _ in _track.COLOR_BY},
                         {'height', 'speed'})
        self.assertEqual('speed', _track.COLOR_BY[0][0])

    def test_replay_colors_use_model_samples_in_display_units(self):
        out = {'ay': [-9.80665, 0], 'ax': [4, -4.903325],
               'roll0': 0.1, 'roll': [0.1, 0.1 + np.pi / 180],
               'loads': [[3000, 2000, 4000, 2000],
                         [2000, 3000, 2000, 4000]]}
        for key, expected in [('ay', [-1, 0]), ('braking', [0, 0.5]),
                              ('roll', [0, 1]), ('transfer', [3, -3])]:
            np.testing.assert_allclose(expected,
                                       _track.replay_values(out, key))

    def test_overlay_ends_between_gps_samples(self):
        short = _track.window_points(_ramp_track(), (2, 4), interpolate=True)
        np.testing.assert_allclose(short, [[20, 0, 1], [40, 0, 2]])
        out = {'start': 13, 'time': [2, 4, 10], 'ay': [0, 9.80665, 0]}
        points, values = _track.overlay(_ramp_track(), out, 'ay', 2.0)
        np.testing.assert_allclose(points, [[150, 0, 15], [170, 0, 17],
                                            [200, 0, 20], [200, 30, 20]])
        np.testing.assert_allclose(values, [0, 1, 0.5, 0])

        out['start'] = 24
        points, values = _track.overlay(_ramp_track(), out, 'ay', 1.0)
        np.testing.assert_allclose(points[:, 1], [60, 80, 100])
        np.testing.assert_allclose(values, [0, 1, 2 / 3])

    def test_every_segment_is_in_one_band(self):
        track = _ramp_track()
        points = _track.path_points(track)
        bands = _track.banded_segments(points, track['z'], 4)
        self.assertEqual(4, len(bands))
        self.assertEqual(3, sum(len(ends) // 2 for ends in bands))
        # The mean heights 2.5, 7.5, 10 of the segments: bands 1, 3, 3.
        self.assertEqual([0, 2, 0, 4], [len(ends) for ends in bands])
        np.testing.assert_allclose(points[[0, 1]], bands[1])
        np.testing.assert_allclose(points[[1, 2, 2, 3]], bands[3])
        # One value everywhere: one band, no division by zero.
        same = _track.banded_segments(points, np.ones(4), 4)
        self.assertEqual([6, 0, 0, 0], [len(ends) for ends in same])
        colors = _track.ramp(4)
        self.assertEqual(4, len(colors))
        self.assertGreater(colors[0][2], colors[0][0])
        self.assertGreater(colors[-1][0], colors[-1][2])

    def test_curtain_lines_stand_on_the_ground(self):
        points = _track.path_points(_ramp_track(), 2.0)
        ends = _track.curtain_segments(points, 2)
        self.assertEqual((4, 3), ends.shape)
        np.testing.assert_allclose(0.0, ends[0::2, 2])
        np.testing.assert_allclose(points[::2], ends[1::2])
        np.testing.assert_allclose(points[::2, :2], ends[0::2, :2])

    def test_replayed_part_and_place_of_a_time(self):
        track = _ramp_track()
        self.assertEqual(0, len(_track.window_points(track, None)))
        np.testing.assert_allclose(
            [[100.0, 0.0, 5.0], [200.0, 0.0, 10.0]],
            _track.window_points(track, (10.0, 25.0)))
        point, yaw = _track.place(track, 5.0, 2.0)
        np.testing.assert_allclose([50.0, 0.0, 5.0], point)
        # Driving east, then north.
        self.assertAlmostEqual(0.0, yaw)
        point, yaw = _track.place(track, 25.0)
        np.testing.assert_allclose([200.0, 50.0, 10.0], point)
        self.assertAlmostEqual(0.5 * np.pi, yaw)
        # A time off the path has no place.
        self.assertIsNone(_track.place(track, 31.0))
        self.assertIsNone(_track.place(track, None))

    def test_a_ray_finds_the_path_it_points_at(self):
        # A path that climbs from 0 m at x = 0 to 10 m at x = 100.
        x = np.linspace(0.0, 100.0, 101)
        points = np.column_stack([x, np.zeros_like(x), 0.1 * x])
        # Straight down on x = 80: the path there, at its height.
        hit = _track.ray_on_path(points, (80.0, 0.0, 50.0), (0.0, 0.0, -9.0))
        np.testing.assert_allclose((80.0, 0.0, 8.0), hit, atol=1e-9)
        # From the side, a little off the path: on the ray, as far away
        # as the path there.
        hit = _track.ray_on_path(points, (20.0, -50.0, 3.0), (0.0, 1.0, 0.0))
        np.testing.assert_allclose((20.0, 0.0, 3.0), hit, atol=1e-9)
        # With the path behind the camera there is no place.
        self.assertIsNone(_track.ray_on_path(
            points, (80.0, 0.0, 50.0), (0.0, 0.0, 1.0)))

    def test_a_zoom_keeps_the_anchor_on_its_line_of_sight(self):
        position = np.array([0.0, -100.0, 60.0])
        target = np.array([0.0, 0.0, 0.0])
        anchor = np.array([40.0, 10.0, 0.0])
        closer, aimed = _track.zoom_about(position, target, anchor, 0.5,
                                          1.0, 1000.0)
        # The camera is on the line to the anchor and looks the same way.
        np.testing.assert_allclose(0.5 * (position - anchor),
                                   closer - anchor)
        np.testing.assert_allclose(0.5 * (target - position),
                                   aimed - closer)
        # The limits hold the distance to the anchor.
        away = np.linalg.norm(position - anchor)
        closer, _ = _track.zoom_about(position, target, anchor, 1e-3, 15.0,
                                      1000.0)
        self.assertAlmostEqual(15.0, np.linalg.norm(closer - anchor))
        farther, _ = _track.zoom_about(position, target, anchor, 1e3, 15.0,
                                       2.0 * away)
        self.assertAlmostEqual(2.0 * away, np.linalg.norm(farther - anchor))


class SmoothHeightTC(unittest.TestCase):

    def test_a_slope_stays_and_noise_goes(self):
        along = np.arange(0.0, 1000.0, 2.0)
        slope = 0.02 * along
        rng = np.random.default_rng(3)
        noisy = slope + rng.normal(0.0, 2.0, len(along))
        smooth = _session.smooth_height(along, noisy, window=40.0)
        inside = slice(20, -20)
        # The mean of a slope over a centered window is the slope.
        np.testing.assert_allclose(
            slope[inside],
            _session.smooth_height(along, slope, window=40.0)[inside],
            atol=1e-9)
        self.assertLess(np.std(smooth[inside] - slope[inside]),
                        0.35 * np.std(noisy[inside] - slope[inside]))

    def test_the_ends_and_a_standing_car(self):
        # Points at one place (the car stands) are averaged together.
        along = np.array([0.0, 0.0, 0.0, 100.0])
        height = np.array([1.0, 2.0, 3.0, 9.0])
        np.testing.assert_allclose(
            [2.0, 2.0, 2.0, 9.0],
            _session.smooth_height(along, height, window=10.0))
        self.assertGreater(_session.HEIGHT_WINDOW, 0.0)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
