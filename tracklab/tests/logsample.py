"""Synthetic RaceChrono rows with distinct GPS and CAN speeds."""

from collections.abc import Iterator
import csv
import math


def samples(count=301) -> Iterator[list[str | float]]:
    yield ['Format', '3']
    yield ['timestamp', 'lap_number', 'elapsed_time', 'latitude', 'longitude',
           'bearing', 'speed', 'speed', 'steering_angle', 'accelerator_pos',
           'brake_pos', 'gear', 'clutch_pos', 'rpm', 'yaw_rate', 'lateral_acc',
           'longitudinal_acc']
    yield ['unix time', '', 's', 'deg', 'deg', 'deg', 'm/s', 'm/s', 'deg',
           '%', '%', '', '%', 'rpm', 'deg/s', 'G', 'G']
    yield ['', '', '', *['gps'] * 4, *['Vehicle: CANbus'] * 10]
    for i in range(count):
        t = i * 0.010
        pulse = math.sin(math.pi * min(1, max(0, t - 0.35)))
        yield [f'{1700000000 + t:.3f}', 1 if i < 200 else 2,
               f'{12 + t:.6f}', 0.0, math.degrees(t * 20 / 6371000), 90,
               18, 20, -2.928430466666714 - 40 * pulse,
               40 if t < 0.4 else 0, 18 if 0.45 <= t < 0.8 else 0,
               3, 0, 3600, 15 * pulse, 0.5 * pulse, 0.05]


def wheel_samples():
    rows = list(samples())
    rows[1].extend('wheel_speed_' + key for key in ('rl', 'fr', 'rr', 'fl'))
    rows[2].extend(['m/s'] * 4)
    rows[3].extend(['Vehicle: CANbus'] * 4)
    for i, row in enumerate(rows[4:]):
        row.extend([17 + i / 100, 19, 21, 23 - i / 100])
    return rows


def write(path, rows=None):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerows(samples() if rows is None else rows)
    return path


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
