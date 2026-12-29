# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The data of a log replay that a plot over the time can show: each channel
with its name, its unit, and its samples in that unit, and the plots a
replay starts with.

No Qt: the widget that picks the channels of a plot is
:class:`._channelplot.ChannelPlot`.
"""

import collections
import math

import numpy as np

__all__ = [
    'CHANNELS',
    'DEFAULT_PLOTS',
    'DYNAMIC_CHANNELS',
    'THERMAL_CHANNELS',
    'OPTIONAL_CHANNELS',
    'Channel',
    'axis_label',
    'default_plots',
    'replay_channels',
]

DEG = 180.0 / math.pi
#: The standard gravity (m/s^2) of the accelerations in g.
GRAVITY = 9.80665
#: The wheels in the order of the columns of the replay (``car.CORNERS``).
WHEELS = ("FL", "FR", "RL", "RR")

#: The samples of one channel.  ``time`` (s of the replay) and ``values``
#: (in ``unit``) have one length; ``logged``: measured by the log, not
#: computed by the model.
Channel = collections.namedtuple(
    'Channel', ('key', 'group', 'label', 'unit', 'time', 'values',
                'logged'))


def _model(key, scale=1.0, column=None, offset=None):
    """A reader of the column ``key`` of the model, at the model times."""
    def read(out):
        if key not in out:
            return None
        values = np.asarray(out[key], dtype='float64')
        if column is not None:
            values = values[:, column]
        if offset is not None:
            values = values - float(out[offset])
        return out['time'], scale * values
    return read


def _logged(table, key, scale=1.0):
    """A reader of a channel of the log, at the times of the log."""
    def read(out):
        if key not in out.get(table, {}):
            return None
        return out['log_time'], scale * np.asarray(out[table][key],
                                                   dtype='float64')
    return read


def _catalog():
    rows = [
        ('roll', "Body", "roll", "deg", _model('roll', DEG, offset='roll0')),
        ('pitch', "Body", "pitch", "deg",
         _model('pitch', DEG, offset='pitch0')),
        ('heave', "Body", "heave", "mm", _model('heave', 1e3)),
        ('roll_rate', "Body", "roll rate, model", "deg/s",
         _model('roll_rate', DEG)),
        ('pitch_rate', "Body", "pitch rate, model", "deg/s",
         _model('pitch_rate', DEG)),
        ('ax', "Acceleration", "a_x", "g", _model('ax', 1.0 / GRAVITY)),
        ('ay', "Acceleration", "a_y", "g", _model('ay', 1.0 / GRAVITY)),
        ('wheel_angle', "Steering", "front wheels", "deg",
         _model('wheel_angle', DEG)),
        ('rack', "Steering", "rack", "mm", _model('rack', 1e3)),
    ]
    for column, wheel in enumerate(WHEELS):
        rows.append((f'travel_{wheel.lower()}', "Wheel travel",
                     f"travel {wheel}", "mm",
                     _model('travel', 1e3, column)))
    for column, wheel in enumerate(WHEELS):
        rows.append((f'load_{wheel.lower()}', "Wheel load",
                     f"load {wheel}", "kN", _model('loads', 1e-3, column)))
    rows += [
        ('roll_rate_log', "Log", "roll rate, log", "deg/s",
         _logged('measured', 'roll_rate', DEG)),
        ('pitch_rate_log', "Log", "pitch rate, log", "deg/s",
         _logged('measured', 'pitch_rate', DEG)),
        ('yaw_rate_log', "Log", "yaw rate, log", "deg/s",
         _logged('logged', 'yaw_rate', DEG)),
        ('speed_log', "Log", "speed, log", "km/h",
         _logged('logged', 'speed', 3.6)),
        ('steering_wheel_log', "Log", "steering wheel, log", "deg",
         _logged('logged', 'steering_wheel', DEG)),
    ]
    return tuple(rows)


#: The legacy catalog: ``(key, group, name, unit, reader)``.
#: The reader gives ``(time, values)`` of a replay result, or None for a
#: result without the channel.
CHANNELS = _catalog()


def _dynamic_catalog():
    rows = [
        ('speed', "Motion", "speed, model", "km/h",
         _model('vehicle_speed', 3.6)),
        ('yaw_rate', "Motion", "yaw rate, model", "deg/s",
         _model('yaw_rate', DEG)),
        ('steering_wheel', "Motion", "steering wheel, model", "deg",
         _model('steering_wheel', DEG)),
        ('throttle', "Drive", "throttle command", "%",
         _model('throttle', 100.0)),
        ('pedal', "Drive", "brake pedal", "%", _model('brake', 100.0)),
        ('clutch', "Drive", "clutch engagement", "%",
         _model('clutch', 100.0)),
        ('rpm', "Drive", "engine speed", "rpm", _model('rpm')),
        ('gear', "Drive", "gear", "1", _model('gear')),
        ('steering_torque', "Drive", "steering reaction", "N m",
         _model('steering_torque')),
    ]
    for group, fields in (
        ("Motion", (
            ('omega', 'wheel_rate', "wheel rate", "rad/s", 1.0),
            ('steer', 'wheel_steer', "wheel steer", "deg", DEG),
        )),
        ("Tire forces", (
            ('fx', 'tire_fx', "long. force", "kN", 1e-3),
            ('fy', 'tire_fy', "lat. force", "kN", 1e-3),
            ('mz', 'aligning', "aligning torque", "N m", 1.0),
            ('use', 'utilization', "utilization", "%", 100.0),
        )),
        ("Tire slip", (
            ('slipx', 'slip_x', "long. carcass state", "1", 1.0),
            ('slipy', 'slip_y', "lat. carcass state", "1", 1.0),
            ('sx', 'slip_vx', "long. slip speed", "m/s", 1.0),
            ('sy', 'slip_vy', "lat. slip speed", "m/s", 1.0),
        )),
        ("Wheel torques", (
            ('brake', 'brake_torque', "brake torque", "N m", 1.0),
            ('drive', 'drive_torque', "drive torque", "N m", 1.0),
        )),
    ):
        for prefix, source, name, unit, scale in fields:
            for column, wheel in enumerate(WHEELS):
                rows.append((f'{prefix}_{wheel.lower()}', group,
                             f"{name} {wheel}", unit,
                             _model(source, scale, column)))
    return tuple(rows)


#: Optional model channels, in the same format as :data:`CHANNELS`.
DYNAMIC_CHANNELS = _dynamic_catalog()

THERMAL_CHANNELS = tuple(
    (f'{key}_{wheel.lower()}', "Tire thermal", f"{label} {wheel}", unit,
     _model(key, scale, column))
    for key, label, unit, scale in (
        ('tread_c', "tread", "deg C", 1.0),
        ('carcass_c', "carcass", "deg C", 1.0),
        ('gas_c', "gas", "deg C", 1.0),
        ('tire_kpa', "tire gauge pressure", "kPa", 1.0),
        ('tire_wear', "tire wear", "%", 100.0),
        ('grip_factor', "grip factor", "1", 1.0),
    )
    for column, wheel in enumerate(WHEELS)
)
OPTIONAL_CHANNELS = DYNAMIC_CHANNELS + THERMAL_CHANNELS

#: The plots a replay starts with: title and channel keys.
DEFAULT_PLOTS = (
    ("Log replay: body rates, model and log",
     ('roll_rate', 'roll_rate_log', 'pitch_rate', 'pitch_rate_log')),
    ("Log replay: body motion of the model",
     ('roll', 'pitch', 'wheel_angle')),
)


def default_plots(out):
    """Choose starting plots for a replay, or the preset before a run."""
    if out is None:
        return DEFAULT_PLOTS
    measured = out.get('measured', {})
    rates = tuple(key for rate in ('roll_rate', 'pitch_rate')
                  if rate in measured for key in (rate, rate + '_log'))
    first = ((DEFAULT_PLOTS[0][0], rates) if rates else
             ("Log replay: acceleration", ('ax', 'ay')))
    return first, (DEFAULT_PLOTS[1][0], ('roll', 'pitch'))


class _ReplayChannels(dict):
    """Keep the first wheel lift with the channels shared by all plots."""

    def __init__(self, out):
        super().__init__()
        self.lift_time = out.get('lift_time')


def replay_channels(out):
    """The channels of the replay result ``out``
    (:meth:`~._session.SuspensionSession.run_log_replay`), ``{key:
    Channel}`` in catalog order, including available
    :data:`OPTIONAL_CHANNELS`.  The name of a channel carries its unit."""
    channels = _ReplayChannels(out)
    for key, group, name, unit, read in CHANNELS + OPTIONAL_CHANNELS:
        data = read(out)
        if data is None:
            continue
        channels[key] = Channel(
            key, group, f"{name} [{unit}]",
            unit, np.asarray(data[0], dtype='float64'), data[1],
            'Log' == group)
    return channels


def axis_label(channels):
    """The label of the ordinate of a plot of ``channels``: their units,
    each once, in their order."""
    units = []
    for channel in channels:
        if channel.unit not in units:
            units.append(channel.unit)
    return ", ".join(units)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
