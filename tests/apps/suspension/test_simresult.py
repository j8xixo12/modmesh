# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Simulation capture conversion with synthetic telemetry only."""

import io
import zipfile

import numpy as np
import pytest

from solvcon.apps.suspension import _channels
from solvcon.apps.suspension import _simresult


@pytest.fixture
def arrays():
    real = 'float64'
    return {
        'time_s': np.array([4.0, 4.003, 4.006], dtype=real),
        'rpy_rad': np.deg2rad([[30, 30, 90], [0, 0, 90], [90, 0, 0]]),
        'acceleration_m_s2': 9.80665 * np.array(
            [[0, 0, 1], [1, 0, 0], [0, 0, 1]], dtype=real),
        'angular_velocity_rad_s': np.array(
            [[0, 0, 2], [0, 3, 0], [0, 4, 0]], dtype=real),
        'position_m': np.arange(9, dtype=real).reshape(3, 3),
        'centers_m': np.arange(36, dtype=real).reshape(3, 4, 3),
        'steer_rad': np.deg2rad([60, -30, 10]),
        'heading_rad': np.deg2rad([[10, 20, 2, 3], [-10, -20, 0, 0],
                                   [1, -1, 0, 0]]),
        'rack_m': np.array([-0.01, 0.02, 0.0], dtype=real),
        'speed_m_s': np.array([10, 20, 30], dtype=real),
        'yaw_rate_rad_s': np.deg2rad([-5, 10, 0]),
        'throttle': np.array([0.0, 0.5, 1.0], dtype=real),
        'brake': np.array([0.2, 0.0, 0.0], dtype=real),
        'clutch': np.array([0.0, 1.0, 1.0], dtype=real),
        'engine_rpm': np.array([900, 2000, 2500], dtype=real),
        'gear': np.array([0, 1, 2], dtype='int64'),
        'steering_torque_nm': np.array([-3, 2, 1], dtype=real),
        'fz_n': np.array([[1000, 2000, 0, 1000]] * 3, dtype=real),
        'capacity_n': np.array([[1000, 2000, 1000, 0]] * 3, dtype=real),
        'fx_n': np.array([[300, -1200, 0, 0]] * 3, dtype=real),
        'fy_n': np.array([[-400, 1600, 0, 0]] * 3, dtype=real),
        'travel_m': np.array([[-0.01, 0.02, -0.03, 0.04]] * 3, dtype=real),
        'wheel_rate_rad_s': np.array([[1, 2, 3, 4]] * 3, dtype=real),
        'aligning_nm': np.array([[-1, 2, 0, 4]] * 3, dtype=real),
        'slip_x': np.array([[-0.1, 0.2, 0, 0.4]] * 3, dtype=real),
        'slip_y': np.array([[0.4, -0.3, 0, -0.1]] * 3, dtype=real),
        'slip_vx_m_s': np.array([[10, -20, 30, -40]] * 3, dtype=real),
        'slip_vy_m_s': np.array([[-40, 30, -20, 10]] * 3, dtype=real),
        'brake_torque_nm': np.array([[-100, -200, 0, -400]] * 3, dtype=real),
        'drive_torque_nm': np.array([[0, 0, 300, 400]] * 3, dtype=real),
    }


def test_replay_catalog_axes_and_units(arrays):
    out = _simresult.convert(arrays)
    channels = _channels.replay_channels(out)
    assert len(channels) == 73
    assert {key for key, *_ in _channels.DYNAMIC_CHANNELS} <= channels.keys()
    assert 'heave' not in channels
    assert not channels.lift_time
    for channel in channels.values():
        assert not channel.logged
        np.testing.assert_allclose(channel.time, [0, 0.003, 0.006])

    angle_rate = 180 / np.pi
    expected = {
        'roll': [0, -30, 60],
        'pitch': [0, -30, -30],
        'ax': [-0.5, 0, 0],
        'ay': [np.sqrt(3) / 4, -1, 1],
        'roll_rate': [-angle_rate, 3 * angle_rate, 0],
        'pitch_rate': [np.sqrt(3) / 2 * angle_rate, 0, 0],
        'yaw_rate': [-5, 10, 0],
        'wheel_angle': [15, -15, 0],
        'steering_wheel': [60, -30, 10],
        'steer_rl': [2, 0, 0],
        'rack': [-10, 20, 0],
        'travel_rr': [40] * 3,
        'load_fr': [2] * 3,
        'speed': [36, 72, 108],
        'throttle': [0, 50, 100],
        'pedal': [20, 0, 0],
        'clutch': [0, 100, 100],
        'gear': [0, 1, 2],
        'rpm': [900, 2000, 2500],
        'steering_torque': [-3, 2, 1],
        'omega_rr': [4] * 3,
        'fx_fr': [-1.2] * 3,
        'fy_fl': [-0.4] * 3,
        'mz_fl': [-1] * 3,
        'slipx_fr': [0.2] * 3,
        'slipy_fr': [-0.3] * 3,
        'sx_fr': [-20] * 3,
        'sy_fr': [30] * 3,
        'brake_fr': [-200] * 3,
        'drive_rl': [300] * 3,
        'use_fl': [50] * 3,
        'use_fr': [100] * 3,
        'use_rl': [0] * 3,
        'use_rr': [0] * 3,
    }
    for key, values in expected.items():
        np.testing.assert_allclose(channels[key].values, values, atol=1e-12,
                                   err_msg=key)
    assert channels['slipx_fl'].unit == '1'
    assert channels['sx_fl'].unit == 'm/s'


def test_snapshot_keys_are_private_with_shared_plot_aliases(arrays):
    arrays['pressure_pa'] = np.array([np.nan], dtype='float64')
    arrays['engine_work_j'] = np.array([np.nan], dtype='float64')
    out = _simresult.convert(arrays)
    assert out['start_s'] == arrays['time_s'][0]
    for key, name in {
        'rpy': 'rpy_rad', 'position': 'position_m', 'centers': 'centers_m',
        'heading': 'heading_rad', 'fz': 'fz_n', 'omega': 'wheel_rate_rad_s',
        'fx': 'fx_n', 'fy': 'fy_n', 'capacity': 'capacity_n',
        'rpm': 'engine_rpm', 'gear': 'gear', 'steer': 'steer_rad',
        'throttle': 'throttle', 'brake': 'brake', 'clutch': 'clutch',
        'steering_torque': 'steering_torque_nm',
    }.items():
        np.testing.assert_array_equal(out[key], arrays[name])
        assert not np.shares_memory(out[key], arrays[name])
    for alias, key in (
        ('loads', 'fz'), ('wheel_rate', 'omega'), ('tire_fx', 'fx'),
        ('tire_fy', 'fy'), ('wheel_steer', 'heading'),
        ('steering_wheel', 'steer'),
    ):
        assert out[alias] is out[key]
    assert np.shares_memory(out['roll'], out['rpy'])
    assert np.shares_memory(out['pitch'], out['rpy'])
    assert not {'logged', 'measured', 'heave', 'pressure', 'work'} & out.keys()
    out['steer'][0] = 0
    assert _simresult.convert(arrays)['steer'][0] != 0


@pytest.mark.parametrize(('key', 'values', 'match'), [
    ('time_s', [4.0], 'at least 2 rows'),
    ('time_s', [[4.0, 4.003]], 'one-dimensional'),
    ('time_s', [-1.0, -0.997, -0.994], 'nonnegative'),
    ('time_s', [4.0, 4.0, 4.003], '3 ms'),
    ('time_s', [4.003, 4.0, 4.006], '3 ms'),
    ('time_s', [4.0, 4.003, 4.009], '3 ms'),
    ('centers_m', np.zeros((3, 3, 4), dtype='float64'), 'centers_m must have'),
    ('throttle', [0.0, 1.0], 'throttle must have shape'),
    ('throttle', [0.0, 0.2, 10], 'throttle must lie'),
    ('brake', [0, -0.1, 1.0], 'brake must lie'),
    ('clutch', [0, 1.1, 0], 'clutch must lie'),
    ('gear', [1, 2.5, 3], 'gear must be an integer'),
    ('brake', [True, False, False], 'real numbers'),
    ('steer_rad', ['0', '1', '2'], 'real numbers'),
    ('gear', [0, 1, 2j], 'real numbers'),
    ('speed_m_s', [np.inf, 0, 0], 'finite'),
    ('clutch', [np.nan, 1, 0], 'finite'),
    ('fz_n', [[-1, 0, 0, 0]] * 3, 'normal loads'),
    ('capacity_n', [[-1, 0, 0, 0]] * 3, 'friction capacities'),
    ('capacity_n', [[499, 2000, 0, 0]] * 3, 'exceeds friction capacity'),
])
def test_invalid_required_columns(arrays, key, values, match):
    arrays[key] = np.asarray(values)
    with pytest.raises(ValueError, match=match):
        _simresult.convert(arrays)


def test_missing_required_column(arrays):
    del arrays['slip_vy_m_s']
    with pytest.raises(ValueError, match='missing slip_vy_m_s'):
        _simresult.convert(arrays)


def test_viewer_bounds_capture_size(arrays, tmp_path, monkeypatch):
    path = tmp_path / 'capture.npz'
    np.savez_compressed(path, **arrays, pad=np.zeros(20000, dtype='float64'))
    monkeypatch.setattr(_simresult, '_MAX_BYTES', path.stat().st_size)
    with pytest.raises(ValueError, match='uncompressed'):
        _simresult.load(path)
    arrays['time_s'] = np.arange(20002, dtype='float64') * 0.003
    with pytest.raises(ValueError, match='60 seconds'):
        _simresult.convert(arrays)


def test_utilization_at_friction_limit_and_with_no_load(arrays):
    arrays['capacity_n'][0, 0] = 500 - 1e-8
    arrays['fx_n'][0, 2] = 1e-8
    out = _simresult.convert(arrays)
    np.testing.assert_array_equal(out['utilization'][0], [1, 1, 0, 0])


def test_load_valid_archive(arrays, tmp_path):
    path = tmp_path / 'capture.npz'
    pressure = np.full((3, 4), np.nan, dtype='float64')
    np.savez_compressed(path, **arrays, pressure_pa=pressure)
    expected = _simresult.convert(arrays)
    out = _simresult.load(path)
    assert out.keys() == expected.keys()
    for key in out:
        np.testing.assert_array_equal(out[key], expected[key])


def test_validate_capture_without_a_display(arrays, tmp_path, capsys,
                                            monkeypatch):
    from solvcon.apps.suspension import __main__
    from tracklab.tools import private_replay
    monkeypatch.setattr(private_replay, 'protect', lambda: None)
    path = tmp_path / 'capture.npz'
    np.savez(path, **arrays)
    assert __main__.main(['--check', str(path)]) == 0
    assert capsys.readouterr().out == '3 samples, 0.006 s, 3 ms period\n'
    path.write_bytes(b'not a capture')
    with pytest.raises(SystemExit) as error:
        __main__.main(['--check', str(path)])
    assert error.value.code == 2


@pytest.mark.parametrize('check', [False, True])
def test_cli_protects_before_reading(arrays, tmp_path, monkeypatch, capsys,
                                     check):
    from solvcon.apps.suspension import __main__
    from tracklab.tools import private_replay
    path = tmp_path / 'capture.npz'
    np.savez(path, **arrays)
    events = []
    load = _simresult.load
    monkeypatch.setattr(__main__.sys, 'platform', 'linux')
    monkeypatch.setattr(private_replay, 'protect',
                        lambda: events.append('protect'))

    def read(capture):
        events.append('read')
        result = load(capture)
        if not check:
            raise RuntimeError('stopped after loading')
        return result

    monkeypatch.setattr(_simresult, 'load', read)
    args = ['--check', str(path)] if check else [str(path)]
    if check:
        assert __main__.main(args) == 0
        assert '3 samples' in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as error:
            __main__.main(args)
        assert error.value.code == 2
        assert 'stopped after loading' in capsys.readouterr().err
    assert events == ['protect', 'read']


@pytest.mark.parametrize('check', [False, True])
def test_cli_protection_failure_does_not_read(tmp_path, monkeypatch, capsys,
                                              check):
    from solvcon.apps.suspension import __main__
    from tracklab.tools import private_replay
    monkeypatch.setattr(__main__.sys, 'platform', 'linux')

    def fail():
        raise RuntimeError('process dump protection unavailable')

    def read(path):
        pytest.fail('capture read after protection failure')

    monkeypatch.setattr(private_replay, 'protect', fail)
    monkeypatch.setattr(_simresult, 'load', read)
    args = ['--check', str(tmp_path / 'capture.npz')] if check else [
        str(tmp_path / 'capture.npz')]
    with pytest.raises(SystemExit) as error:
        __main__.main(args)
    assert error.value.code == 2
    assert 'process dump protection unavailable' in capsys.readouterr().err


def test_cli_non_linux_synthetic_capture(arrays, tmp_path, monkeypatch):
    from solvcon.apps.suspension import __main__
    path = tmp_path / 'capture.npz'
    np.savez(path, **arrays)
    monkeypatch.setattr(__main__.sys, 'platform', 'darwin')
    monkeypatch.setattr(_simresult, 'load_local',
                        lambda path: pytest.fail('unexpected protection'))
    assert __main__.main(['--check', str(path)]) == 0


def test_check_field_lengths_before_loading(tmp_path):
    path = tmp_path / 'capture.npz'
    buffer = io.BytesIO()
    np.save(buffer, np.arange(8, dtype='float64'))
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('time_s.npy', buffer.getvalue()[:-8])
    with pytest.raises(ValueError, match='field size'):
        _simresult.load(path)


def test_load_rejects_duplicate_members(arrays, tmp_path):
    path = tmp_path / 'capture.npz'
    np.savez(path, **arrays)
    with zipfile.ZipFile(path, 'a') as archive:
        entry = archive.read('time_s.npy')
        with pytest.warns(UserWarning, match='Duplicate name'):
            archive.writestr('time_s.npy', entry)
    with pytest.raises(ValueError, match='duplicate keys'):
        _simresult.load(path)


def test_load_rejects_duplicate_normalized_keys(arrays, tmp_path):
    path = tmp_path / 'capture.npz'
    np.savez(path, **arrays)
    with zipfile.ZipFile(path, 'a') as archive:
        archive.writestr('time_s', archive.read('time_s.npy'))
    with pytest.raises(ValueError, match='duplicate keys'):
        _simresult.load(path)


def test_load_rejects_object_arrays(arrays, tmp_path):
    path = tmp_path / 'capture.npz'
    arrays['gear'] = arrays['gear'].astype(object)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='allow_pickle=False'):
        _simresult.load(path)


def test_load_rejects_non_npz_and_corrupt_files(tmp_path):
    path = tmp_path / 'capture.npz'
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(3, dtype='float64'))
    for content in (b'not an archive', b'PK\x03\x04', buffer.getvalue()):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            _simresult.load(path)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
