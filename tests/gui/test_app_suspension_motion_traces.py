# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise free driving traces on synthetic model and log clocks."""

import numpy as np
import pytest

from solvcon import pilot, testing


pytestmark = pytest.mark.skipif(not pilot.enable, reason='requires pilot')


@pytest.fixture
def traces():
    from solvcon.apps.suspension._motion_traces import MotionTraces

    pilot.RManager.instance.setUp()
    widget = MotionTraces()
    try:
        widget.resize(850, 140)
        widget.show()
        yield widget
    finally:
        testing.dispose_widget(widget)


@testing.requires_live_window
def test_channels(traces):
    t = np.arange(5., dtype='float64')
    tires = np.ones((5, 4), dtype='float64')
    contact = tires.astype('bool')
    contact[2, 1] = False
    use = tires * [.7, .8, .9, 1.1]
    use[2, 2:] = np.nan, np.inf
    motion = dict(time=t, utilization=use, contact=contact,
                  wheel_angle=tires * np.pi, slip_angle=tires * -.1,
                  slip_ratio=tires * -.03, loads=contact * 3000.,
                  fx=-tires, fy=tires, sideslip=t, yaw_rate=-t, speed=t,
                  yaw=t * .5, roll=-t * .02, pitch=t * .01,
                  rack=-.004 * t)
    record = dict(inputs=dict(time=[0, 4], drive=[0, 1], brake=[.5, 0],
                              steering=[0, np.pi]), speed=[10, 20])
    traces.set_run(motion, record)
    traces.set_time(2.)
    assert traces.minimumSizeHint().height() <= 110
    assert traces.channel.currentText() == 'Model utilization (%)'
    assert [label.text() for label in traces.legend] == [
        'FL  70.0', 'FR  Gap', 'RL  Gap', 'RR  Gap']
    image = traces.grab().toImage().scaled(traces.size())
    colors = {image.pixelColor(x, y).name()
              for x in range(90, 300) for y in range(40, 115)}
    assert '#ff7885' in colors
    # At 1.5 seconds only FL has valid endpoints on both sides.
    for x in (158, 346):
        column = [image.pixelColor(x, y) for y in range(40, 115)]
        bright = [c for c in column if c.green() > 120]
        if x == 158:
            assert len(bright) >= 4
        else:
            assert bright and all(c.red() < 100 for c in bright)
    for name, value in [('Wheel angle (deg)', '180.0'),
                        ('Lateral slip (deg)', '-5.7'),
                        ('Longitudinal slip ratio (%)', '-3.0'),
                        ('Fz (N)', '3000.0'), ('Fx (N)', '-1.0'),
                        ('Fy (N)', '1.0'), ('Sideslip (deg)', '114.6'),
                        ('Yaw rate (deg/s)', '-114.6'),
                        ('Rack travel (mm)', '-8.0'),
                        ('Steering (deg)', '90.0')]:
        traces.channel.setCurrentText(name)
        assert traces.legend[0].text().endswith('  ' + value)
    for name, value in [('Yaw (deg)', 'Model  57.3'),
                        ('Roll (deg)', 'Model  -2.3'),
                        ('Pitch (deg)', 'Model  1.1')]:
        traces.channel.setCurrentText(name)
        assert traces.legend[0].text() == value
    for name, value in [('Wheel angle (deg)', '180.0'), ('Fz (N)', '0.0'),
                        ('Lateral slip (deg)', 'Gap'),
                        ('Longitudinal slip ratio (%)', 'Gap')]:
        traces.channel.setCurrentText(name)
        assert traces.legend[1].text() == 'FR  ' + value
    traces.channel.setCurrentText('Pedals (%)')
    assert traces.legend[0].text() == 'Drive  50.0'
    assert traces.legend[1].text() == 'Brake  25.0'
    traces.channel.setCurrentText('Speed (km/h)')
    assert traces.legend[0].text() == 'Model  7.2'
    assert traces.legend[1].text() == 'Log  54.0'
    traces.set_run(dict(time=t, utilization=use), {'inputs': {'time': t}})
    assert traces.channel.count() == 1
    assert not traces.grab().isNull()


@testing.requires_live_window
def test_logged_partial_run(traces):
    raw = np.array([-.25, .25, .75, 1.25], dtype='float64')
    missing = np.array([80., np.nan, np.nan, 90.], dtype='float64')
    data = dict(wheel_speed_fl=np.array([0., 10., 20., 40.], dtype='float64'),
                wheel_speed_rr=missing,
                tire_pressure_fr=np.full(4, 205000., dtype='float64'),
                tire_temp_rl=np.full(4, 65., dtype='float64'),
                drift_angle=np.radians([-1., -2., -3., -5.]),
                z_rate=np.radians([10., 20., np.nan, 40.]))
    record = dict(logged=(raw, data))
    traces.set_run(dict(time=[0., 1.]), record)
    assert traces.channel.currentText() == 'Log wheel speed (km/h)'
    assert traces.wheel_speeds[0] == pytest.approx(18.)
    assert np.isnan(traces.wheel_speeds[1:]).all()
    _, times, speeds = traces._curves[0]
    np.testing.assert_allclose(times, [0., .25, .75, 1.])
    np.testing.assert_allclose(speeds, [18., 36., 72., 108.])
    assert np.isnan(traces._curves[3][2]).all()
    traces.set_time(1.)
    for title, wheel, text in [
            ('Log tire pressure (kPa)', 1, 'FR  205.0'),
            ('Log tire temperature (deg C)', 2, 'RL  65.0'),
            ('Drift angle (deg)', 0, 'Log  -4.0'),
            ('Device Z (deg/s)', 0, 'Log  Gap')]:
        traces.channel.setCurrentText(title)
        assert traces.legend[wheel].text() == text
        assert traces.wheel_speeds[0] == pytest.approx(108.)
    traces.set_time(0.)
    assert traces.legend[0].text() == 'Log  15.0'

    record = dict(logged=(raw, dict.fromkeys(data, missing)))
    traces.set_run(dict(time=[0., 1.]), record)
    assert not traces.channel.count()
    assert traces.wheel_speeds == [None] * 4


@testing.requires_live_window
def test_logged_gaps(traces):
    raw = np.array([.3 - .1, 1.2, 2.21, 2.4], dtype='float64')
    speeds = np.array([10., 20., 30., np.nan], dtype='float64')
    data = dict(wheel_speed_fl=speeds)
    record = dict(logged=(raw, data))
    traces.set_run(dict(time=[0., 2.6]), record)
    for time in (0., 1.21, 2.2, 2.3, 2.6):
        traces.set_time(time)
        assert traces.legend[0].text() == 'FL  Gap'
        assert np.isnan(traces.wheel_speeds[0])
    for time, speed in ((.7, 54.), (1.2, 72.), (2.21, 108.)):
        traces.set_time(time)
        assert traces.wheel_speeds[0] == pytest.approx(speed)

    traces.set_run(dict(time=[0., 1.21]), record)
    traces.set_time(1.21)
    assert traces.legend[0].text() == 'FL  Gap'
    traces.set_run(dict(time=[0., .2]), record)
    traces.set_time(.2)
    assert traces.wheel_speeds[0] == pytest.approx(36.)

    speeds[1] = np.nan
    traces.set_run(dict(time=[0., 1.]), record)
    traces.set_time(.2)
    assert traces.legend[0].text() == 'FL  36.0'
    assert traces.wheel_speeds[0] == pytest.approx(36.)


@testing.requires_live_window
def test_logged_lap_offset(traces):
    raw = np.array([100.4 - .1, 100.4, 100.5, 100.6, 101.7, 101.8],
                   dtype='float64') - 100.3
    speeds = np.array([5., np.nan, 10., 15., 20., np.nan], dtype='float64')
    record = dict(logged=(raw, dict(wheel_speed_fl=speeds)))
    traces.set_run(dict(time=[0., 1.4]), record)
    for time, speed in [(0., 18.), (.2, 36.), (.3, 54.), (1.4, 72.)]:
        traces.set_time(time)
        assert traces.legend[0].text() == f'FL  {speed:.1f}'
        assert traces.wheel_speeds[0] == pytest.approx(speed)
    for time in (2e-9, .1, .2 - 2e-9, .3 + 2e-9, 1.4 - 2e-9):
        traces.set_time(time)
        assert traces.legend[0].text() == 'FL  Gap'
        assert np.isnan(traces.wheel_speeds[0])
    times = traces._curves[0][1]
    np.testing.assert_allclose(times, [0., .1, .2, .3, .85, 1.4])
    traces.set_run(dict(time=[0., .3]), record)
    traces.set_time(.3)
    assert traces.legend[0].text() == 'FL  54.0'
    np.testing.assert_allclose(traces._curves[0][1], [0., .1, .2, .3])


@testing.requires_live_window
def test_logged_between_samples(traces):
    speeds = np.array([0., 10.], dtype='float64')
    raw = np.array([-.5, .5], dtype='float64')
    record = dict(logged=(raw, dict(wheel_speed_fl=speeds)))
    traces.set_run(dict(time=[0., .25]), record)
    assert traces.wheel_speeds[0] == pytest.approx(18.)
    traces.set_time(.25)
    assert traces.wheel_speeds[0] == pytest.approx(27.)

    raw[1] = .51
    traces.set_run(dict(time=[0., .25]), record)
    assert not traces.channel.count()
    assert traces.wheel_speeds == [None] * 4


@testing.requires_live_window
def test_seek(traces):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    t = np.linspace(0, 300, 30001, dtype='float64')
    use = np.ones((len(t), 4), dtype='float64') * (t[:, None] / 300)
    traces.set_run(dict(time=t, utilization=use), {})
    seeks = []
    traces.seeked.connect(seeks.append)
    traces.seeked.connect(traces.set_time)
    traces.set_time(150)
    assert not traces.grab().isNull()
    traces.span.setCurrentText('5 s')
    assert not traces.grab().isNull()
    assert not seeks
    QTest.mousePress(traces, Qt.MouseButton.LeftButton, pos=QPoint(60, 70))
    assert seeks == pytest.approx([147.5], abs=.02)
    QTest.mouseMove(traces, QPoint(825, 70))
    assert seeks[-1] == pytest.approx(152.5, abs=.02)
    QTest.mouseRelease(traces, Qt.MouseButton.LeftButton, pos=QPoint(825, 70))
    traces.clear()
    assert not traces.channel.count()
    assert not any(label.text() for label in traces.legend)
    assert not traces.grab().isNull()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
