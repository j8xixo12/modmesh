# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Replay synthetic motion with an independently sampled GPS reference."""

import numpy as np
import pytest

from solvcon import multibody, pilot, testing
from solvcon.multibody.suspension import car


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_motion_player():
    from PySide6.QtTest import QSignalSpy
    from solvcon.apps.suspension._motion import MotionPlayer

    pilot.RManager.instance.setUp()
    vm = car.VehicleModel.load('road_car')
    time = np.linspace(0, 2, 101, dtype='float64')
    wheels = np.ones((len(time), 4), dtype='float64')
    motion = dict(time=time, x=10 * time, y=time**2, speed=time + 10,
                  yaw=np.pi * time / 2, yaw_rate=time * .1,
                  sideslip=-time * .05, roll=time * .02, pitch=time * .01,
                  wheel_angle=wheels * [.2, .15, 0, 0],
                  slip_angle=wheels * .1, loads=wheels * [3200, 3100, 0, 1500],
                  fx=time[:, None] * [250, -300, 0, 400], fy=-100 * wheels,
                  utilization=wheels * [.92, 1.05, np.nan, np.nan],
                  saturation=(wheels * [1, 0, 0, 0]).astype('bool'),
                  contact=(wheels * [1, 1, 0, 1]).astype('bool'))
    record = {'inputs': {'time': [0, 2]}, 'x': [0, 21], 'y': [0, 4]}
    player = MotionPlayer()
    try:
        player.resize(820, 400)
        player.show()
        player.set_run({'motion': motion}, record, vm)
        player.set_time(1.)
        assert player.slider.value() == 50
        assert 'Yaw +90.0' in player.readout.text()
        assert 'Sideslip -2.9' in player.readout.text()
        assert player.view.fixes.at(50).x() == 10.5
        fl, fr, rl, rr = player.tires
        assert fl.bar.value() == 92
        assert '92% SAT' in fl.title.text()
        assert '105%' in fr.title.text()
        assert 'LIFT' in rl.title.text()
        assert rl.slip.angle is None
        assert fl.slip.angle == pytest.approx(np.degrees(.1))
        assert 'N/A' in rr.title.text()
        assert 'Fx  -300 N' in fr.values.text()

        distant = dict(motion, x=motion['x'] + 400)
        player.set_run({'motion': distant}, record, vm)
        player.set_time(1.)
        assert [player.map_mode.itemText(i)
                for i in range(player.map_mode.count())] == [
                    'Follow MBS', 'Follow GPS', 'Overview']
        assert player.map_mode.currentText() == 'Follow MBS'
        player.traces.channel.setCurrentText('GPS separation (m)')
        assert player.traces.legend[0].text() == 'Gap  399.5'
        assert 'GPS separation 399.50 m' in player.driver.text()
        index = next(i for i in range(player.peaks.count())
                     if 'Largest GPS separation' in player.peaks.itemText(i))
        assert player.peaks.itemData(index) == 0.

        def frame():
            return (player.timeline.index, player.slider.value(),
                    player.readout.text(), player.driver.text(),
                    player.stamp.text(),
                    [(t.title.text(), t.values.text(), t.bar.value(),
                      t.slip.angle) for t in player.tires])

        def colored_pixels(image, color, rect):
            target = {'amber': (246, 188, 99), 'model': (80, 219, 200)}
            expected = target[color]
            return [(x, y) for y in range(*rect[1])
                    for x in range(*rect[0])
                    if all(abs(a - b) <= 30 for a, b in zip(
                        image.pixelColor(x, y).getRgb()[:3], expected))]

        before = frame()
        player.map_mode.setCurrentText('Follow GPS')
        assert frame() == before
        assert player.zoom.isEnabled()
        image = player.view.grab().toImage()
        cx = image.width() // 2
        cy = (image.height() + 24) // 2
        assert colored_pixels(image, 'amber',
                              ((cx - 10, cx + 11), (cy - 10, cy + 11)))

        player.map_mode.setCurrentText('Overview')
        assert frame() == before
        assert not player.zoom.isEnabled()
        image = player.view.grab().toImage()
        left = ((0, image.width() // 2), (24, image.height()))
        right = ((image.width() // 2, image.width()), (24, image.height()))
        assert colored_pixels(image, 'amber', left)
        assert colored_pixels(image, 'model', right)

        player.set_run({'motion': motion}, {}, vm)
        assert player.map_mode.currentText() == 'Follow MBS'
        assert [player.map_mode.itemText(i)
                for i in range(player.map_mode.count())] == [
                    'Follow MBS', 'Overview']
        assert player.traces.channel.findText('GPS separation (m)') == -1
        assert player.zoom.isEnabled()
        player.set_run({'motion': motion}, record, vm)
        player.set_time(1.)
        player.zoom.setCurrentIndex(1)
        assert not player.grab().isNull()
        player.slider.setValue(25)
        assert 'Fx  +125 N' in fl.values.text()
        player.rate.setCurrentIndex(3)
        player.play.click()
        assert QSignalSpy(player.timer.timeout).wait(1000)
        assert player.slider.value() > 25
        player.play.click()
        assert not player.timer.isActive()
        player.play.click()
        player.set_run({'motion': motion}, {}, vm)
        assert not player.timer.isActive()
        assert not player.view.gps
        assert player.slider.value() == 0
        player.play.click()
        player.hide()
        assert not player.timer.isActive()
        player.show()
        player.set_time(1.96)
        player.play.click()
        assert QSignalSpy(player.play.toggled).wait(1000)
        assert player.slider.value() == 100
        assert not player.timer.isActive()
        player.clear()
        assert not player.play.isEnabled()
        assert not player.readout.text()
    finally:
        testing.dispose_widget(player)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
