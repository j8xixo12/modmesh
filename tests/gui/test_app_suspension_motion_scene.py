# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise the embedded MBS view with synthetic driving inputs."""

import numpy as np
import pytest

from solvcon import multibody, pilot, testing
from solvcon.multibody.suspension import car, free_driving


def _check_framing(pane):
    for center, step in pane.guides.directions:
        for point in (center - 3 * step, center + 1.6 * step):
            u, v = pane.widget.projectPoint(*point)[:2]
            assert 3 < u < pane.handle.width() - 3
            assert 3 < v < pane.handle.height() - 3


@pytest.mark.skipif(not pilot.enable or not multibody.HAS_MULTIBODY,
                    reason="requires pilot and multibody")
@testing.requires_live_window
def test_motion_scene():
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _scene, _view
    from solvcon.apps.suspension._motion_scene import MotionScene

    mgr = pilot.RManager.instance.setUp()
    vm = car.VehicleModel.load('road_car')
    result = free_driving.simulate(multibody, vm, [0, .1, .2, .3],
                                   [0, 0, .6, .6], [0] * 4, [0] * 4,
                                   15, ratio=15)
    main = _view.CornerView(mgr)
    main.open("Vehicle")
    active = main.subwin
    camera = main.main_state()
    scene = MotionScene(mgr)
    pane = scene.pane

    def pixels(image):
        image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        return np.frombuffer(image.bits(), dtype='uint8').reshape(
            image.height(), image.width(), 4)[:, :, :3].copy()

    try:
        scene.resize(290, 215)
        scene.set_run(result)
        scene.top.click()
        QApplication.processEvents()
        np.testing.assert_allclose(pane.state().up, [0., 1., 0.], atol=1.e-6)
        assert mgr.mdiArea.activeSubWindow() == active
        assert scene.width() <= 290 and scene.height() <= 215
        assert pane.guides.geometry() == pane.handle.rect()
        before = pixels(pane.handle.grabFramebuffer())
        assert np.std(before) > 15
        scene.set_time(.291)
        assert scene.index == len(result['poses']) - 1
        assert scene.yaw == pytest.approx(np.interp(
            .291, result['motion']['time'], result['motion']['yaw']))
        scene.set_time(.3)
        for angle in result['motion']['wheel_angle'][-1, :2]:
            assert f"{np.degrees(angle):+.2f}" in scene.angles.text()

        # Turn past 90 degrees to catch guides flipped toward world +x.
        result['motion']['yaw'][-1] = 2.
        scene.set_time(.3)
        QApplication.processEvents()
        after = pixels(pane.handle.grabFramebuffer())
        assert np.mean(before != after) > .02
        rgb = pixels(pane.handle.grab().toImage())
        y, x = np.where(np.all(rgb == [255, 191, 0], axis=2))
        yaw = _scene.rotation([np.cos(1.), 0, 0, np.sin(1.)])
        pose = _scene.vehicle_view_pose(result['poses'][-1])
        for geometry, (center, step) in zip(scene.geometries,
                                            pane.guides.directions):
            suffix = geometry.suffix
            wheel = scene.view.model_of('wheel' + suffix)
            assert wheel is not None
            np.testing.assert_allclose(center, wheel[:3, 3], atol=.001)
            upright = _scene.rotation(pose['upright' + suffix][1])
            np.testing.assert_allclose(wheel[:3, :3], yaw @ upright,
                                       atol=1e-6)
            assert step[0] < 0 < step[1]
            for point in (center, center - 2 * step):
                xy = pane.widget.projectPoint(*point)[:2]
                scale = pane.handle.devicePixelRatioF()
                u, v = np.array(xy, dtype='float64') * scale
                assert np.min(np.hypot(x - u, y - v)) < 3
        assert len(pane.guides.directions) == 2
        assert not scene.slip.isChecked()
        motion = result['motion']
        motion['patch_angle'][-1] = [.48, -.54, -.50, 2.59]
        motion['force_slip_angle'][-1] = 0
        scene.slip.click()
        assert len(pane.guides.directions) == 4
        pink = [251, 133, 189]

        def check_guides():
            QApplication.processEvents()
            rgb = pixels(pane.handle.grab().toImage())
            scale = pane.handle.devicePixelRatioF()
            for j, geometry in enumerate(scene.geometries):
                wheel = scene.view.model_of('wheel' + geometry.suffix)
                assert wheel is not None
                center = wheel[:3, 3]
                radius = geometry.model.wheel_radius * _scene.MM
                heading = scene.yaw + motion['wheel_angle'][-1, j]
                for angle, color in ((heading, [255, 191, 0]),
                                     (heading + motion['patch_angle'][-1, j],
                                      pink)):
                    step = radius * np.array(
                        [np.cos(angle), np.sin(angle), 0], dtype='float64')
                    point = center + (-2.5 if j < 2 else 1.35) * step
                    xy = pane.widget.projectPoint(*point)[:2]
                    u, v = np.array(xy, dtype='float64') * scale
                    y, x = np.where(np.all(rgb == color, axis=2))
                    assert np.min(np.hypot(x - u, y - v)) < 3

        check_guides()
        top = pane.state()
        scene.iso.click()
        assert not np.allclose(top.position, pane.state().position)
        scene.resize(480, 300)
        QApplication.processEvents()
        assert pane.guides.geometry() == pane.handle.rect()
        check_guides()

        # At some headings the near rear guide projects beyond the body.
        original = motion['yaw'][-1]
        for angle in np.arange(0, 360, 15, dtype='float64'):
            motion['yaw'][-1] = np.radians(angle)
            scene.set_time(.3)
            _check_framing(pane)
        motion['yaw'][-1] = original
        scene.set_time(.3)

        def no_pink():
            QApplication.processEvents()
            rgb = pixels(pane.handle.grab().toImage())
            assert not np.any(np.all(rgb == pink, axis=2))
            assert np.any(np.all(rgb == [255, 191, 0], axis=2))

        scene.slip.click()
        assert len(pane.guides.directions) == 2
        no_pink()
        scene.slip.click()
        motion['patch_angle'][0, :2] = [np.nan, np.inf]
        motion['loads'][0, 2] = 0
        motion['contact'][0, 3] = False
        scene.set_time(0.)
        no_pink()
        scene.set_time(.3)
        scene.clear()
        scene.clear()
        scene.set_time(.2)
        assert scene.isHidden() and not pane.guides.directions
        assert scene.view.model_of('wheel_fl') is None
        shell = (np.array([[0, 0, 800], [500, 0, 800], [0, 500, 800]],
                          dtype='float32'),
                 np.array([[0, 0, 1]] * 3, dtype='float32'),
                 np.array([[0, 1, 2]], dtype='uint32'))
        scene.set_run(result, shell)
        no_pink()
        scene.set_time(.3)
        body = scene.view.model_of(scene.view.SHELL)
        assert body is not None
        chassis = _scene.rotation(result['poses'][-1]['chassis'][1])
        np.testing.assert_allclose(body[:3, :3], yaw @ chassis, atol=1e-6)
        del motion['patch_angle']
        scene.set_run(result)
        scene.set_time(.3)
        no_pink()
        assert "schematic" in scene.body.toolTip()
        assert scene.pane.shell is not shell
        assert scene.view.model_of(scene.view.SHELL) is not None
        scene.body.click()
        assert not scene.view.body_visible
        scene.set_time(.1)
        assert mgr.mdiArea.activeSubWindow() == active
        state = main.main_state()
        assert state is not None and camera is not None
        np.testing.assert_allclose(state.position, camera.position)
        scene.close()
    finally:
        testing.dispose_widget(scene)
        main.close()
    QTest.qWait(300)
    assert not scene.view.is_open


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
