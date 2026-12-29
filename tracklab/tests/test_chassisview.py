"""Exercise the dashboard chassis panel with synthetic offscreen snapshots."""

import math
from itertools import combinations
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tracklab.dashboard import Dashboard  # noqa: E402


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Chassis rendering requires the offscreen Qt platform")
    session = SimpleNamespace(config=None, duration=None, started=0.0,
                              latest=None, result=None, stop=Event())
    view = Dashboard(session)
    view.resize(1280, 800)
    view.show()
    view.timer.stop()
    app.processEvents()
    try:
        yield view
    finally:
        view.close()


def _snapshot():
    return dict(
        position=[32, -8, 0.5], rpy=[0, 0, 0], time=1.5, speed=11,
        rpm=4200, gear=2, steer=0.0, brake_torque=[0] * 4, slip_x=[0] * 4,
        centers=[[33.15, -7.29, 0.30], [33.15, -8.71, 0.30],
                 [30.84, -7.27, 0.30], [30.84, -8.73, 0.30]],
        heading=[0] * 4, travel=[0.018, -0.010, 0.0, 0.003],
        fz=[2500, 3400, 2200, 2000],
    )


def _render(window, sample):
    window.session.latest = (10.0, sample)
    window.refresh(now=10.0)
    assert window.status.text().startswith("LIVE")
    return window.chassis.scene.grab().toImage()


def test_live_chassis_fits_and_renders_on_dashboard(window):
    chassis = window.chassis
    assert window.size().toTuple() == (1280, 800)
    assert window.map.mapTo(window, window.map.rect().topRight()).x() < (
        chassis.mapTo(window, chassis.rect().topLeft()).x())
    assert window.rect().contains(
        chassis.mapTo(window, chassis.rect().bottomRight()))
    last_value = window.wheels[-1][-1]
    assert window.rect().contains(
        last_value.mapTo(window, last_value.rect().bottomRight()))

    waiting = chassis.scene.grab().toImage()
    image = _render(window, _snapshot())
    assert image != waiting
    colors = {
        image.pixelColor(x, y).name()
        for x in range(image.width()) for y in range(image.height())
    }
    assert {"#87b4ca", "#56e8c5", "#e2b174"} <= colors
    assert [label.text() for label, _ in chassis.readouts] == [
        "+18 / 2.50", "-10 / 3.40", "+0 / 2.20", "+3 / 2.00",
    ]
    assert [bar.value() for _, bar in chassis.readouts] == [
        2500, 3400, 2200, 2000,
    ]


def test_scene_responds_to_each_pose_input_and_ignores_translation(window):
    baseline = _render(window, _snapshot())
    sample = _snapshot()
    sample["position"][0] += 32
    for center in sample["centers"]:
        center[0] += 32
    assert _render(window, sample) == baseline

    for axis, name in enumerate(("Roll", "Pitch", "Yaw")):
        sample = _snapshot()
        sample["rpy"][axis] = math.radians(12)
        assert _render(window, sample) != baseline
        assert f"{name} +12.0" in window.chassis.attitude.text()

    sample = _snapshot()
    sample["heading"][1] = math.radians(25)
    assert _render(window, sample) != baseline
    sample = _snapshot()
    sample["centers"][1][2] += 0.045
    assert _render(window, sample) != baseline


def test_orbit_reset_and_body_visibility(window):
    baseline = _render(window, _snapshot())
    chassis = window.chassis
    scene = chassis.scene
    assert chassis.body_visible.isVisible()
    assert chassis.body_visible.isChecked()
    assert window.rect().contains(
        chassis.body_visible.mapTo(window, chassis.body_visible.rect()
                                   .bottomRight()))

    start = scene.rect().center()
    QTest.mousePress(scene, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(scene, start + QPoint(80, 30))
    QTest.mouseRelease(scene, Qt.MouseButton.LeftButton,
                       pos=start + QPoint(80, 30))
    assert scene.grab().toImage() != baseline
    QTest.mouseDClick(scene, Qt.MouseButton.LeftButton, pos=start)
    assert scene.grab().toImage() == baseline

    chassis.body_visible.click()
    hidden = scene.grab().toImage()
    assert hidden != baseline
    colors = {
        hidden.pixelColor(x, y).name()
        for x in range(hidden.width()) for y in range(hidden.height())
    }
    assert {"#56e8c5", "#e2b174"} <= colors
    chassis.body_visible.click()
    assert scene.grab().toImage() == baseline


def test_hidden_body_labels_track_the_same_sample(window):
    scene = window.chassis.scene
    sample = _snapshot()
    with_body = _render(window, sample)
    assert with_body.pixelColor(2, 2).name() == "#18232e"
    window.chassis.body_visible.click()
    hidden = scene.grab().toImage()
    for i in range(4):
        changed = _snapshot()
        changed["fz"][i] = 0
        assert _render(window, changed) != hidden
    sample["fz"][0] = None
    sample["centers"][2] = [math.nan] * 3
    window.chassis.set_snapshot(sample)
    labels = scene.labels(lambda v: QPointF(v[0], v[1]))
    assert {text for text, _, _ in labels} == {
        "FL  -- kN", "FR  3.40 kN", "RR  2.00 kN"}
    assert _render(window, _snapshot()) == hidden
    window.session.latest = (10.0, sample)
    window.refresh(now=10.0)
    assert window.status.text().startswith("FAULT")
    assert scene.grab().toImage() == hidden


@pytest.mark.parametrize("size", [(295, 195), (372, 212), (565, 535)])
def test_projected_wheel_labels_fit_even_when_centers_coincide(window, size):
    from solvcon.pilot.visual import _chassis

    scene = _chassis._Scene(("FL", "FR", "RL", "RR"))
    scene.resize(*size)
    scene.wheels = tuple(_chassis._wheels(_snapshot()))
    for angle in range(0, 360, 15):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for pitch in (-1, 0, 1):
            def project(v):
                x, y, _ = v
                return QPointF(size[0] / 2 + 34 * (c * x - s * y),
                               size[1] / 2 + 34 * pitch * (s * x + c * y))

            rows = scene.labels(project)
            assert len(rows) == 4
            boxes = [box for _, _, box in rows]
            assert all(QRectF(scene.rect()).contains(b) for b in boxes)
            assert not any(a.intersects(b) for a, b in combinations(boxes, 2))
            for text, center, box in rows:
                width = scene.fontMetrics().horizontalAdvance(text)
                assert width < box.width()
                assert all(not b.contains(center) for b in boxes)


def test_incomplete_wheel_data_clears_missing_readings(window):
    sample = _snapshot()
    complete = _render(window, sample)
    sample = _snapshot()
    sample["centers"][1] = [0.0, 0.0, math.nan]
    sample["heading"][3] = None
    del sample["travel"]
    partial = _render(window, sample)
    assert partial != complete
    assert window.chassis.readouts[1][0].text() == "-- / 3.40"
    assert window.chassis.key.text() == "Wheel pose incomplete"

    del sample["heading"], sample["centers"]
    assert _render(window, sample) != partial
    sample["rpy"] = [None, None, 0.0]
    _render(window, sample)
    assert "Roll --" in window.chassis.attitude.text()
    assert window.failure is None


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
