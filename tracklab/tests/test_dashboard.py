"""Check dashboard rendering and joydev handoff without physical devices."""

import math
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tracklab import dashboard  # noqa: E402


@pytest.fixture
def window(monkeypatch, request):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Dashboard rendering requires the offscreen Qt platform")
    session = dashboard._Session(None, getattr(request, "param", None))
    view = dashboard.Dashboard(session)
    view.show()
    app.processEvents()
    try:
        yield view, session
    finally:
        view.close()


def snapshot(yaw=0.0, speed=10.0):
    return dict(position=[40, 0, 0.5], rpy=[0, 0, yaw], speed=speed,
                rpm=4321.0, gear=2, steer=math.pi / 6, time=1.5,
                fz=[2400, 2600, 2200, 2100], brake_torque=[-13, -12, 0, 0],
                slip_x=[0.125, -0.25, 0, 0])


def test_offscreen_telemetry_and_heading(window):
    view, session = window
    view.refresh(now=session.started + 0.1)
    assert view.status.text().startswith("WAITING")
    session.latest = (10.0, snapshot(speed=8.0))
    session.latest = (10.1, snapshot())
    view.refresh(now=10.1)
    assert view.status.text().startswith("LIVE")
    assert [label.text() for label in view.gauges] == [
        "36.0 km/h", "4321 rpm", "2", "+30.0 deg",
    ]
    assert [label.text() for label in view.wheels[0]] == [
        "2.40", "13", "+0.125",
    ]
    assert [label.text() for label in view.wheels[1]] == [
        "2.60", "12", "-0.250",
    ]
    assert view.tachometer.value() == 4321

    image = view.map.grab().toImage()
    scale = min(view.map.width() / 166, view.map.height() / 86)
    x = view.map.width() // 2
    y = round(view.map.height() / 2 + 32 * scale)
    accent = QColor("#56e8c5")
    assert image.pixelColor(x + 6, y) == accent
    assert image.pixelColor(x, y - 6) != accent
    session.latest = (10.2, snapshot(yaw=math.pi / 2))
    view.refresh(now=10.2)
    image = view.map.grab().toImage()
    assert image.pixelColor(x + 6, y) != accent
    assert image.pixelColor(x, y - 6) == accent
    assert "Heading 90.0 deg" in view.pose_text.text()


def test_stale_and_fault_keep_last_good_readings(window):
    view, session = window
    view.refresh(now=session.started + 1)
    assert view.status.text().startswith("STALE")
    session.latest = (10.0, snapshot())
    view.refresh(now=11.0)
    assert view.status.text().startswith("STALE")
    assert view.gauges[0].text() == "36.0 km/h"

    session.latest = (11.1, snapshot(speed=math.nan))
    view.refresh(now=11.1)
    assert view.status.text().startswith("FAULT")
    assert view.gauges[0].text() == "36.0 km/h"
    assert session.stop.is_set()


def test_offscreen_launch_requires_finite_run(window, capsys):
    with pytest.raises(SystemExit) as fault:
        dashboard.main([])
    assert fault.value.code == 2
    assert "--duration" in capsys.readouterr().err


@pytest.mark.parametrize(
    "window", [{"joystick": {}, "force_feedback": {"enabled": True}}],
    indirect=True,
)
def test_joydev_worker_disables_ff_and_cleans_up_on_close(window, monkeypatch):
    view, session = window
    entered, cleaned = Event(), Event()
    options = {}

    def run_live(**kwargs):
        options.update(kwargs)
        publish = kwargs["on_status"]
        try:
            publish(SimpleNamespace(snapshot=snapshot()))
            entered.set()
            session.stop.wait(2)
            publish(SimpleNamespace(snapshot=snapshot(speed=11.0)))
        except Exception as exc:
            return SimpleNamespace(reason="error", error=str(exc))
        finally:
            cleaned.set()
        return SimpleNamespace(reason="duration")

    monkeypatch.setattr(dashboard.live, "run_live", run_live)
    session.thread.start()
    try:
        assert entered.wait(2)
        assert options["enable_ff"] is False
        assert options["config"] is session.config
        assert options["setup"].road == "circuit"
        view.refresh(now=session.latest[0])
        assert view.status.text().startswith("LIVE")
    finally:
        view.close()
        session.thread.join(2)
    assert cleaned.is_set()
    assert not session.thread.is_alive()
    assert session.result is None
    assert session.latest[1]["speed"] == 10.0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
