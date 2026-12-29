# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Tests for embedded synthetic maneuvers."""

import dataclasses
import time

import numpy as np
import pytest

from solvcon import pilot
from tracklab import validation
from tracklab import vehicle

if pilot.enable:
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _circuit
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def wait(app, condition, timeout=60):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert condition()


def test_cases_overrides_and_invalidation(app, monkeypatch):
    user = vehicle.Setup(stations=3, scalar=True, substeps=2, schur=False,
                         abs_enabled=True, kpc=False)
    suspension = vehicle.Suspension(front_spring=1.1)
    calls = []

    def run(setup, commands, *, on_snapshot, suspension):
        calls.append((setup, suspension))
        return validation.Trace({}, {
            "end": {"time": 1.0}, "speed_range": [0., 1.],
            "min_fz": 3., "max_travel_m": 0.1, "health_failures": []})

    monkeypatch.setattr(validation, "run", run)
    panel = _circuit.CircuitPanel(
        lambda: (user, "User", suspension), maneuvers=True)
    busy = []
    panel.busy_changed.connect(busy.append)
    try:
        assert [panel.case.itemData(i) for i in range(panel.case.count())] == [
            *validation.CASES, *validation.STRESS]
        for name in ("lock", "kpc"):
            panel.case.setCurrentIndex(panel.case.findData(name))
            panel.start()
            wait(app, panel.run_button.isEnabled)
            setup, applied = calls[-1]
            expected, _ = validation.scenario(name)
            options = user.model_options()
            options.update(substeps=2, scalar=True, schur=False)
            options.update({"abs_enabled": False} if name == "lock"
                           else {"kpc": True})
            assert setup == dataclasses.replace(expected, **options)
            assert applied is suspension
            override = "ABS forced off" if name == "lock" else "KPC forced on"
            assert panel.dashboard.applied.text() == (
                f"Case: {name} ({override})")
            assert panel.session.label == f"{name}: User ({override})"
            assert panel.session.label in panel.message.text()
            assert panel.save_button.isEnabled()
        assert busy == [True, False, True, False]
        panel.case.setCurrentIndex(0)
        assert panel.session is None
        assert panel.dashboard is None
        assert not panel.save_button.isEnabled()
        assert not panel.replay_button.isEnabled()
    finally:
        panel.shutdown()
        panel.close()


def test_failed_health_check_blocks_export(app, monkeypatch):
    def run(*args, **kwargs):
        return validation.Trace({}, {"health_failures": ["rod_error"]})

    monkeypatch.setattr(validation, "run", run)
    panel = _circuit.CircuitPanel(
        lambda: (vehicle.Setup(), "User", vehicle.Suspension()),
        maneuvers=True)
    try:
        panel.start()
        wait(app, panel.run_button.isEnabled)
        assert "Health check failed: rod_error" in panel.message.text()
        assert not panel.save_button.isEnabled()
        assert not panel.replay_button.isEnabled()
    finally:
        panel.shutdown()
        panel.close()


def test_cancel_and_factory_failure(app, monkeypatch):
    def run(setup, commands, *, on_snapshot, suspension):
        while True:
            if panel.session.stop.wait(0.001):
                on_snapshot({})

    monkeypatch.setattr(validation, "run", run)
    panel = _circuit.CircuitPanel(
        lambda: (vehicle.Setup(), "User", vehicle.Suspension()),
        maneuvers=True)
    busy = []
    panel.busy_changed.connect(busy.append)
    try:
        panel.start()
        assert not panel.case.isEnabled()
        panel.invalidate()
        assert panel.session is not None
        panel.cancel()
        wait(app, panel.run_button.isEnabled)
        assert "cancelled" in panel.message.text()
        assert busy == [True, False]
        assert panel.case.isEnabled()
        panel.setup_factory = lambda: (_ for _ in ()).throw(ValueError("bad"))
        panel.start()
        assert "bad" in panel.message.text()
        assert panel.session is None
        assert not panel.save_button.isEnabled()
    finally:
        panel.shutdown()
        panel.close()


def test_failed_thread_start(app, monkeypatch):
    def fail(thread):
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(_circuit.threading.Thread, "start", fail)
    panel = _circuit.CircuitPanel(
        lambda: (vehicle.Setup(), "User", vehicle.Suspension()),
        maneuvers=True)
    busy = []
    panel.busy_changed.connect(busy.append)
    try:
        panel.start()
        assert "thread unavailable" in panel.message.text()
        assert panel.session is None
        assert panel.case.isEnabled()
        assert panel.run_button.isEnabled()
        assert busy == []
    finally:
        panel.shutdown()
        panel.close()


def test_real_native_maneuver_capture(app, monkeypatch, tmp_path):
    panel = _circuit.CircuitPanel(
        lambda: (vehicle.Setup(), "Native", vehicle.Suspension()),
        maneuvers=True)
    replay = []
    path = tmp_path / "maneuver.npz"
    monkeypatch.setattr(
        _circuit.QFileDialog, "getSaveFileName",
        lambda *args: (str(path), "Telemetry archives (*.npz)"))
    panel.replay.connect(lambda arrays, label: replay.append((arrays, label)))
    try:
        panel.case.setCurrentIndex(panel.case.findData("spin_forward"))
        panel.start()
        wait(app, panel.run_button.isEnabled, timeout=120)
        assert panel.session.summary is not None, panel.message.text()
        assert panel.session.summary["frames"] == 120
        assert "Final duration" in panel.dashboard.metrics.text()
        panel.replay_button.click()
        assert len(replay[0][0]["time_s"]) == 121
        assert "spin_forward" in replay[0][1]
        panel.save_button.click()
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["time_s"],
                                          replay[0][0]["time_s"])
    finally:
        panel.shutdown()
        panel.close()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
