# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Tests for the embedded synthetic circuit panel."""

import time

import numpy as np
import pytest

from solvcon import pilot
from tracklab import telemetry

if pilot.enable:
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _circuit
else:
    pytest.skip('Pilot unavailable', allow_module_level=True)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def snapshot(stamp):
    data = {key: 0.0 for _, key in telemetry._SCALARS}
    data.update({key: [0.0] * size
                 for _, key, size in telemetry._VECTORS})
    data.update(time=stamp, gear=1, centers=[[0.0] * 3 for _ in range(4)])
    data["tires"] = [{key: 0.0 for _, key in telemetry._TIRES}
                     for _ in range(4)]
    return data


def wait(app, condition):
    end = time.monotonic() + 5
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert condition()


@pytest.fixture
def checked(monkeypatch):
    frames = []

    def check(data, frame, setup):
        frames.append((frame, setup))

    monkeypatch.setattr(_circuit.validation, "check_publication", check)
    return frames


def test_capture_and_replay(app, monkeypatch, checked):
    setup = object()
    calls = []

    def lap(value, *, on_snapshot):
        assert value is setup
        for stamp in (0.0, telemetry.PERIOD, 2 * telemetry.PERIOD):
            on_snapshot(snapshot(stamp))
        return {"lap_time_s": 12.3456}

    monkeypatch.setattr(_circuit.circuit, "lap", lap)
    panel = _circuit.CircuitPanel(lambda: (setup, "Synthetic setup"))
    panel.replay.connect(lambda arrays, name: calls.append((arrays, name)))
    try:
        panel.run_button.click()
        wait(app, panel.replay_button.isEnabled)
        assert "12.346" in panel.message.text()
        panel.replay_button.click()
        arrays, name = calls[0]
        assert name == "Synthetic setup"
        assert list(arrays["time_s"]) == [
            0.0, telemetry.PERIOD, 2 * telemetry.PERIOD]
        assert panel.session.telemetry.summary()["captured"] == 3
        assert checked == [(i, setup) for i in range(3)]
    finally:
        panel.shutdown()
        panel.close()


def test_cancel_retry_and_shutdown(app, monkeypatch, checked):
    def lap(setup, *, on_snapshot):
        while True:
            on_snapshot(snapshot(0))
            time.sleep(0.001)

    monkeypatch.setattr(_circuit.circuit, "lap", lap)
    panel = _circuit.CircuitPanel(lambda: (object(), "Test"))
    try:
        panel.start()
        wait(app, lambda: panel.session.latest is not None)
        panel.cancel()
        wait(app, panel.run_button.isEnabled)
        assert "cancelled" in panel.message.text()
        assert not panel.replay_button.isEnabled()
        assert not panel.save_button.isEnabled()
        panel.start()
        wait(app, lambda: panel.session.latest is not None)
        panel.shutdown()
        assert not panel.session.thread.is_alive()
    finally:
        panel.shutdown()
        panel.close()


def test_factory_and_lap_errors_allow_retry(app, monkeypatch):
    def fail():
        raise ValueError("bad setup")

    panel = _circuit.CircuitPanel(fail)
    try:
        panel.start()
        assert "bad setup" in panel.message.text()
        assert panel.run_button.isEnabled()

        def lap(setup, *, on_snapshot):
            raise RuntimeError("left road")

        monkeypatch.setattr(_circuit.circuit, "lap", lap)
        panel.setup_factory = lambda: (object(), "Test")
        panel.start()
        wait(app, panel.run_button.isEnabled)
        assert "left road" in panel.message.text()
        assert not panel.replay_button.isEnabled()
        assert not panel.save_button.isEnabled()
    finally:
        panel.shutdown()
        panel.close()


def test_suspension_heat_save_and_no_overwrite(
        app, monkeypatch, tmp_path, checked):
    setup, expected = object(), object()
    label = "Setup B, front spring 1.2"
    name = [label]
    path = tmp_path / "lap.npz"
    replay = []

    def lap(value, *, on_snapshot, suspension):
        assert value is setup
        assert suspension is expected
        data = snapshot(0)
        for key in telemetry._HEAT:
            data[key] = [1.0, 2.0, 3.0, 4.0]
        data["tire_wear"] = [0.1] * 4
        data["tread_c"][0] = 25.02
        data["tire_kpa"][0] = 200.0029
        on_snapshot(data)
        return {"lap_time_s": 1.0}

    monkeypatch.setattr(_circuit.circuit, "lap", lap)
    monkeypatch.setattr(
        _circuit.QFileDialog, "getSaveFileName",
        lambda *args: (str(path), "Telemetry archives (*.npz)"))
    panel = _circuit.CircuitPanel(lambda: (setup, name[0], expected))
    panel.replay.connect(lambda arrays, title: replay.append((arrays, title)))
    try:
        panel.start()
        name[0] = "Changed"
        wait(app, panel.save_button.isEnabled)
        assert panel.session.suspension is expected
        assert label in panel.message.text()
        assert "FL 25.02 C / 200.0029 kPa" in panel.heat.text()
        panel.replay_button.click()
        assert replay[0][1] == label
        panel.save_button.click()
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["tread_c"],
                                          replay[0][0]["tread_c"])
        original = path.read_bytes()
        panel.save_button.click()
        assert "Save failed" in panel.message.text()
        assert path.read_bytes() == original
    finally:
        panel.shutdown()
        panel.close()


def test_lap_forwards_optional_suspension(monkeypatch):
    from tracklab import circuit

    setup = circuit._ROLLING
    suspension = object()
    calls = []

    def build(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("build reached")

    monkeypatch.setattr(circuit, "build", build)
    for value in (None, suspension):
        with pytest.raises(RuntimeError, match="build reached"):
            circuit.lap(setup, suspension=value)
    assert calls == [((setup,), {}), ((setup,), {"suspension": suspension})]


def test_invalid_lap_publication_blocks_export(app, monkeypatch):
    def lap(setup, *, on_snapshot):
        on_snapshot(snapshot(0))
        return {"lap_time_s": 1.0}

    def fail(data, frame, setup):
        raise ValueError("rod_error exceeds health limit")

    monkeypatch.setattr(_circuit.circuit, "lap", lap)
    monkeypatch.setattr(_circuit.validation, "check_publication", fail)
    panel = _circuit.CircuitPanel(lambda: (object(), "Test"))
    try:
        panel.start()
        wait(app, panel.run_button.isEnabled)
        assert "rod_error" in panel.message.text()
        assert not panel.replay_button.isEnabled()
        assert not panel.save_button.isEnabled()
    finally:
        panel.shutdown()
        panel.close()


def test_full_minute_capture(monkeypatch, checked):
    def lap(setup, *, on_snapshot):
        for step in range(20001):
            on_snapshot(snapshot(step * telemetry.PERIOD))
        return {"lap_time_s": 60.0}

    monkeypatch.setattr(_circuit.circuit, "lap", lap)
    session = _circuit._Lap(object(), "Full minute")
    session._run()
    assert session.summary is not None
    assert session.telemetry.summary() == {
        "captured": 20001, "retained": 20001, "overwritten": 0,
        "clock_discontinuities": 0,
    }


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
