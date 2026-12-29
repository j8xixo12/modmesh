# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Exercise the in-process research car with synthetic inputs only."""

import dataclasses
from unittest import mock

import numpy as np
import pytest

from solvcon import pilot

if pilot.enable:
    from PySide6.QtCore import QEvent, QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from solvcon.apps.suspension import _simresult
    from solvcon.apps.suspension import _tracklab
    from tracklab import fixed
    from tracklab import paired
    from tracklab import validation
    from tracklab import vehicle
    from tracklab.tools import private_replay
else:
    pytest.skip("Pilot unavailable", allow_module_level=True)


@pytest.fixture
def panel(monkeypatch):
    app = QApplication.instance() or QApplication([])
    warning = mock.Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    widget = _tracklab.TrackPanel()
    try:
        yield widget
        warning.assert_not_called()
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def finish(panel, source):
    assert panel.busy
    assert not panel.models.bar.isEnabled()
    assert not panel.back.isEnabled()
    loop = QEventLoop()
    timeout = QTimer(loop)
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    timeout.start(60000)
    source.busy_changed.connect(loop.quit)
    try:
        loop.exec()
    finally:
        source.busy_changed.disconnect(loop.quit)
    assert not panel.busy
    assert panel.models.bar.isEnabled()
    assert panel.back.isEnabled()


def compare(panel):
    panel.tune.compare.click()
    assert not panel.inspect_a.isEnabled()
    assert not panel.inspect_b.isEnabled()
    finish(panel, panel.tune)
    assert panel.tune.save.isEnabled(), panel.tune.status.text()
    assert panel.inspect_a.isEnabled() and panel.inspect_b.isEnabled()
    return panel.tune.captures


def test_model_and_driver_identity_control_reuse(panel, monkeypatch):
    tune = panel.tune
    a, b = compare(panel)
    assert tune.view.channel.count() == 22
    assert a.model == b.model == vehicle.Setup()
    tune.fields["rear_bar"].setValue(100)
    assert not tune.save.isEnabled()
    cached, same = compare(panel)
    assert cached is a
    assert same.suspension == paired.BASE
    same_data = same.telemetry.arrays()
    for key, left in a.telemetry.arrays().items():
        np.testing.assert_array_equal(left, same_data[key])

    panel.models.thermal.click()
    assert not panel.inspect_a.isEnabled()
    heated, _ = compare(panel)
    assert heated is not a
    assert heated.model.thermal
    assert tune.view.channel.count() == 46
    panel.inspect_a.click()
    assert 'tread_c' in panel.viewer.result
    panel.tabs.setCurrentIndex(0)
    local = dataclasses.replace(fixed.demo(), group=1)
    load = mock.Mock(return_value=(local,))
    monkeypatch.setattr(fixed, "load", load)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *args: "synthetic")
    protect = mock.Mock()
    monkeypatch.setattr(private_replay, "protect", protect)
    panel.local.click()
    protect.assert_called_once_with()
    load.assert_called_once_with("synthetic")
    assert tune.captures is panel.viewer is None
    assert panel.demo.isEnabled() and not panel.inspect_a.isEnabled()
    assert tune.view.channel.count() == 22
    panel.demo.click()
    assert tune.windows == (fixed.demo(),)
    assert not panel.demo.isEnabled()


def test_restored_native_pair_updates_all_pages(panel, monkeypatch, tmp_path):
    controls = panel.models
    controls.profile.setCurrentText("Cup")
    controls.law.setCurrentText(vehicle.LAWS["alternate"])
    controls.stations.setCurrentIndex(1)
    controls.thermal.click()
    controls.spins["tire_c"].setValue(47.5)
    controls.spins["cold_kpa"].setValue(215)
    controls.flags["effective_radius"].click()
    controls.flags["rim"].click()
    tune = panel.tune
    tune.fields["front_damper"].setValue(96)
    model = vehicle.Setup(
        profile="cup", stations=3, thermal=True, tire_c=47.5, cold_kpa=215,
        effective_radius=True, rim=True, dry_compound=True, alternate=True)
    a, b = compare(panel)
    assert a.model == b.model == model
    assert b.suspension == vehicle.Suspension(front_damper=0.96, rear_bar=1.25)
    tune.view.slider.setValue(785)
    panel.inspect_b.click()
    assert panel.tabs.currentIndex() == panel.replay_index
    assert not panel.viewer.isWindow()
    assert panel.viewer.timeline.index == 785
    assert "B / Cup / Dry cross-slip / 3 pt / thermal" in panel.title.text()
    expected = b.telemetry.arrays()
    for key in validation.THERMAL_LIMIT:
        np.testing.assert_array_equal(panel.viewer.result[key], expected[key])
    panel.tabs.setCurrentIndex(0)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    tune.save.click()
    folder, = tmp_path.iterdir()
    assert {p.name for p in folder.iterdir()} == {
        "A.npz", "B.npz", "pair.json"}
    controls.reset.click()
    tune.fields["front_damper"].setValue(100)
    assert panel.viewer is None and not tune.save.isEnabled()
    assert controls.model == tune.model == vehicle.Setup()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *args: str(folder))
    protect = mock.Mock()
    monkeypatch.setattr(private_replay, "protect", protect)
    tune.restore.click()
    finish(panel, tune)
    protect.assert_called_once_with()
    assert tune.save.isEnabled(), tune.status.text()
    assert controls.model == tune.model == model
    assert controls.law.currentData() == "alternate"
    assert panel.bench.heat_rig.count() == len(vehicle.LAWS)
    assert "Cup / Dry cross-slip / 3 pt / thermal" in tune.caption.text()
    assert all(s["stations"] == 1 for s in panel.bench._tires.values())
    assert tune.suspension() == b.suspension
    assert tune.captures[0] is not a
    actual = tune.captures[1].telemetry.arrays()
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    panel.suspension.setCurrentIndex(1)
    setup, _, rates = panel._drive_setup()
    assert setup.model_options() == model.model_options()
    assert rates == b.suspension
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *args: (str(folder / "A.npz"), ""))
    panel.open_npz.click()
    assert protect.call_count == 2
    assert "A.npz" in panel.title.text()
    np.testing.assert_array_equal(panel.viewer.result["tire_kpa"],
                                  a.telemetry.arrays()["tire_kpa"])


def test_dump_protection_failure_precedes_any_read(panel, monkeypatch):
    guard = mock.Mock(side_effect=RuntimeError("cannot protect"))
    monkeypatch.setattr(private_replay, "protect", guard)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *args: "unread")
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *args: ("unread.npz", ""))
    warning = mock.Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    read = mock.Mock()
    monkeypatch.setattr(fixed, "load", read)
    monkeypatch.setattr(_simresult, "load", read)
    original = panel.tune.windows
    panel.local.click()
    panel.open_npz.click()
    panel.tune.restore.click()
    assert guard.call_count == 3
    read.assert_not_called()
    assert warning.call_count == 2
    assert "cannot protect" in panel.tune.status.text()
    assert panel.tune.windows is original
    assert panel.viewer is panel.tune.job is None


def test_drive_uses_selected_solver_and_invalidates_results(panel):
    tabs = panel.tabs
    tabs.setCurrentIndex(next(i for i in range(tabs.count())
                              if tabs.tabText(i) == "Drive"))
    panel.models.thermal.click()
    panel.models.law.setCurrentText(vehicle.LAWS["dry"])
    panel.suspension.setCurrentIndex(1)
    panel.wheels.setCurrentIndex(1)
    panel.solver.setCurrentText("Dense")
    drive = panel.maneuvers
    drive.case.setCurrentText("turn")
    drive.run_button.click()
    assert not panel.runs.isTabEnabled(1)
    finish(panel, drive)
    assert drive.save_button.isEnabled(), drive.message.text()
    assert not drive.session.setup.schur and not drive.session.setup.scalar
    assert drive.session.suspension == paired.REAR_BAR
    drive.replay_button.click()
    assert "turn: B / Hybrid / Dry peak / 1 pt / thermal" in panel.title.text()
    assert "1 ms / Explicit bodies / Dense" in panel.title.text()
    assert panel.viewer.timeline.count == 451
    assert panel.viewer.result["tread_c"].shape == (451, 4)
    panel.tune.fields["rear_bar"].setValue(120)
    assert drive.session is panel.viewer is None
    assert not drive.save_button.isEnabled()
    assert not drive.replay_button.isEnabled()


def test_cancel_and_retry_keep_the_changed_settings(panel):
    tune = panel.tune
    tune.method.setCurrentIndex(tune.method.findData("verify"))
    tune.fields["rear_bar"].setValue(135)
    tune.compare.click()
    assert not panel.local.isEnabled()
    tune.cancel.click()
    finish(panel, tune)
    assert "cancelled" in tune.status.text()
    assert not panel.inspect_b.isEnabled()
    assert panel.local.isEnabled()
    tune.method.setCurrentIndex(0)
    _, b = compare(panel)
    assert b.suspension.rear_bar == 1.35


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
