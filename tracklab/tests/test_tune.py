"""Exercise the tuning frontend without personal inputs or device access."""

from dataclasses import replace
import json

import numpy as np
import pytest

from tracklab import fixed, paired
from tracklab.tools import tune


@pytest.mark.parametrize("opts", [
    ["--rear-bar", "NaN"], ["--front-spring", "0"],
    ["--window", "2"], ["--window", "-1"], ["--verify", "--reference"],
])
def test_no_run_when_controls_or_index_are_invalid(tmp_path, opts):
    target = tmp_path / "output"
    with pytest.raises(SystemExit) as info:
        tune.main([*opts, "--save", str(target)])
    assert info.value.code == 2
    assert not target.exists()


def test_refuse_private_inputs_if_dump_protection_fails(monkeypatch):
    def deny():
        raise RuntimeError("could not disable process dumps")

    monkeypatch.setattr(tune.private_replay, "protect", deny)
    monkeypatch.setattr(fixed, "load", lambda p: pytest.fail("opened inputs"))
    with pytest.raises(SystemExit) as info:
        tune.main(["--inputs", "unread"])
    assert info.value.code == 2


def test_cli_changes_only_requested_rates(tmp_path):
    target = tmp_path / "private"
    assert tune.main(["--front-spring", "1.60", "--save", str(target)]) == 0
    data = json.loads((target / "pair.json").read_text())
    assert data["source"] == "synthetic"
    assert data["factors"]["B"] == dict(data["factors"]["A"], front_spring=1.6)
    key = "front_peak_travel_mm"
    assert data["B"][key] < data["A"][key]
    assert data["B_minus_A"][key] == data["B"][key] - data["A"][key]
    assert data["verification"] is None
    with np.load(target / "A.npz", allow_pickle=False) as a, \
            np.load(target / "B.npz", allow_pickle=False) as b:
        for key in ("time_s", "brake", "gear", "throttle", "steer_rad",
                    "clutch"):
            np.testing.assert_array_equal(a[key], b[key])
    with pytest.raises(SystemExit) as info:
        tune.main(["--save", str(target)])
    assert info.value.code == 2
    assert json.loads((target / "pair.json").read_text()) == data


def test_failed_verification_keeps_the_cli_output(tmp_path, monkeypatch):
    def failed(window, factors):
        return paired.pair(window, factors), dict(
            passed=False, failures=["3_vs_24 B: abs_mode"])

    monkeypatch.setattr(paired, "verified_pair", failed)
    target = tmp_path / "failed"
    assert tune.main(["--verify", "--save", str(target)]) == 1
    data = json.loads((target / "pair.json").read_text())
    assert data["verification"]["passed"] is False
    assert data["verification"]["failures"] == ["3_vs_24 B: abs_mode"]


@pytest.fixture
def panel():
    pytest.importorskip("PySide6")
    from tracklab.tools import tune_window as ui
    app = ui.QApplication.instance() or ui.QApplication([])
    demo = fixed.demo()
    widget = ui.TuningWindow((replace(demo, group=1),
                              replace(demo, group=2, speed_m_s=23)))
    widget.resize(1000, 650)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()
    if widget.job:
        widget.job.wait()
    app.processEvents()


def _run(panel):
    from PySide6.QtWidgets import QApplication
    panel.compare.click()
    assert panel.job and not panel.save.isEnabled()
    assert panel.job.wait(30000)
    QApplication.processEvents()
    assert panel.job is None, panel.status.text()


def test_percent_edits_are_applied_as_a_whole(panel):
    from PySide6.QtCore import QLocale, Qt
    from PySide6.QtTest import QTest

    def enter(field, text):
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, text)
        QTest.keyClick(field, Qt.Key.Key_Return)

    for key, minimum in (("front_spring", 0.01), ("rear_damper", 0),
                         ("front_bar", 0)):
        field = panel.fields[key]
        field.setLocale(QLocale.c())
        enter(field, "225.15")
        assert getattr(panel.suspension(), key) == 2.2515
        for invalid in ("-10", "41.537", "1e-5", "nan", "inf", "1,1"):
            enter(field, invalid)
            assert field.value() == 225.15
        enter(field, "0")
        assert field.value() == (225.15 if minimum else 0)
        enter(field, str(minimum))
        assert field.value() == minimum
        enter(field, "12345.67")
        assert getattr(panel.suspension(), key) == 123.4567


def test_alignment_signs_profile_and_presets(panel):
    from PySide6.QtCore import QLocale, Qt
    from PySide6.QtTest import QTest
    from tracklab.vehicle import ALIGNMENT_LIMITS, Setup

    editor = panel.alignment
    panel.edits.setCurrentWidget(editor)
    assert editor.values() == dict.fromkeys(ALIGNMENT_LIMITS, 0)
    for key, field in editor.fields.items():
        assert field.decimals() == 2
        assert (field.minimum(), field.maximum()) == ALIGNMENT_LIMITS[key]
    field = editor.fields["front_camber"]
    field.setLocale(QLocale.c())
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "-0.25")
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert panel.suspension().front_camber == -0.25
    assert panel.preset.currentText() == "Custom"
    baseline, result = editor._angles["front_camber"]
    assert (baseline.text(), result.text()) == ("-2.00", "-2.25")
    panel.set_model(Setup(profile="street"))
    assert (baseline.text(), result.text()) == ("-0.80", "-1.05")
    field.setValue(0.30)
    assert field.text() == "+0.30"
    panel.preset.activated.emit(1)
    assert panel.suspension() == paired.FRONT_SPRING
    assert (baseline.text(), result.text()) == ("-0.80", "-0.80")


def test_gui_reuses_only_the_matching_launch_and_marks_pending_edits(panel):
    assert panel._values()[1] == paired.REAR_BAR
    _run(panel)
    assert panel.save.isEnabled()
    baseline = panel.captures[0]
    panel.view.slider.setValue(402)
    panel.preset.activated.emit(2)
    assert panel._values()[1] == paired.BASE
    assert not panel.save.isEnabled() and not panel.view.isEnabled()
    _run(panel)
    assert panel.captures[0] is baseline
    assert panel.view.slider.value() == 402
    assert "B-A +0.000" in panel.view.readout.text()
    panel.source.setCurrentIndex(1)
    panel.fields["rear_damper"].setValue(120)
    assert panel.preset.currentText() == "Custom"
    _run(panel)
    assert panel.captures[0] is not baseline
    assert panel.captures[0].window.speed_m_s == 23
    assert panel.captures[1].suspension == paired.Suspension(rear_damper=1.2)


def test_failed_solver_does_not_enable_an_export(panel, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("invalid run")

    monkeypatch.setattr(paired, "replay", fail)
    _run(panel)
    assert "invalid run" in panel.status.text()
    assert not panel.save.isEnabled() and panel.captures is None
    assert panel.compare.isEnabled()


def test_edit_during_run_cannot_relabel_the_finished_comparison(panel):
    from PySide6.QtWidgets import QApplication
    panel.compare.click()
    panel.alignment.fields["rear_toe"].setValue(-0.20)
    assert panel.job.wait(30000)
    QApplication.processEvents()
    assert panel.captures[1].suspension == paired.REAR_BAR
    assert panel.applied[1] == paired.REAR_BAR
    assert not panel.save.isEnabled() and not panel.view.isEnabled()
    panel.alignment.fields["rear_toe"].setValue(0)
    assert panel.save.isEnabled() and panel.view.isEnabled()


def test_gui_marks_failed_numerics_and_clears_on_next_run(panel, monkeypatch):
    def failed(window, factors, **kwargs):
        return paired.pair(window, factors), dict(
            passed=False, failures=["12_vs_24 B: abs_mode"])

    monkeypatch.setattr(paired, "verified_pair", failed)
    panel.method.setCurrentIndex(panel.method.findData("verify"))
    _run(panel)
    assert "abs_mode" in panel.status.text()
    assert panel.status.property("verdict") == "fail"
    assert panel.save.isEnabled()
    panel.method.setCurrentIndex(panel.method.findData(3))
    assert not panel.save.isEnabled()
    _run(panel)
    assert panel.status.property("verdict") == ""
    assert panel.verification is None


def test_explicit_reference_can_be_cancelled_on_close(panel):
    from PySide6.QtWidgets import QApplication
    panel.method.setCurrentIndex(panel.method.findData(24))
    panel.compare.click()
    assert panel.job is not None
    panel.close()
    assert panel.job.wait(5000)
    QApplication.processEvents()
    assert panel.job is None and panel.captures is None
    assert not panel.isVisible()


def test_cancel_restores_controls_without_relabeling_previous_results(panel):
    from PySide6.QtWidgets import QApplication
    _run(panel)
    saved = panel.captures
    panel.fields["front_damper"].setValue(110)
    panel.method.setCurrentIndex(panel.method.findData("verify"))
    panel.compare.click()
    assert panel.cancel.isVisible() and not panel.save.isVisible()
    assert not any(cell.isVisible() for cells in panel.cells.values()
                   for cell in cells)
    panel.cancel.click()
    assert not panel.cancel.isEnabled()
    assert panel.job.wait(5000)
    QApplication.processEvents()
    assert panel.isVisible() and panel.compare.isEnabled()
    assert "cancelled" in panel.status.text()
    assert panel.captures is saved
    assert panel.fields["front_damper"].value() == 110
    assert not panel.save.isEnabled() and not panel.view.isEnabled()
    panel.method.setCurrentIndex(panel.method.findData(3))
    panel.fields["front_damper"].setValue(100)
    assert panel.save.isEnabled() and panel.view.isEnabled()
    panel.fields["front_damper"].setValue(110)
    _run(panel)
    assert panel.captures[1].suspension.front_damper == 1.1
    assert panel.save.isEnabled() and not panel.cancel.isVisible()


def test_input_plot_shares_cursor_scale_and_pending_state(panel):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    _run(panel)
    view = panel.view
    strip = view.driver
    assert strip.isVisible() and strip.index == view.slider.value() == 666
    assert strip.frame().left() == view.plot.frame().left()
    assert strip.frame().right() == view.plot.frame().right()
    assert "Gas 0.0%" in view.commands.text()
    assert "Handwheel +55.0 deg" in view.commands.text()
    QTest.mouseClick(strip, Qt.LeftButton, pos=QPoint(strip.width() - 1, 25))
    assert strip.index == view.slider.value() == view.plot.index == 1332
    assert "Gas 65.0%" in view.commands.text()
    QTest.mouseClick(view.plot, Qt.LeftButton, pos=QPoint(2, 25))
    assert view.plot.index == strip.index == 0
    assert "no driver command" in view.commands.text()
    height = view.plot.height()
    panel.inputs.click()
    QApplication.processEvents()
    assert not strip.isVisible() and view.plot.height() > height
    panel.inputs.click()
    panel.source.setCurrentIndex(1)
    assert not strip.isEnabled() and not view.commands.isVisible()


@pytest.mark.parametrize("width,height", [(1030, 445), (1350, 600)])
def test_embedded_view_keeps_plots_and_controls_in_view(panel, width, height):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QScrollArea

    host = QScrollArea()
    host.setFrameShape(QScrollArea.NoFrame)
    host.setWidgetResizable(True)
    host.setWidget(panel)
    host.resize(width, height)
    host.show()
    QApplication.processEvents()
    _run(panel)
    QApplication.processEvents()
    assert host.horizontalScrollBar().maximum() == 0
    assert host.verticalScrollBar().maximum() == 0, (
        panel.size(), panel.minimumSize(), panel.minimumSizeHint(),
        panel.view.minimumSizeHint(), panel.view.note.isVisible())
    assert panel.size() == host.viewport().size()
    for widget in (panel.view.plot, panel.view.driver, panel.view.slider,
                   panel.view.readout, panel.view.commands, panel.status):
        top_left = widget.mapTo(panel, QPoint(0, 0))
        assert panel.rect().contains(top_left)
        assert panel.rect().contains(
            top_left + QPoint(widget.width() - 1, widget.height() - 1))
    assert panel.view.plot.height() >= 120
    assert panel.view.driver.height() == 120
    panel.edits.setCurrentWidget(panel.alignment)
    QApplication.processEvents()
    run = panel.compare
    assert run.visibleRegion().contains(run.rect().center())
    QTest.mouseClick(panel.view.driver, Qt.LeftButton,
                     pos=QPoint(panel.view.driver.width() - 1, 25))
    assert panel.view.slider.value() == 1332
    scroll = panel.side_scroll.verticalScrollBar()
    if height == 445:
        assert scroll.maximum() > 0
    scroll.setValue(scroll.maximum())
    QApplication.processEvents()
    cell = panel.cells["rear_peak_travel_mm"][-1]
    assert panel.side_scroll.viewport().rect().contains(
        cell.mapTo(panel.side_scroll.viewport(), cell.rect().bottomRight()))
    assert cell.width() >= cell.fontMetrics().horizontalAdvance(cell.text())
    cell.setText("+123456.789")
    panel._show_results(True)
    QApplication.processEvents()
    scroll.setValue(scroll.maximum())
    QApplication.processEvents()
    assert cell.width() >= cell.fontMetrics().horizontalAdvance(cell.text())
    assert panel.side_scroll.viewport().rect().contains(
        cell.mapTo(panel.side_scroll.viewport(), cell.rect().bottomRight()))
    host.takeWidget()
    host.close()


def test_long_status_keeps_embedded_controls_and_details_accessible(panel):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPlainTextEdit
    from PySide6.QtWidgets import QScrollArea

    host = QScrollArea()
    host.setFrameShape(QScrollArea.NoFrame)
    host.setWidgetResizable(True)
    host.setWidget(panel)
    host.resize(1030, 445)
    host.show()
    QApplication.processEvents()
    _run(panel)
    from tracklab import validation
    fields = " ".join((*validation.LIMIT, *validation.THERMAL_LIMIT,
                       "abs_mode", "lifts", "landings"))
    failures = [f"{steps} {side}: {fields}"
                for steps in ("3_vs_12", "3_vs_24", "12_vs_24")
                for side in ("A", "B")]
    message = ("Numerical check failed. Showing 0.125 ms: "
               + "; ".join(failures))
    messages = (message, "Comparison failed: " + "\n".join(
        f"Failure {i}: {fields}" for i in range(14)))
    for message, prefix in ((message, prefix) for message in messages
                            for prefix in ("", "Run cancelled. ",
                                           "Saved synthetic locally. ",
                                           "Could not restore. Settings "
                                           "unchanged: ")):
        panel._status(message, "fail")
        panel.status.setText(prefix + panel.status.text())
        QApplication.processEvents()
        assert panel.status.text() == prefix + message
        assert panel.status.toolTip() == prefix + message
        assert panel.status.property("verdict") == "fail"
        displayed = QLabel.text(panel.status)
        assert displayed.startswith((prefix + message).split()[0])
        assert "\n" not in displayed
        assert panel.status.fontMetrics().horizontalAdvance(
            displayed) <= panel.status.contentsRect().width()
        assert host.verticalScrollBar().maximum() == 0
        view = panel.view
        assert view.plot.geometry().bottom() < view.driver.geometry().top()
        widgets = (view.plot, view.driver, view.slider, view.readout,
                   view.commands, panel.status, panel.status_details)
        for i, widget in enumerate(widgets):
            rect = widget.rect().translated(widget.mapTo(panel, QPoint(0, 0)))
            for other in widgets[i + 1:]:
                other_rect = other.rect().translated(
                    other.mapTo(panel, QPoint(0, 0)))
                assert not rect.intersects(other_rect), (widget, other)
        for widget in (view.plot, view.driver, view.slider, view.readout,
                       view.commands, panel.status, panel.status_details):
            top = widget.mapTo(panel, QPoint(0, 0))
            bottom = widget.mapTo(panel, widget.rect().bottomRight())
            assert panel.rect().contains(top)
            assert panel.rect().contains(bottom)
        panel.status_details.click()
        QApplication.processEvents()
        dialog = next(d for d in panel.findChildren(QDialog) if d.isVisible())
        assert dialog is not None and dialog.isVisible()
        details = dialog.findChild(QPlainTextEdit)
        assert details.isReadOnly()
        assert details.toPlainText() == prefix + message
        dialog.close()
        QApplication.sendPostedEvents()
        QApplication.processEvents()
    host.takeWidget()
    host.close()


def test_restore_runs_again_and_bad_folder_preserves_edits(
        panel, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QFileDialog
    monkeypatch.setattr(tune.private_replay, "protect", lambda: None)
    panel.source.setCurrentIndex(1)
    panel.fields["rear_bar"].setValue(213.01)
    panel.fields["front_damper"].setValue(35)
    panel.fields["front_bar"].setValue(0)
    panel.alignment.fields["front_camber"].setValue(-0.35)
    assert panel.suspension() == paired.Suspension(
        rear_bar=2.1301, front_damper=0.35, front_bar=0, front_camber=-0.35)
    _run(panel)
    saved = panel.captures
    folder = tmp_path / "previous"
    paired.save_pair(folder, *saved)
    panel.source.setCurrentIndex(0)
    panel.fields["rear_bar"].setValue(100)
    panel.alignment.fields["front_camber"].setValue(0.50)
    pending = panel._values()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *_: str(tmp_path))
    panel.restore.click()
    assert panel._values() == pending and panel.job is None
    assert "unchanged" in panel.status.text() and not panel.save.isEnabled()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *_: str(folder))
    panel.restore.click()
    assert panel.job and not panel.save.isEnabled()
    assert not panel.restore.isEnabled()
    assert panel.job.wait(30000)
    QApplication.processEvents()
    assert panel.restore.isEnabled() and panel.save.isEnabled()
    assert panel._values() == (1, saved[1].suspension, 3)
    assert panel.alignment.fields["front_camber"].value() == -0.35
    for fresh, original in zip(panel.captures, saved, strict=True):
        assert fresh is not original
        np.testing.assert_array_equal(fresh.trace.series["fz"],
                                      original.trace.series["fz"])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
