"""Offscreen tests of paired telemetry comparison."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from tracklab.pairview import PairView, _tick  # noqa: E402
from tracklab.telemetry import _ROW  # noqa: E402


def capture():
    rows = np.zeros(4, dtype=_ROW)
    data = {name: rows[name].copy() for name in _ROW.names}
    data["time_s"][:] = 2 + np.arange(4, dtype="float64") * 0.003
    data["pressure_pa"][:] = np.nan
    data["engine_work_j"][:] = np.nan
    data["rpy_rad"][:, 0] = np.radians([10, 11, 12, 13])
    data["fz_n"][:] = [100, 200, 300, 400]
    data["throttle"][1:] = 0.5
    data["gear"][1:] = 2
    return data


@pytest.fixture
def view():
    app = QApplication.instance() or QApplication([])
    widget = PairView()
    widget.resize(830, 455)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def test_channels_cursor_commands_and_copy(view):
    a, b = capture(), capture()
    b["rpy_rad"][:, 0] += np.radians([3, 4, 5, 6])
    view.set_results(a, b)
    a["rpy_rad"][:] = 0
    view.slider.setValue(2)
    assert "A 2.000" in view.readout.text()
    assert "B 4.000" in view.readout.text()
    assert "B-A +2.000" in view.readout.text()
    assert "Gas 0.500" in view.commands.text()
    assert "Gear 2" in view.commands.text()
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert view.slider.value() == 3
    QTest.mouseClick(view.plot, Qt.MouseButton.LeftButton,
                     pos=QPoint(int(view.plot.frame().left()), 30))
    assert view.slider.value() == 0
    view.channel.setCurrentText("Front load R-L (N)")
    assert "A 100.000" in view.readout.text()
    assert "initial snapshot" in view.note.text()
    assert not view.plot.grab().isNull()
    assert view.rect().contains(
        view.note.mapTo(view, view.note.rect().bottomRight()))


def test_all_channels_and_sizes(view):
    a, b = capture(), capture()
    view.set_results(a, b)
    assert view.channel.count() == 22
    for index in range(view.channel.count()):
        view.channel.setCurrentIndex(index)
        assert "B-A +0.000" in view.readout.text()
        assert not view.plot.grab().isNull()
    view.resize(1150, 550)
    assert view.rect().contains(
        view.note.mapTo(view, view.note.rect().bottomRight()))


def test_channel_units_and_corner_order(view):
    a, b = capture(), capture()
    a["travel_m"][1] = [0.001, 0.002, 0.003, 0.004]
    b["travel_m"][1] = [0.005, 0.006, 0.007, 0.008]
    a["yaw_rate_rad_s"][1] = np.pi
    b["yaw_rate_rad_s"][1] = np.pi / 2
    a["fx_n"][1] = [1, 2, 3, 4]
    b["fy_n"][1] = [5, 6, 7, 8]
    view.set_results(a, b)
    view.slider.setValue(1)
    for channel, expected in (
        ("Travel +bump RR (mm)", "A 4.000   B 8.000"),
        ("Yaw rate (deg/s)", "A 180.000   B 90.000"),
        ("Tire Fx FR (N)", "A 2.000"),
        ("Tire Fy RL (N)", "B 7.000"),
        ("Rear load R-L (N)", "A 100.000"),
    ):
        view.channel.setCurrentText(channel)
        assert expected in view.readout.text()


def test_delta_equal_traces_and_pending(view, capfd):
    a, b = capture(), capture()
    view.resize(650, 540)
    view.set_results(a, b)
    assert not view.delta.isChecked()
    overlay = view.plot.grab().toImage()
    view.delta.setChecked(True)
    assert view.plot.delta
    equal_delta = view.plot.grab().toImage()
    assert equal_delta != overlay
    assert "B-A +0.000" in view.readout.text()
    b["fz_n"][:, 0] += [0, 0.001, -0.001, 0.002]
    view.set_results(a, b)
    view.channel.setCurrentText("Load FL (N)")
    view.slider.setValue(2)
    assert "B-A -0.001" in view.readout.text()
    assert not view.plot.grab().isNull()
    view.setEnabled(False)
    pending = view.plot.grab().toImage()
    view.setEnabled(True)
    assert pending != view.plot.grab().toImage()
    assert view.rect().contains(
        view.note.mapTo(view, view.note.rect().bottomRight()))
    assert "QPainter" not in capfd.readouterr().err


def test_tick_format():
    assert "e" not in _tick(2260, 100)
    assert _tick(0.000012, 0.000001) == "0.0000120"
    assert not _tick(-0.00000001, 1).startswith("-")
    assert _tick(1e-15, 1e-16) == "1.00e-15"
    assert _tick(200, 1e-10) != _tick(200 + 1e-10, 1e-10)


def test_labels_at_650_pixels(view, monkeypatch):
    a, b = capture(), capture()
    for data in (a, b):
        for name in data:
            data[name] = np.zeros((1333, *data[name].shape[1:]),
                                  dtype=data[name].dtype.name)
        data["time_s"][:] = np.arange(1333, dtype="float64") * 0.003
    b["rpy_rad"][:, 0] = np.linspace(0, 0.001, 1333, dtype="float64")
    view.resize(650, 540)
    view.set_results(a, b)
    view.slider.setValue(1000)
    view.show()
    QApplication.processEvents()
    assert view.width() == 650
    assert "Handwheel" in view.commands.text()
    assert "Clutch engagement" in view.commands.text()
    assert view.commands.height() >= view.commands.heightForWidth(
        view.commands.width())
    assert "#59d6c0" in view.legend.text()
    assert "#ffbd75" in view.legend.text()
    assert "#101c29" in view.legend.styleSheet()

    labels = []
    draw_text = QPainter.drawText

    def record_text(painter, *args):
        if len(args) == 3 and isinstance(args[2], str):
            labels.append((args[0], args[2]))
        return draw_text(painter, *args)

    monkeypatch.setattr(QPainter, "drawText", record_text)
    view.plot.grab()
    ticks = [(rect, text) for rect, text in labels if text.endswith(" s")]
    assert [text for _, text in ticks] == [
        "0.000 s", "1.998 s", "3.996 s"]
    assert ticks[-1][0].right() <= view.plot.width()
    assert not any(text in ("A", "B") for _, text in labels)
    labels.clear()
    view.delta.setChecked(True)
    view.plot.grab()
    assert any(text == "0" for _, text in labels)


def test_parent_disabled_hides_plot(view):
    parent = QWidget()
    view.setParent(parent)
    parent.show()
    view.show()
    view.set_results(capture(), capture())
    active = view.plot.grab().toImage()
    parent.setEnabled(False)
    assert not view.plot.isEnabled()
    assert view.plot.grab().toImage() != active
    parent.setEnabled(True)
    assert view.plot.grab().toImage() == active
    view.setParent(None)
    parent.close()


@pytest.mark.parametrize("bad", [
    "missing", "shape", "clock", "alignment", "command", "nan", "type",
])
def test_invalid_input_clears_previous_data(view, bad):
    a, b = capture(), capture()
    view.set_results(a, b)
    if bad == "missing":
        del b["fx_n"]
    elif bad == "shape":
        b["fx_n"] = b["fx_n"][:, :3]
    elif bad == "clock":
        b["time_s"][2] += 0.001
    elif bad == "alignment":
        b["time_s"] += 0.003
    elif bad == "command":
        b["brake"][1] = 0.1
    elif bad == "nan":
        b["travel_m"][1, 0] = np.nan
    else:
        b["gear"] = ["0"] * 4
    with pytest.raises(ValueError):
        view.set_results(a, b)
    assert view.plot.values is None
    assert view.slider.maximum() == 0
    assert view.commands.text() == "Commands: --"


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
