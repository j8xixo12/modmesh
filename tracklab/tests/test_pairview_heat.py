"""Thermal comparison tests using synthetic telemetry arrays."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tracklab.pairview import PairView  # noqa: E402
from tracklab.telemetry import _HEAT, _ROW  # noqa: E402


def capture(heat=True):
    rows = np.zeros(3, dtype=_ROW)
    data = {name: rows[name].copy() for name in _ROW.names}
    data["time_s"][:] = np.arange(3, dtype="float64") * 0.003
    if heat:
        for name in _HEAT:
            data[name] = np.full((3, 4), 0.5, dtype="float64")
    return data


@pytest.fixture
def view():
    app = QApplication.instance() or QApplication([])
    widget = PairView()
    yield widget
    widget.close()
    app.processEvents()


def test_thermal_channels_copy_selection_and_fallback(view):
    a, b = capture(), capture()
    for index, name in enumerate(_HEAT):
        a[name][:] = np.arange(4, dtype="float64") * 0.1
        b[name][:] = a[name] + 0.2
    view.set_results(a, b)
    assert view.channel.count() == 46
    for title in ("Tread", "Carcass", "Gas", "Tire pressure", "Tire wear",
                  "Grip factor"):
        for corner, expected in zip(("FL", "FR", "RL", "RR"),
                                    (0.0, 0.1, 0.2, 0.3)):
            choices = [view.channel.itemText(i)
                       for i in range(view.channel.count())]
            label = next(s for s in choices if s.startswith(
                f"{title} {corner} ("))
            view.channel.setCurrentText(label)
            assert f"A {expected:.3f}" in view.readout.text()
            assert "B-A +0.200" in view.readout.text()
    selected = view.channel.currentText()
    a["grip_factor"][:] = 50
    assert "A 0.300" in view.readout.text()
    view.set_results(capture(), capture())
    assert view.channel.currentText() == selected
    view.set_results(capture(False), capture(False))
    assert view.channel.count() == 22
    assert view.channel.currentText() == "Roll change (deg)"
    view.channel.setCurrentText("Speed (m/s)")
    view.set_results(capture(), capture())
    assert view.channel.currentText() == "Speed (m/s)"


def test_small_thermal_changes_remain_visible(view):
    a, b = capture(), capture()
    a["tire_wear"][1, 2] = 0.00001752
    b["tire_wear"][1, 2] = 0.00001761
    b["tire_kpa"][1, 0] += 2.1e-7
    view.set_results(a, b)
    view.slider.setValue(1)
    view.channel.setCurrentText("Tire wear RL (fraction)")
    assert "A 0.00001752" in view.readout.text()
    assert "B-A +0.00000009" in view.readout.text()
    view.channel.setCurrentText("Tire pressure FL (kPa)")
    assert "B-A +2.100e-07" in view.readout.text()


def test_wear_axis_has_room_for_the_minus_sign(view, monkeypatch):
    a, b = capture(), capture()
    b["tire_wear"][:, 2] -= [0, 5.4e-8, 1.1e-7]
    view.plot.setStyleSheet("font-size: 14px")
    view.set_results(a, b)
    view.channel.setCurrentText("Tire wear RL (fraction)")
    view.delta.setChecked(True)
    labels = []
    draw = QPainter.drawText

    def record(painter, rect, flags, text):
        if not text.endswith(" s"):
            width = painter.fontMetrics().horizontalAdvance(text)
            labels.append((float(text), width, rect.width()))
        return draw(painter, rect, flags, text)

    monkeypatch.setattr(QPainter, "drawText", record)
    view.plot.grab()
    assert min(value for value, _, _ in labels) == pytest.approx(
        -1.166e-7, rel=0.005)
    assert all(width <= available for _, width, available in labels)


@pytest.mark.parametrize("bad", [
    "partial", "one_side", "shape", "type", "nan", "inf", "pressure",
    "grip", "wear_low", "wear_high", "clock", "command",
])
def test_invalid_load_clears_state(view, bad):
    view.set_results(capture(), capture())
    view.channel.setCurrentText("Tread FL (C)")
    view.slider.setValue(2)
    a, b = capture(), capture()
    if bad == "partial":
        del b["gas_c"]
    elif bad == "one_side":
        b = capture(False)
    elif bad == "shape":
        b["gas_c"] = np.zeros((3, 3), dtype="float64")
    elif bad == "type":
        b["gas_c"] = np.full((3, 4), "0", dtype="U1")
    elif bad in ("nan", "inf"):
        b["gas_c"][0, 0] = np.nan if bad == "nan" else np.inf
    elif bad in ("pressure", "grip"):
        b["tire_kpa" if bad == "pressure" else "grip_factor"][0, 0] = -1
    elif bad in ("wear_low", "wear_high"):
        b["tire_wear"][0, 0] = -0.1 if bad == "wear_low" else 1.1
    elif bad == "clock":
        b["time_s"] += 0.003
    else:
        b["brake"][1] = 1
    with pytest.raises(ValueError):
        view.set_results(a, b)
    assert view._results is None
    assert view.channel.count() == 22
    assert view.channel.currentText() == "Roll change (deg)"
    assert view.slider.value() == view.slider.maximum() == 0
    assert view.plot.values is None
    assert view.plot.index == 0
    assert view.readout.text() == "A / B / B-A: --"
    assert view.commands.text() == "Commands: --"
    view.set_results(capture(False), capture(False))
    assert view.plot.values is not None
    assert view.channel.count() == 22


def test_invalid_load_preserves_available_channel(view):
    view.set_results(capture(), capture())
    view.channel.setCurrentText("Speed (m/s)")
    with pytest.raises(ValueError):
        view.set_results(capture(), capture(False))
    assert view.channel.currentText() == "Speed (m/s)"
    assert view.plot.values is None


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
