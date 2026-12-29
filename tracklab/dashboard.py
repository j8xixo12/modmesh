"""View the synthetic circuit or explicitly opt in to joydev input.

Run with ``python -m tracklab.dashboard``. See ``tracklab.live`` for the
optional hardware JSON format. The dashboard never enables force feedback.
"""

import argparse
from dataclasses import replace
import json
import math
import sys
import time
from pathlib import Path
from threading import Event, Thread

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
    QVBoxLayout, QWidget,
)

from solvcon.pilot.visual import ChassisView

from . import circuit, live, vehicle


_STALE_AFTER = 0.5
_CORNERS = ("FL", "FR", "RL", "RR")
_ACCENT = "#56e8c5"
_COLORS = {
    "WAITING": "#a3b6c7", "LIVE": _ACCENT, "STALE": "#ffd17a",
    "COMPLETE": _ACCENT, "FAULT": "#ff938d",
}
_STYLE = """
QWidget { background: #111923; color: #edf4fa; font-size: 14px; }
QFrame#panel { background: #1a2634; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 27px; font-weight: bold; }
QLabel#caption { color: #a3b6c7; font-weight: bold; font-size: 12px; }
QLabel#value { font-size: 26px; font-weight: bold; }
QProgressBar { background: #304153; border: none; border-radius: 3px; }
QProgressBar::chunk { background: #56e8c5; border-radius: 3px; }
"""


class _StopRequested(Exception):
    pass


class _Session:
    """Own physics and I/O; replace the latest sample without queuing."""

    def __init__(self, duration, config):
        self.duration = duration
        self.config = config
        self.started = time.monotonic()
        self.latest = None
        self.result = None
        self.stop = Event()
        self.thread = Thread(target=self._run, name="tracklab-physics")

    def _publish(self, snapshot):
        if self.stop.is_set():
            raise _StopRequested()
        self.latest = time.monotonic(), snapshot

    def _demo(self):
        runner = vehicle.build(replace(circuit._ROLLING, scalar=True,
                                       stations=9))
        snapshot = runner.snapshot()
        self._publish(snapshot)
        count = (math.ceil(self.duration / vehicle.PERIOD)
                 if self.duration is not None else None)
        end = time.monotonic()
        while count is None or count > 0:
            end += vehicle.PERIOD
            if self.stop.is_set():
                return
            snapshot = runner.step(**circuit.command(snapshot))
            self._publish(snapshot)
            if count is not None:
                count -= 1
            if self.stop.wait(max(0.0, end - time.monotonic())):
                return

    def _run(self):
        try:
            if self.config is None:
                self._demo()
                result = ("COMPLETE", "Scripted run finished")
            elif not self.stop.is_set():
                report = live.run_live(
                    duration=3600 if self.duration is None else self.duration,
                    setup=vehicle.Setup(road="circuit", scalar=True,
                                        stations=9),
                    config=self.config, enable_ff=False,
                    on_status=lambda status: self._publish(status.snapshot),
                )
                result = ("COMPLETE", "Joydev run finished")
                if report.reason != "duration":
                    result = ("FAULT", report.error or report.reason)
            else:
                return
        except _StopRequested:
            return
        except Exception as exc:
            result = ("FAULT", str(exc) or type(exc).__name__)
        if not self.stop.is_set():
            self.result = result


class _CircuitMap(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 245)
        self.pose = None
        self.centerline = [
            circuit._center(i * circuit._LENGTH / 128) for i in range(128)
        ]

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            scale = min(self.width() / 166, self.height() / 86)
            straight = circuit._STRAIGHT
            radius = circuit._RADIUS

            def point(x, y):
                return QPointF(self.width() / 2 + (x - straight / 2) * scale,
                               self.height() / 2 - (y - radius) * scale)

            path = QPainterPath(point(*self.centerline[0]))
            for x, y in self.centerline[1:]:
                path.lineTo(point(x, y))
            path.closeSubpath()
            width = 2 * circuit._HALF_WIDTH * scale
            painter.setPen(QPen(QColor("#607689"), width + 2))
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#334658"), width))
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#8197a7"), 1, Qt.PenStyle.DashLine))
            painter.drawPath(path)

            painter.setPen(QPen(QColor("#edf4fa"), 2))
            edge = circuit._HALF_WIDTH
            painter.drawLine(point(0, -edge), point(0, edge))
            if self.pose is not None:
                x, y, yaw = self.pose
                painter.translate(point(x, y))
                painter.rotate(-math.degrees(yaw))
                painter.setPen(QPen(QColor("#111923"), 1.5))
                painter.setBrush(QColor(_ACCENT))
                painter.drawPolygon(QPolygonF([
                    QPointF(13, 0), QPointF(-8, -7), QPointF(-4, 0),
                    QPointF(-8, 7),
                ]))


def _label(text, role=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(role)
    return label


def _panel(title, row):
    frame = QFrame()
    frame.setObjectName("panel")
    row.addWidget(frame, 1)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.addWidget(_label(title, "caption"))
    return layout


class Dashboard(QWidget):
    """Sample the latest telemetry and render it on the Qt thread."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.displayed = None
        self.failure = None
        self.setWindowTitle("TrackLab | Circuit telemetry")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(_STYLE)
        self.resize(1220, 550)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(_label("TrackLab  /  Circuit telemetry", "title"))
        mode = "SCRIPTED DEMO" if session.config is None else "JOYDEV INPUT"
        layout.addWidget(_label(f"{mode}    |    FORCE FEEDBACK OFF",
                                "caption"))
        panels = QHBoxLayout()
        layout.addLayout(panels, 1)

        course = _panel("01   SYNTHETIC STADIUM", panels)
        self.map = _CircuitMap()
        self.map.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        course.addWidget(self.map, 1)
        self.pose_text = _label("Waiting for vehicle position")
        course.addWidget(self.pose_text)

        chassis = _panel("02   LIVE CHASSIS", panels)
        self.chassis = ChassisView(_CORNERS)
        self.chassis.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        chassis.addWidget(self.chassis, 1)

        telemetry = _panel("03   VEHICLE TELEMETRY", panels)
        gauges = QGridLayout()
        telemetry.addLayout(gauges)
        self.gauges = []
        for index, title in enumerate(("SPEED", "ENGINE", "GEAR", "STEER")):
            cell = QVBoxLayout()
            cell.addWidget(_label(title, "caption"))
            value = _label("--", "value")
            cell.addWidget(value)
            self.gauges.append(value)
            gauges.addLayout(cell, index // 2, index % 2)

        self.tachometer = QProgressBar()
        self.tachometer.setRange(0, 8000)
        self.tachometer.setTextVisible(False)
        self.tachometer.setFixedHeight(6)
        telemetry.addWidget(self.tachometer)
        telemetry.addStretch()

        wheels = QGridLayout()
        wheels.setVerticalSpacing(5)
        telemetry.addLayout(wheels)
        titles = ("WHEEL", "LOAD (kN)", "BRAKE (Nm)", "X STATE")
        for column, title in enumerate(titles):
            label = _label(title, "caption")
            if title == "X STATE":
                label.setToolTip("Normalized longitudinal tire deflection")
            wheels.addWidget(label, 0, column)
        self.wheels = []
        for row, corner in enumerate(_CORNERS, 1):
            wheels.addWidget(_label(corner), row, 0)
            values = [_label("--") for _ in titles[1:]]
            for column, value in enumerate(values, 1):
                wheels.addWidget(value, row, column)
            self.wheels.append(values)

        self.status = _label("WAITING  |  Starting simulator")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def _show_snapshot(self, snapshot):
        x, y = snapshot["position"][:2]
        yaw = snapshot["rpy"][2]
        speed, rpm = snapshot["speed"], snapshot["rpm"]
        steer = math.degrees(snapshot["steer"])
        stamp = snapshot["time"]
        wheels = list(zip(snapshot["fz"], snapshot["brake_torque"],
                          snapshot["slip_x"], strict=True))
        values = (x, y, yaw, speed, rpm, steer, stamp,
                  *(value for wheel in wheels for value in wheel))
        if len(wheels) != len(_CORNERS) or not all(map(math.isfinite, values)):
            raise ValueError("Invalid vehicle telemetry")

        gear = {0: "N", -1: "R"}.get(snapshot["gear"], str(snapshot["gear"]))
        readings = (f"{speed * 3.6:.1f} km/h", f"{rpm:.0f} rpm", gear,
                    f"{steer:+.1f} deg")
        for label, text in zip(self.gauges, readings, strict=True):
            label.setText(text)
        self.tachometer.setValue(round(max(0.0, min(8000.0, rpm))))
        for labels, (load, brake, slip) in zip(
                self.wheels, wheels, strict=True):
            labels[0].setText(f"{load / 1000:.2f}")
            labels[1].setText(f"{abs(brake):.0f}")
            labels[2].setText(f"{slip:+.3f}")

        self.pose_text.setText(
            f"Heading {math.degrees(yaw) % 360:.1f} deg CCW from +X"
            f"    |    Sim {stamp:.2f} s"
        )
        self.map.pose = x, y, yaw
        self.map.update()
        self.chassis.set_snapshot(snapshot)

    def refresh(self, now=None):
        """Display the latest sample and retain the last good one on fault."""
        result = self.session.result
        sample = self.session.latest
        if (sample is not None and sample is not self.displayed
                and self.failure is None):
            try:
                self._show_snapshot(sample[1])
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                self.failure = f"Telemetry: {exc}"
                self.session.stop.set()
            self.displayed = sample

        if self.failure is not None:
            state, message = "FAULT", self.failure
        elif result is not None:
            state, message = result
        else:
            now = time.monotonic() if now is None else now
            age = now - (self.session.started if sample is None else sample[0])
            if age >= _STALE_AFTER:
                state, message = "STALE", f"No fresh sample for {age:.1f} s"
            elif sample is None:
                state, message = "WAITING", "Starting simulator"
            else:
                state, message = "LIVE", "Receiving telemetry"

        text = f"{state}  |  {message}"
        if self.status.text() != text:
            self.status.setStyleSheet(f"color: {_COLORS[state]};")
            self.status.setText(text)
        if state in ("COMPLETE", "FAULT"):
            self.timer.stop()
            if state == "FAULT":
                self.failure = message
                print(f"TrackLab dashboard: {message}", file=sys.stderr)
            if self.session.duration is not None:
                QTimer.singleShot(100 if state == "COMPLETE" else 1500,
                                  self, self.close)

    def closeEvent(self, event):
        self.timer.stop()
        self.session.stop.set()
        super().closeEvent(event)


def main(argv=None):
    """Launch the optional Qt dashboard and return nonzero on a fault."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float,
                        help="simulation seconds (default: run until closed)")
    parser.add_argument("--hardware-config", type=Path,
                        help="joydev JSON; FF is always off (one-hour cap)")
    args = parser.parse_args(argv)
    if args.duration is not None and not 0 < args.duration <= 3600:
        parser.error("duration must be positive and at most 3600 seconds")
    config = None
    if args.hardware_config is not None:
        try:
            with args.hardware_config.open(encoding="utf-8") as stream:
                config = json.load(stream)
            if not isinstance(config, dict):
                raise ValueError("hardware config must be a JSON object")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    app = QApplication.instance() or QApplication([])
    headless = app.platformName() in ("offscreen", "minimal")
    if headless and args.duration is None:
        parser.error("headless dashboard requires --duration SECONDS")
    session = _Session(args.duration, config)
    dashboard = Dashboard(session)
    dashboard.show()
    session.thread.start()
    try:
        code = app.exec()
    finally:
        session.stop.set()
        session.thread.join()
    fault = session.result is not None and session.result[0] == "FAULT"
    return code or int(fault or dashboard.failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
