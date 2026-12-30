# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Calibrated open-loop comparisons within Vehicle suspension / Log replay."""

from pathlib import Path

from PySide6.QtCore import QElapsedTimer, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea,
    QTabWidget, QVBoxLayout, QWidget,
)

from tracklab import calibrated, logdriver
from tracklab.tools import private_replay

from ...pilot import visual
from ...pilot.panel import ElidedLabel
from . import _logcompare, _logsegment, _simresult, _simview, _tirebench
from . import _loganalysis, _window, _workspace


def _result(data):
    result = _simresult.convert(data)
    speeds = result['omega'] * calibrated.nominal_radii()
    # Keep the attitude accumulated since launch in wheel plots.
    return dict(result, roll0=0.0, pitch0=0.0, **logdriver.wheel_stats(speeds))


class _Job(QThread):
    progress = Signal(int, int)

    def __init__(self, parent, source, segment=None, rates=None):
        super().__init__(parent)
        self.source = source
        self.segment = segment
        self.rates = rates
        self.cache = parent.cache
        self.lap = parent.setup.lap.currentData()
        self.hit = False
        self.result = None
        self.error = None

    def _progress(self, frame, total):
        self.source.check_file()
        self.progress.emit(frame, total)

    def _lookup(self, hit):
        self.hit = hit

    def run(self):
        try:
            if self.segment is None:
                self.result = logdriver.read(
                    self.source, cancel=self.isInterruptionRequested)
                return
            self.source.check_file()
            pair = logdriver.compare(
                self.source, self.segment, self.rates, cache=self.cache,
                lap=self.lap, cancel=self.isInterruptionRequested,
                progress=self._progress, report=self._lookup)
            results = tuple(_result(data) for data in pair)
            gps, measured = logdriver.overlays(
                self.source, self.segment, inputs=True)
            self.source.check_file()
            self.result = results, gps, measured
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _bench_specs(front):
    spec = calibrated.tire_spec(front)
    return {'Lihpao MX-5': dict(spec, stations=1)}


def _tire_parameters():
    rows = []
    for i, axle in enumerate(('Front', 'Rear')):
        spec = calibrated.tire_spec(i == 0)
        curve = spec['curve']
        x, y = curve.longitudinal, curve.lateral
        rows.append(
            f'<b>{axle}</b> &nbsp; Fz0 {curve.fz0:.1f} N &nbsp; '
            f'reference mu x/y {x["mu"]:.6f} &nbsp; '
            f'cornering stiffness {calibrated.STIFFNESS[i]:.2f} N/deg '
            f'&nbsp; Bx {x["stiffness"]:.4f} / By {y["stiffness"]:.4f} '
            f'&nbsp; nominal rolling radius {spec["rolling_radius"]:.5f} m '
            f'&nbsp; vertical rate {spec["stiffness"] / 1000:g} N/mm, '
            f'damping {spec["damping"]:g} N s/m')
    m = calibrated.MODEL
    rows += [
        f'Dry peak: {m.stations} contact stations per tire, relaxation '
        f'length x/y {m.length_x:g}/{m.length_y:g} m, rolling resistance '
        f'{m.rolling:g}, camber gain {m.camber:g}, trail {m.trail:g} m.',
        f'Tire heat (uncalibrated): launch {m.tire_c:g} C, '
        f'{m.cold_kpa:g} kPa gauge. Air {m.ambient_c:g} C, '
        f'asphalt {m.road_c:g} C. Temperature, pressure and wear are '
        'simulated.',
        f'Rack gain x{calibrated.STEERING_SCALE:.6f}, handwheel zero '
        f'{calibrated.HAND_ZERO_DEG:.4f} deg. Full load x'
        f'{m.full_load_scale:.6f}, brakes {m.max_brake:.2f} N m, '
        f'linear pedal, build/release {m.pressure_time * 1000:g}/'
        f'{m.release_time * 1000:g} ms. Effective research estimates.',
        'The one-contact bench below holds tire state fixed. Changing its '
        'controls leaves the three-contact A/B model unchanged.',
    ]
    return '<br>'.join(rows)


class LogPanel(QWidget):
    """Own the selected driver, both simulations and the current inspector."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(visual.WORKSPACE_STYLE)
        self.job = None
        self.cache = logdriver.ACache()
        self._closed = False
        self._cancelled = False
        self._request = None
        self.results = None
        self.viewer = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 3, 5, 3)
        layout.setSpacing(3)
        bar = QHBoxLayout()
        self.back = QPushButton('Back to Log replay')
        self.source = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        self.reload = QPushButton('Reload CSV')
        self.reload.clicked.connect(self._load)
        self.cancel = QPushButton('Cancel')
        self.cancel.clicked.connect(self._cancel)
        self._clock = QElapsedTimer()
        self.progress = QProgressBar()
        self.progress.setFixedWidth(170)
        bar.addWidget(self.back)
        self.dock_mode = QPushButton('Workspace')
        self.dock_mode.setCheckable(True)
        self.dock_mode.setToolTip(
            'Toggle the dock layout with GPS, G-G and corner analysis.')
        bar.addWidget(self.dock_mode)
        bar.addWidget(QLabel('<b>MX-5 A/B</b> | Lihpao calibration |'))
        bar.addWidget(self.source, 1)
        for control in (self.progress, self.cancel, self.reload):
            bar.addWidget(control)
        layout.addLayout(bar)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.setup = _logsegment.SegmentPage()
        self.setup.changed.connect(self._invalidate)
        self.setup.run.clicked.connect(self._run)
        self.tabs.addTab(_window.scrollable(self.setup),
                         'Segment && suspension')
        self.compare = _logcompare.CompareView()
        self.compare.inspect_a.clicked.connect(lambda: self._inspect(0))
        self.compare.inspect_b.clicked.connect(lambda: self._inspect(1))
        self.comparison = self.tabs.addTab(
            _window.scrollable(self.compare), 'Compare A/B')
        self.wheels = QScrollArea()
        self.wheels.setWidgetResizable(True)
        self.inspector = self.tabs.addTab(self.wheels, 'Wheel replay')
        tires = QWidget()
        column = QVBoxLayout(tires)
        self.parameters = QLabel(_tire_parameters())
        self.parameters.setWordWrap(True)
        column.addWidget(self.parameters)
        self.bench = _tirebench.TireBench(_bench_specs)
        column.addWidget(self.bench, 1)
        self.tabs.addTab(_window.scrollable(tires), 'Tire model && curves')
        self._previous_tab = self.tabs.currentIndex()
        self.tabs.currentChanged.connect(self._switch)
        self.workspace = _workspace.Workspace(self)
        layout.addWidget(self.workspace, 1)
        self.workspace.hide()
        self.analysis = _loganalysis.AnalysisPanel()
        self.gg = _loganalysis.GGPanel()
        self._pages = {
            'Segment': self.setup, 'Setup': self.setup.suspension,
            'Results': self.compare, 'Wheels': self.compare.wheel_panel,
        }
        self._areas = {}
        for name in self._pages:
            area = QScrollArea()
            area.setWidgetResizable(True)
            self._areas[name] = area
            self.workspace.add_panel(name, area)
        for name, panel in [('GPS', self.setup.gps), ('G-G', self.gg),
                            ('Analysis', self.analysis)]:
            self.workspace.add_panel(name, _window.scrollable(panel))
            panel.seek.connect(self.compare.set_index)
            self.compare.sample_changed.connect(panel.set_index)
        self.workspace.finish()
        self.dock_mode.toggled.connect(self._dock)
        self._invalidate()
        self._busy_controls()
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    @property
    def busy(self):
        return self.job is not None

    def _dock(self, active):
        self.compare.stop()
        self.tabs.setVisible(not active)
        self.compare.wheels_button.setVisible(not active)
        for button in (self.compare.inspect_a, self.compare.inspect_b):
            button.setVisible(not active)
        if active:
            self.layout().insertWidget(2, self.setup.controls)
            self.layout().insertWidget(3, self.setup.summary)
            self.tabs.setCurrentIndex(
                self.comparison if self.results else 0)
            self.tabs.widget(0).takeWidget()
            self.tabs.widget(self.comparison).takeWidget()
            for name, widget in self._pages.items():
                self._areas[name].setWidget(widget)
                widget.show()
        else:
            self.setup.layout().insertWidget(0, self.setup.controls)
            self.setup.layout().insertWidget(1, self.setup.summary)
            for area in self._areas.values():
                area.takeWidget()
            self.tabs.widget(0).setWidget(self.setup)
            self.tabs.widget(self.comparison).setWidget(self.compare)
            self.setup.setup_column.insertWidget(0, self.setup.suspension)
            self.setup.suspension.show()
            self.compare.extras.addWidget(self.compare.wheel_panel)
            self.compare.wheel_panel.setVisible(
                self.compare.wheels_button.isChecked())
        self.setup.controls.show()
        self.setup.summary.show()
        self.workspace.setVisible(active)
        if active:
            self.workspace.show_panel('Results' if self.results else 'Segment')

    def open_log(self, path, start, length, *, origin=None, stamp=None):
        if self.busy or self._closed:
            return
        version = logdriver.file_version(stamp) if stamp is not None else None
        request = Path(path), start, length, origin, version
        if self._request == request and self.setup.log is not None:
            try:
                self.setup.log.check_file()
            except (OSError, ValueError):
                pass
            else:
                return
        self._request = request
        self._load()

    def _load(self):
        if self.busy or self._closed or self._request is None:
            return
        path = self._request[0]
        self.source.set_full_text(path.name)
        self.source.setToolTip(str(path))
        self.tabs.setCurrentIndex(0)
        self.cache = logdriver.ACache()
        self._invalidate()
        self.setup.clear_log()
        try:
            private_replay.protect()
        except RuntimeError as exc:
            self.status.setText(str(exc))
            return
        self.status.setText('Reading local RaceChrono CAN controls...')
        self._start(_Job(self, path))

    def _run(self):
        setup = self.setup
        if (self.busy or self._closed or setup.log is None
                or setup.segment is None):
            return
        self._invalidate()
        self.status.setText(
            'Running A and B in parallel with the same controls. '
            '24 RK4 substeps per 3 ms frame.')
        self._start(_Job(self, setup.log, setup.segment,
                         setup.suspension.rates()))

    def _start(self, job):
        self.job = job
        self._cancelled = False
        self._busy_controls()
        self._clock.start()
        self.progress.reset()
        self.progress.setFormat('%p%')
        self.progress.setRange(0, 0)
        job.progress.connect(self._progress)
        job.finished.connect(self._finished)
        job.start()

    def _busy_controls(self):
        self.cancel.setVisible(self.busy)
        self.cancel.setEnabled(self.busy)
        self.progress.setVisible(self.busy)
        self.back.setEnabled(not self.busy)
        self.reload.setEnabled(not self.busy)
        self.setup.setEnabled(not self.busy and self.setup.log is not None)
        self.setup.controls.setEnabled(self.setup.isEnabled())
        self.setup.suspension.setEnabled(not self.busy)
        self.setup.gps.setEnabled(not self.busy)

    def _progress(self, frame, total):
        if self.job is not self.sender() or self._closed:
            return
        self.progress.setRange(0, total)
        self.progress.setValue(frame)
        if 0 < frame < total:
            left = self._clock.elapsed() * (total - frame) / frame / 1e3
            minutes, seconds = divmod(round(left), 60)
            elapsed = self._clock.elapsed() // 1000
            self.progress.setFormat(
                f'%p% | {elapsed}s | ~{minutes}:{seconds:02} left')
        else:
            self.progress.setFormat('%p%')

    def _cancel(self):
        if self.job is not None:
            self._cancelled = True
            self.cancel.setEnabled(False)
            self.job.requestInterruption()
            self.status.setText('Cancelling...')

    def _finished(self):
        job = self.job
        if self._closed or job is None or job is not self.sender():
            return
        self.job = None
        try:
            if self._cancelled:
                self.status.setText('Cancelled. No comparison was published.')
            elif job.error:
                if job.segment is not None:
                    job.source.check_file()
                self.status.setText(f'Cannot compare: {job.error}')
            elif job.segment is None and self._request is not None:
                _, start, length, origin, version = self._request
                job.result.check_file()
                if origin is not None and job.result.version != version:
                    self.setup.set_log(job.result, 0, 0, None)
                    self.status.setText(
                        'CSV changed since Log replay. Choose a new lap '
                        'or interval in this file.')
                else:
                    self.setup.set_log(job.result, start, length,
                                       origin or 'Log replay range')
            else:
                self._publish(job)
        except (ValueError, RuntimeError, OSError) as exc:
            self.setup.clear_log()
            self._invalidate()
            self.status.setText(f'Cannot compare: {exc} Reload CSV to retry.')
        finally:
            self._busy_controls()
            job.deleteLater()

    def _publish(self, job):
        job.source.check_file()
        pair, gps, measured = job.result
        start = job.segment.start_us
        self.setup.gps.set_results(*pair, gps, start)
        for panel in (self.gg, self.analysis):
            panel.set_results(*pair, measured, start)
        self.compare.set_results(*pair, gps=gps, measured=measured,
                                 start_us=job.segment.start_us)
        self.results = pair
        self.tabs.setTabEnabled(self.comparison, True)
        self.tabs.setCurrentIndex(self.comparison)
        if self.dock_mode.isChecked():
            self.workspace.show_panel('Results')
        s = job.segment
        source = ('GPS aligned at selection, using launch bearing.'
                  if gps is not None else 'GPS overlay unavailable.')
        self.status.setText(
            f'{s.start_us / 1e6:.6f} s + {s.duration:.3f} s  |  '
            f'Pre-roll {s.preroll:.3f} s  |  B: '
            f'{self.setup.suspension.description()}. '
            f'Inputs verified every 3 ms. {source} '
            f'A cache: {"hit" if job.hit else "miss"}. '
            f'{self._clock.elapsed() / 1000:.2f} s elapsed.')

    def _invalidate(self):
        stale = self.results is not None
        self.results = None
        self.setup.gps.clear_results()
        self.gg.clear()
        self.analysis.clear()
        self.compare.clear()
        if self.dock_mode.isChecked():
            self.tabs.setCurrentIndex(0)
        self._clear_wheels()
        self.tabs.setTabEnabled(self.comparison, False)
        if stale:
            self.status.setText(
                'Settings changed. Run A/B again to compare this selection.')
        else:
            self.status.setText(
                'A: frozen MX-5 research car. Both use the same launch, '
                'CAN inputs and tires. Setup and steering ratio do not '
                'affect A/B.')

    def _inspect(self, index):
        if self.results is None or self.setup.segment is None:
            return
        self._clear_wheels()
        name = 'Lihpao MX-5 / ' + 'AB'[index]
        self.viewer = _simview.SimulationWindow(
            self.results[index], name, self, embedded=True,
            can_start_us=self.setup.segment.start_us)
        self.wheels.setWidget(self.viewer)
        self.tabs.setTabText(self.inspector, 'Wheel replay: ' + 'AB'[index])
        self.tabs.setTabEnabled(self.inspector, True)
        self.tabs.setCurrentIndex(self.inspector)

    def _switch(self, index):
        previous, self._previous_tab = self._previous_tab, index
        if self.viewer is not None:
            if previous == self.inspector:
                self.compare.set_index(self.viewer.timeline.index)
            elif index == self.inspector:
                self.viewer._interval(None)
                self.viewer._frame(self.compare.index)

    def _clear_wheels(self):
        if self.viewer is not None:
            self.viewer.timer.stop()
            self.wheels.takeWidget().deleteLater()
            self.viewer = None
        self.tabs.setTabEnabled(self.inspector, False)
        self.tabs.setTabText(self.inspector, 'Wheel replay')

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        if self.job is not None:
            self.job.requestInterruption()
            self.job.wait()
            self.job = None
        self.compare.stop()
        if self.viewer is not None:
            self.viewer.timer.stop()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
