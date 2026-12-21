# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Damper and wheel response of the selected replay."""

import numpy as np
from PySide6 import QtCore, QtWidgets

from ...multibody.suspension import car, dampers
from . import _plots, _timeline

__all__ = ['open_dampers']

COLORS = (_plots.CURRENT_COLOR, _plots.PREVIOUS_COLOR,
          (41, 137, 74), (156, 72, 169))


class _DamperDialog(QtWidgets.QDialog):

    seeked = QtCore.Signal(float)

    def __init__(self, parent, out):
        super().__init__(parent)
        self.out = out
        self.timeline = _timeline.Timeline(out['time'])
        self.setWindowTitle("Suspension and dampers")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(970, 680)
        layout = QtWidgets.QVBoxLayout(self)
        self.corner = QtWidgets.QComboBox()
        self.corner.addItems([n.replace('_', ' ').title()
                              for n in car.CORNERS])
        layout.addWidget(self.corner)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        controls = QtWidgets.QHBoxLayout()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Damper sample")
        self.slider.setToolTip("Seek the matching Log replay when visible. "
                               "3D shows the nearest saved pose.")
        self.slider.setRange(0, len(out['time']) - 1)
        controls.addWidget(self.slider, 1)
        self.sample = QtWidgets.QLabel()
        controls.addWidget(self.sample)
        layout.addLayout(controls)
        self.readout = QtWidgets.QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.plots = {}

        def page(title, specs):
            widget = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(widget)
            self.tabs.addTab(widget, title)
            for i, (key, label, units) in enumerate(specs):
                x = "Shaft speed (mm/s)" if key == 'hist' else "Replay (s)"
                plot = (_plots.KCPlot(label, x, units) if key == 'hist'
                        else _DamperTimePlot(label, x, units))
                if key != 'hist':
                    plot.selection_enabled = True
                    plot.seeked.connect(self._seek)
                grid.addWidget(plot, i // 2, i % 2)
                self.plots[key] = plot

        page("Damper", [
            ('travel', "Travel (+ bump)", "mm"),
            ('speed', "Shaft velocity (+ rebound)", "mm/s"),
            ('force', "Damper force (+ tension)", "N"),
            ('hist', "Shaft velocity histogram", "Records")])
        page("Stops and loads", [
            ('remaining', "Shaft travel left (- penetration)", "mm"),
            ('stop', "Stop force magnitude", "N"),
            ('load', "Wheel unloading from start", "N"),
            ('transfer', "Half of right minus left load", "N")])
        page("Body rates", [
            ('roll_rate', "Roll rate", "deg/s"),
            ('pitch_rate', "Pitch rate", "deg/s")])
        notes = QtWidgets.QLabel(
            "Simulation on a flat road. Travel sensors assume positive bump "
            "and align at the first valid pair. Zero simulated load alone "
            "cannot establish real wheel lift.")
        notes.setWordWrap(True)
        layout.addWidget(notes)
        self.corner.currentIndexChanged.connect(self._show_corner)
        self.slider.valueChanged.connect(self._slider_seek)
        self._show_corner(0)
        self.set_time(float(out['time'][0]))

    def follow_frame(self, run, seconds):
        if run is self.out:
            self.set_time(seconds)

    def set_time(self, seconds):
        """Show the nearest model sample without emitting a seek."""
        index = self.timeline.nearest(seconds)
        if self.slider.value() == index:
            return
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(index)
        self._show_sample(index)

    def _seek(self, seconds):
        self.set_time(seconds)
        self.seeked.emit(float(self.out['time'][self.slider.value()]))

    def _slider_seek(self, index):
        self._show_sample(index)
        self.seeked.emit(float(self.out['time'][index]))

    def _show_sample(self, index):
        run = self.out
        d = run['dampers']
        corner = self.corner.currentIndex()
        time = float(run['time'][index])
        self.sample.setText(f"Sample {index + 1}/{len(run['time'])}  "
                            f"{time:.3f} s")
        values = (
            f"Shaft {1000 * d['travel'][index, corner]:.2f} mm  |  "
            f"Wheel {1000 * run['travel'][index, corner]:.2f} mm  |  "
            f"Velocity {1000 * d['velocity'][index, corner]:.2f} mm/s  |  "
            f"Compression {d['compression'][index, corner]:.1f} N  |  "
            f"Rebound {d['rebound'][index, corner]:.1f} N  |  "
            f"Load {run['loads'][index, corner]:.1f} N")
        if np.isfinite(d['bump_remaining'][index, corner]):
            values += (f"  |  Bump left "
                       f"{1000 * d['bump_remaining'][index, corner]:.2f} mm"
                       f"  |  Droop left "
                       f"{1000 * d['droop_remaining'][index, corner]:.2f} mm"
                       f"  |  Stop {d['stop_force'][index, corner]:.1f} N")
        values += (f"  |  Roll {np.degrees(run['roll_rate'][index]):.2f} deg/s"
                   f"  |  Pitch {np.degrees(run['pitch_rate'][index]):.2f} "
                   "deg/s")
        self.readout.setText(values)
        for key, plot in self.plots.items():
            if key != 'hist':
                plot.set_cursor(time)

    def _show_corner(self, index):
        run = self.out
        d = run['dampers']
        time = run['time']

        def curves(key, *pairs):
            self.plots[key].set_curves([
                (label, x, y, COLORS[i], x is not time)
                for i, (label, x, y) in enumerate(pairs)])

        info = [f"Simulated {time[-1]:.2f} s",
                f"damper work {d['energy'][index]:.2f} J",
                f"zero load {d['unloaded'][:, index].sum()} records"]
        if run.get('stop_reason'):
            info.append("Partial: " + run['stop_reason'])
        travel = [('Shaft', time, 1000 * d['travel'][:, index]),
                  ('Wheel', time, 1000 * run['travel'][:, index])]
        for kind in ('shaft', 'wheel'):
            result = dampers.travel_comparison(run, index, kind)
            if result is not None:
                aligned, error = result
                travel.append(('Measured ' + kind, run['log_time'],
                               aligned * 1000))
                info.append(f"{kind} RMS error {error * 1000:.2f} mm")
        if len(travel) == 2:
            info.append("no measured travel")
        curves('travel', *travel)
        curves('speed', ('Shaft', time, 1000 * d['velocity'][:, index]))
        curves('force', ('Compression', time, d['compression'][:, index]),
               ('Rebound', time, d['rebound'][:, index]))
        edges = np.repeat(d['edges'] * 1000, 2)
        heights = np.r_[0, np.repeat(d['histogram'][index], 2), 0]
        self.plots['hist'].set_curves([('', edges, heights, COLORS[0], False)])

        stops = np.isfinite(d['bump_remaining'][0, index])
        if stops:
            engaged = d['engaged'][:, index]
            info.append(f"stop records: {(engaged < 0).sum()} bump, "
                        f"{(engaged > 0).sum()} droop")
            curves('remaining',
                   ('Bump', time, 1000 * d['bump_remaining'][:, index]),
                   ('Droop', time, 1000 * d['droop_remaining'][:, index]))
            curves('stop', ('Stop', time, d['stop_force'][:, index]))
        else:
            info.append("no stops fitted")
        for key in ('remaining', 'stop'):
            self.plots[key].setVisible(bool(stops))
        curves('load', ('Normal load', time, run['loads'][:, index]),
               ('Load loss', time, d['unloading'][:, index]))
        curves('transfer', ('Front', time, d['transfer'][:, 0]),
               ('Rear', time, d['transfer'][:, 1]))
        for key in ('roll_rate', 'pitch_rate'):
            rates = [('Simulated', time, np.degrees(run[key]))]
            if key in run['measured']:
                error = np.degrees(run['comparison'][key]['rms_error'])
                gyro = np.degrees(run['measured'][key])
                rates.append((f"Gyro (RMS error {error:.2f} deg/s)",
                              run['log_time'], gyro))
            curves(key, *rates)
        self.summary.setText("  |  ".join(info))
        self._show_sample(self.slider.value())


class _DamperTimePlot(_plots.ReplayPlot):
    _draw_legend = _plots.KCPlot._draw_legend


def open_dampers(parent, out):
    """Show a nonmodal snapshot of a successful session replay."""
    dialog = _DamperDialog(parent, out)
    dialog.show()
    return dialog

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
