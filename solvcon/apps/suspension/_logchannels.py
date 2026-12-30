# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Channel selection and numerical summaries for comparison results."""

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)


def statistics(time, a, b):
    """Summarize finite samples without decimating the input arrays."""
    time, a, b = (np.asarray(v, dtype='float64') for v in (time, a, b))
    valid = np.isfinite(time) & np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        return None
    t, a, b = time[valid], a[valid], b[valid]
    d = b - a
    i = int(np.abs(d).argmax())

    def summary(x):
        return dict(min=float(x.min()), max=float(x.max()),
                    mean=float(x.mean()), rms=float(np.sqrt(np.mean(x * x))),
                    peak_to_peak=float(np.ptp(x)))
    return dict(a=summary(a), b=summary(b), difference=summary(d),
                rms_difference=float(np.sqrt(np.mean(b * b)) -
                                     np.sqrt(np.mean(a * a))),
                max_abs_difference=float(abs(d[i])), time=float(t[i]))


class ChannelManager(QWidget):
    """Search grouped model channels and add checked channels to the view."""

    add_requested = Signal(list)
    layers_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="Search channels")
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)
        self.channels = QListWidget()
        self.channels.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        layout.addWidget(self.channels)
        layers = QHBoxLayout()
        self.layers = {}
        for name in ('Log', 'A', 'B'):
            box = QCheckBox(name)
            box.setChecked(True)
            box.toggled.connect(self.layers_changed)
            self.layers[name] = box
            layers.addWidget(box)
        layout.addLayout(layers)
        self.add = QPushButton("Add selected channels")
        self.add.clicked.connect(self._add)
        layout.addWidget(self.add)

    def set_channels(self, channels, measured=()):
        self.channels.clear()
        for key, (a, _) in channels.items():
            item = QListWidgetItem(f"{a.group}: {a.label}")
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            note = ("A/B: 3 ms model samples, segment time [s]. "
                    "Body x forward, y left, z up. "
                    "Positive roll lifts the left; pitch lowers the nose. "
                    "Path: world axes relative to A at selection start. "
                    "Wheel travel: positive bump. Tire Fx/Fy: forward/left "
                    "contact tangents. Invalid samples excluded.")
            if key in measured:
                if key in ('steering_wheel', 'throttle', 'pedal', 'clutch',
                           'gear'):
                    note += (" Log: latest CAN value at sample time; "
                             "A/B: commands for the preceding interval. "
                             "Handwheel left positive, clutch engagement.")
                else:
                    note += (" Log: linear interpolation on CAN time. "
                             "Sensor axes and delays require verification.")
            item.setToolTip(f"{a.label} ({a.unit}). {note}")
            self.channels.addItem(item)
        self._filter(self.search.text())

    def _filter(self, text):
        for i in range(self.channels.count()):
            item = self.channels.item(i)
            item.setHidden(text.casefold() not in item.text().casefold())

    def _add(self):
        keys = [self.channels.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.channels.count())
                if self.channels.item(i).checkState() == Qt.CheckState.Checked]
        self.add_requested.emit(keys)


class WheelPanel(QWidget):
    """Read predicted channels for one selected wheel at the common cursor."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.wheel = QComboBox()
        self.wheel.addItems(('FL', 'FR', 'RL', 'RR'))
        self.wheel.currentIndexChanged.connect(self._update)
        layout.addWidget(self.wheel)
        self.values = QLabel("No comparison loaded")
        self.values.setWordWrap(True)
        layout.addWidget(self.values)
        self.loads = {}
        for name in ('FL', 'FR', 'RL', 'RR'):
            row = QHBoxLayout()
            select = QPushButton(name)
            select.clicked.connect(
                lambda checked=False, name=name:
                self.wheel.setCurrentText(name))
            row.addWidget(select)
            for source in ('A', 'B'):
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setFormat(f"{source}: %v")
                row.addWidget(bar)
                self.loads[name.lower(), source] = bar
            layout.addLayout(row)
        self._channels = {}
        self._index = 0

    def set_channels(self, channels):
        self._channels = channels
        self._index = 0
        self._update()

    def set_sample(self, index):
        self._index = index
        self._update()

    def _update(self):
        wheel = self.wheel.currentText().lower()
        load_values = {}
        for corner in ('fl', 'fr', 'rl', 'rr'):
            pair = self._channels.get(f'load_{corner}')
            if pair is not None:
                for source, channel in zip(('A', 'B'), pair):
                    load_values[corner, source] = channel.values[self._index]
        finite = [v for v in load_values.values() if np.isfinite(v)]
        scale = max([0.0, *finite])
        for key, bar in self.loads.items():
            value = load_values.get(key, np.nan)
            valid = np.isfinite(value)
            bar.setValue(round(1000 * max(0, value) / scale)
                         if valid and scale else 0)
            bar.setFormat(f"{key[1]}: {value:.4g} kN" if valid else
                          f"{key[1]}: unavailable")
        rows = [f"{wheel.upper()} predicted: A / B / B-A"]
        for prefix in ('load', 'travel', 'fx', 'fy', 'omega', 'slipx',
                       'slipy', 'sx', 'sy', 'tread_c', 'carcass_c',
                       'gas_c', 'tire_kpa', 'tire_wear', 'grip_factor'):
            pair = self._channels.get(f'{prefix}_{wheel}')
            if pair is None:
                continue
            a, b = pair
            av, bv = a.values[self._index], b.values[self._index]
            rows.append(f"{a.label}: {av:.4g} / {bv:.4g} / {bv - av:+.4g}")
        for axle, left, right in (('Front', 'fl', 'fr'),
                                  ('Rear', 'rl', 'rr')):
            lp = self._channels.get(f'load_{left}')
            rp = self._channels.get(f'load_{right}')
            if lp is not None and rp is not None:
                da, db = (r.values[self._index] - left.values[self._index]
                          for left, r in zip(lp, rp))
                rows.append(f"{axle} load right-left [kN]: "
                            f"{da:.4g} / {db:.4g} / {db - da:+.4g}")
        self.values.setText('\n'.join(rows) if len(rows) > 1 else
                            "No wheel data available")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
