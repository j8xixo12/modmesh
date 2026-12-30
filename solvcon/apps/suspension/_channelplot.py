# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
A plot of a log replay whose data the user picks: a :class:`~._plots.
ReplayPlot` with, in its top right corner, the list of the channels and a
button that removes the plot.
"""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QLabel,
                               QMenu, QTabWidget, QToolButton, QVBoxLayout,
                               QWidget, QWidgetAction)

from . import _channels
from . import _plots

__all__ = [
    'ChannelPlot',
]

COLORS = {
    'roll': _plots.CURRENT_COLOR, 'roll_rate': _plots.CURRENT_COLOR,
    'pitch': _plots.PREVIOUS_COLOR, 'pitch_rate': _plots.PREVIOUS_COLOR,
    'ax': (40, 130, 70), 'ay': (120, 60, 170),
    'wheel_angle': (40, 130, 70), 'steering_wheel': (120, 60, 170),
    'yaw_rate': (40, 130, 70), 'speed': (20, 130, 150),
    'heave': (190, 40, 60), 'rack': (20, 130, 150),
    'throttle': (40, 130, 70), 'pedal': (190, 40, 60),
    'clutch': (120, 60, 170), 'gear': (20, 130, 150),
    'rpm': _plots.CURRENT_COLOR, 'steering_torque': _plots.PREVIOUS_COLOR,
}
_WHEEL_COLORS = dict(zip(
    (wheel.lower() for wheel in _channels.WHEELS),
    (_plots.CURRENT_COLOR, _plots.PREVIOUS_COLOR,
     (40, 130, 70), (120, 60, 170))))
for _key, *_ in _channels.CHANNELS + _channels.OPTIONAL_CHANNELS:
    _suffix = _key.rsplit('_', 1)[-1]
    if _suffix in _WHEEL_COLORS:
        COLORS[_key] = _WHEEL_COLORS[_suffix]
    elif _suffix == 'log':
        COLORS[_key] = COLORS[_key.removesuffix('_log')]

#: The title of a plot whose data is not that of a plot a replay starts
#: with.
CHOSEN_TITLE = "Log replay: chosen data"
#: The plot is no lower than this (pixels): lower, its curves and their
#: names do not show.  Plots that do not fit the page at this height
#: scroll.
PLOT_HEIGHT_MIN = 110
#: Room for the axis labels of the plot, as (left, top, right, bottom)
#: pixels.  The bottom holds the tick labels alone: the plots of a replay
#: are one over the other, and the time axis is named once under them.
MARGINS = (58, 22, 12, 20)
#: The height (pixels) of the buttons: that of the title strip of the
#: plot they lie in.
BUTTON_HEIGHT = 20

#: The tool tip of a box that a unit other than the plot's disables.
OTHER_UNIT_TIP = "Another unit: add a plot for this channel"


class ChannelPlot(QFrame):
    """A plot over the time of a replay and the choice of its data.

    :ivar plot: The :class:`~._plots.ReplayPlot`.
    :ivar boxes: ``{channel key: QCheckBox}`` for the legacy catalog and
        any dynamic channels in the current replay.
    :ivar remove: The button that takes the plot away (:attr:`removed`).
    """

    removed = Signal()

    def __init__(self, keys, title=CHOSEN_TITLE, parent=None, *,
                 chosen_title=CHOSEN_TITLE):
        """
        :param keys: the catalog keys of the data shown
        :param title: the title while the data is ``keys``
        """
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self._keys = [key for key in keys]
        self._start = (tuple(keys), title)
        self._chosen_title = chosen_title
        self._channels = {}
        self._units = {key: unit for key, _, _, unit, _ in
                       _channels.CHANNELS + _channels.OPTIONAL_CHANNELS}
        self.plot = _plots.ReplayPlot(title, "", "")
        self.plot.MARGINS = MARGINS
        self.plot.setMinimumSize(200, PLOT_HEIGHT_MIN)
        # The buttons lie over the title strip of the plot, beside the
        # title: a row of their own takes the height of the plot away.
        self.data = QToolButton(self)
        self.data.setText("Data")
        self.data.setToolTip("Choose the data of this plot")
        self.data.setPopupMode(QToolButton.InstantPopup)
        self.data.setAutoRaise(True)
        self.remove = QToolButton(self)
        self.remove.setText("Remove")
        self.remove.setToolTip("Take this plot away")
        self.remove.setAutoRaise(True)
        self.remove.clicked.connect(lambda: self.removed.emit())
        # The list stays open while boxes are ticked: a menu of actions
        # closes at every one.
        menu = QMenu(self.data)
        board = QWidget()
        self._menu_layout = QVBoxLayout(board)
        self._menu_layout.setContentsMargins(0, 0, 0, 0)
        self._legacy_board = QWidget()
        self._menu_layout.addWidget(self._legacy_board)
        self._tabs = None
        self._dynamic_keys = ()
        grid = QGridLayout(self._legacy_board)
        self.boxes = {}
        # A column of the list for each group, its name on top.
        rows = {}
        for key, group, name, unit, _ in _channels.CHANNELS:
            if group not in rows:
                grid.addWidget(QLabel(f"<b>{group}</b>"), 0, len(rows))
                rows[group] = 1
            grid.addWidget(self._make_box(key, name, unit),
                           rows[group], list(rows).index(group))
            rows[group] += 1
        self._board_action = QWidgetAction(menu)
        self._board_action.setDefaultWidget(board)
        menu.addAction(self._board_action)
        self.data.setMenu(menu)
        self._enable_boxes()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.addWidget(self.plot, 1)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        layout.setSpacing(0)
        layout.addWidget(self.legend)
        for button in (self.data, self.remove):
            button.setFixedHeight(BUTTON_HEIGHT)
            # The audit of the layout takes a widget over another one
            # for a fault, but for one that says it is there by design.
            button.setProperty('overlay', True)
            button.adjustSize()
            button.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        right = self.width() - 3
        for button in (self.remove, self.data):
            right -= button.width()
            button.move(right, 2)
            right -= 2

    def keys(self):
        """The keys of the data picked, in the order of the picks."""
        return list(self._keys)

    def set_keys(self, keys, title=None):
        """Pick the data ``keys``."""
        self._keys = list(keys)
        if title is not None:
            self._start = (tuple(self._keys), title)
        for key, box in self.boxes.items():
            box.blockSignals(True)
            box.setChecked(key in self._keys)
            box.blockSignals(False)
        self._enable_boxes()
        self._draw()

    def _make_box(self, key, name, unit):
        box = QCheckBox(f"{name} [{unit}]")
        box.setChecked(key in self._keys)
        box.toggled.connect(lambda on: self._on_picked(key, on))
        self.boxes[key] = box
        return box

    def _update_dynamic_boxes(self):
        rows = [row for row in _channels.OPTIONAL_CHANNELS
                if row[0] in self._channels]
        keys = tuple(row[0] for row in rows)
        if keys == self._dynamic_keys:
            return
        for key in self._dynamic_keys:
            del self.boxes[key]
        self._dynamic_keys = keys
        if self._tabs is not None:
            self._tabs.removeTab(0)
            self._menu_layout.removeWidget(self._tabs)
            self._tabs.hide()
            self._tabs.deleteLater()
            self._tabs = None
        if not rows:
            self._menu_layout.addWidget(self._legacy_board)
            self._legacy_board.show()
        else:
            self._add_dynamic_tabs(rows)
        # QMenu caches the action size even when its widget's layout changes.
        menu = self.data.menu()
        menu.removeAction(self._board_action)
        menu.addAction(self._board_action)
        # Qt can cap a tabbed widget action at 640 px and clip its last column.
        menu.setMinimumWidth(self._tabs.minimumSizeHint().width()
                             if self._tabs is not None else 0)

    def _add_dynamic_tabs(self, rows):
        self._menu_layout.removeWidget(self._legacy_board)
        self._tabs = QTabWidget()
        self._tabs.addTab(self._legacy_board, "Replay")
        self._menu_layout.addWidget(self._tabs)
        group_rows = {}
        for key, group, name, unit, _ in rows:
            group_rows.setdefault(group, []).append((key, name, unit))
        for group, entries in group_rows.items():
            page = QWidget()
            grid = QGridLayout(page)
            self._tabs.addTab(page, group)
            for index, (key, name, unit) in enumerate(entries):
                row, column = divmod(index, 2)
                grid.addWidget(self._make_box(key, name, unit), row, column)

    def _enable_boxes(self):
        # One plot has one unit on its ordinate: the unit of the first
        # pick.  A box that is ticked stays enabled so it can be unticked.
        unit = next((self._units[key] for key in self._keys
                     if key in self.boxes), None)
        for key, box in self.boxes.items():
            compatible = unit is None or self._units[key] == unit
            available = not self._channels or key in self._channels
            box.setEnabled(box.isChecked() or (available and compatible))
            box.setToolTip("" if box.isChecked() or compatible
                           else OTHER_UNIT_TIP)

    def _on_picked(self, key, on):
        if on and key not in self._keys:
            # A missing dynamic pick must not block switching units, or
            # come back on the same axis as an incompatible replacement.
            self._keys = [picked for picked in self._keys
                          if picked in self.boxes or
                          self._units.get(picked) == self._units[key]]
            self._keys.append(key)
        elif not on and key in self._keys:
            self._keys.remove(key)
        self._enable_boxes()
        self._draw()

    def show_channels(self, channels):
        """Draw the picked data of ``channels`` (``{key: Channel}`` of
        :func:`._channels.replay_channels`); an empty dict draws nothing.
        The data picked stays picked for the next replay."""
        self._channels = dict(channels)
        self.plot.lift_time = getattr(channels, 'lift_time', None)
        self._update_dynamic_boxes()
        self._enable_boxes()
        self._draw()

    def _draw(self):
        shown = [self._channels[key] for key in self._keys
                 if key in self._channels]
        keys, title = self._start
        self.plot.set_title(title if tuple(self._keys) == keys
                            else self._chosen_title)
        self.plot.set_ylabel(_channels.axis_label(shown))
        curves = []
        entries = []
        for channel in shown:
            color = COLORS[channel.key]
            curves.append((channel.label, channel.time, channel.values,
                           color, channel.logged))
            ink = _plots.display_color(color, self.palette()).name()
            line = "- - -" if channel.logged else "&#9473;&#9473;"
            entries.append(f'<span style="color:{ink}">{line} '
                           f'{channel.label}</span>')
        self.plot.set_curves(curves)
        if self.plot.lift_time is not None:
            entries.append(f"First wheel lift: {self.plot.lift_time:.2f} s")
        self.legend.setText(" &nbsp; ".join(entries))
        self.legend.setVisible(bool(entries))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
