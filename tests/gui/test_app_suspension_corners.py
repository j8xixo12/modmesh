# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Edit a named corner on the Driving map."""

import pytest

from solvcon import pilot, testing
from solvcon.multibody.suspension import racechrono as rc


pytestmark = pytest.mark.skipif(not pilot.enable, reason="requires pilot")


@testing.requires_live_window
def test_edit_gates(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _corners

    pilot.RManager.instance.setUp()
    path = tmp_path / 'map.csv'
    path.write_text('time (s),lap_number,latitude (deg),longitude (deg)\n'
                    + ''.join(f'{n * 9 + i},{n},0,{i / 10000}\n'
                              for n in range(3) for i in range(9)))
    dialog = _corners.open_corners(None, rc.read_csv(path), 1, None)
    try:
        QApplication.processEvents()
        assert not dialog.isModal()
        dialog.laps.item(0).setCheckState(Qt.CheckState.Checked)
        view = dialog.map
        project = view._mapper(view._lineplot_rect())
        for index in (1, 4, 7):
            QTest.mouseClick(view, Qt.MouseButton.RightButton,
                             pos=project(*view.path[index]).toPoint())
        QApplication.processEvents()
        assert view.indices == [1, 4, 7]
        assert "Missing GPS accuracy" in dialog.warning.text()
        assert "m/s" not in dialog.laps.item(0).text()
        segment = dialog.table.item(3, 0)
        assert segment and segment.text() == '6.000'
        dialog.name.setText("Hairpin")
        dialog._add()
        assert dialog.table.rowCount() == 0
        assert not dialog.play.isEnabled()
        assert not view.positions
        dialog.names.setCurrentIndex(0)
        assert view.indices == [1, 4, 7]
        dialog.gate.setCurrentIndex(2)
        QTest.mouseClick(view, Qt.MouseButton.RightButton,
                         pos=project(*view.path[6]).toPoint())
        segment = dialog.table.item(3, 0)
        assert segment and segment.text() == '5.000'
    finally:
        dialog.close()
        QApplication.processEvents()


@testing.requires_live_window
def test_compare_elapsed_time(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _corners

    pilot.RManager.instance.setUp()
    path = tmp_path / 'lines.csv'
    rows = ['timestamp,lap_number,latitude,longitude,speed,accuracy',
            's,,rad,rad,m/s,m', ',,GPS,GPS,CAN,GPS']
    for n, step in enumerate((10, 10, 5, 10, 10)):
        y = (0, 0, 4, 30, 0)[n]
        for x in range(0, 201, step):
            if n == 2:
                x += 2.5
            rows.append(f"{(len(rows) - 3) / 2},{n},{y / rc.EARTH_RADIUS},"
                        f"{x / rc.EARTH_RADIUS},{step * 2},1")
    path.write_text('\n'.join(rows))
    dialog = _corners.open_corners(None, rc.read_csv(path), 1, 0)
    try:
        QApplication.processEvents()
        view = dialog.map
        other = dialog.laps.item(1)
        other.setCheckState(Qt.CheckState.Checked)
        dialog.laps.item(2).setCheckState(Qt.CheckState.Checked)
        assert list(view.labels()) == ['Lap 1', 'Lap 2', 'Lap 3']
        for index in (3, 6, 9):
            dialog._place(index)
        QApplication.processEvents()
        assert 'no crossing' in dialog.status.text()
        assert list(view.labels()) == ['Lap 1', 'Lap 2']
        assert view.colors[1] != view.colors[2]
        first = dialog.table.horizontalHeaderItem(0)
        second = dialog.table.horizontalHeaderItem(1)
        assert first and first.text() == 'Lap 2'
        assert second and second.text() == 'N'
        full = view.limits()
        dialog.focus.click()
        assert view.limits().xmax - view.limits().xmin < full.xmax - full.xmin
        assert view.positions[2][0] == pytest.approx(view.positions[1][0])
        dialog.progress.setValue(1000)
        x, y = view.positions[1]
        assert view.positions[2] == pytest.approx((x - 10, y + 4))
        assert '10.0 m/s' in other.text()
        height = dialog.laps.visualItemRect(other).height()
        assert 'vs ref' not in other.text()
        dialog.progress.setValue(3200)
        assert view.positions[1] == pytest.approx(view.path[9])
        assert view.positions[2][0] < view.path[9, 0]
        # The sampled apex timing intervals still overlap.
        assert 'vs ref' not in other.text()
        dialog.progress.setValue(dialog.progress.maximum() - 50)
        dialog.play.click()
        QTest.qWait(200)
        assert not dialog.timer.isActive()
        assert 'Exit vs ref ~+3.00 s' in other.text()
        assert dialog.laps.visualItemRect(other).height() == height
        assert view.positions[2][0] == pytest.approx(view.path[9, 0])
        dialog.play.click()
        QTest.qWait(100)
        dialog.play.click()
        assert 0 < dialog.progress.value() < dialog.progress.maximum()
        assert not dialog.timer.isActive()
        dialog.play.click()
        QTest.keyClick(dialog.progress, Qt.Key.Key_End)
        assert not dialog.timer.isActive()
        assert dialog.progress.value() == dialog.progress.maximum()
        dialog.play.click()
        other.setCheckState(Qt.CheckState.Unchecked)
        assert not dialog.timer.isActive()
        assert list(view.positions) == [1]
        dialog._place(2)
        assert not dialog.progress.isEnabled()
        assert not view.positions
    finally:
        dialog.close()
        QApplication.processEvents()


@testing.requires_live_window
def test_gate_clock_and_line_range(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _corners

    pilot.RManager.instance.setUp()
    path = tmp_path / 'gates.csv'
    rows = ['timestamp,lap_number,latitude,longitude,brake_pos,accuracy',
            's,,rad,rad,%,m', ',,GPS,GPS,CAN,GPS']
    for n, y in enumerate((0, 0, 1.5, -1.5, 0)):
        for i in range(20):
            brake = 80 if 7 <= i < 12 else 0
            rows.append(f'{(20 * n + i) / 10},{n},{y / rc.EARTH_RADIUS},'
                        f'{i / rc.EARTH_RADIUS},{brake},1')
    path.write_text('\n'.join(rows))
    dialog = _corners.open_corners(None, rc.read_csv(path), 1, None)
    try:
        for n in (2, 3):
            dialog.items[n].setCheckState(Qt.CheckState.Checked)
        for index in (3, 7, 12):
            dialog._place(index)
        ref = dialog.items[1]
        dialog.progress.setValue(399)
        assert 'Brake 0.0%' in ref.text()
        dialog.progress.setValue(400)
        assert 'Brake 80.0%' in ref.text()
        assert 'Apex to exit' in ref.text()
        dialog.progress.setValue(900)
        assert 'Brake 0.0%' in ref.text()
        assert '  Exit\n' in ref.text()

        table = dialog.table
        labels = [table.verticalHeaderItem(i).text()
                  for i in range(table.rowCount())]
        row = labels.index('Apex left (m)')
        assert table.item(row, 0) is None
        assert table.item(row, 1) is None
        cell = table.item(row, table.columnCount() - 1)
        assert cell is not None and cell.text() == '1.000'
    finally:
        dialog.close()
        QApplication.processEvents()


@testing.requires_live_window
def test_live_inputs(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from solvcon.apps.suspension import _corners

    pilot.RManager.instance.setUp()
    path = tmp_path / 'inputs.csv'
    rows = ['timestamp,lap_number,latitude,longitude,steering_angle,'
            'accelerator_pos,brake_pos,throttle_pos,gyro_z,drift_angle,speed',
            's,,deg,deg,deg,%,%,%,deg/s,deg,m/s',
            ',,GPS,GPS,CAN,CAN,CAN,CAN,Phone,GPS,CAN']
    for n in range(4):
        for i in range(9):
            wheel = '' if i == 4 else str(-10 * i * n)
            brake = 101 if i == 5 else 80 - i * 10
            speed = '' if i == 4 else str(i + 20)
            rows.append(f'{9 * n + i},{n},0,{i / 10000},{wheel},{i * n},'
                        f'{brake},{i * 10},-12,3,{speed}')
    path.write_text('\n'.join(rows))
    dialog = _corners.open_corners(None, rc.read_csv(path), 1, None)
    try:
        other = dialog.items[2]
        other.setCheckState(Qt.CheckState.Checked)
        for index in (1, 4, 7):
            dialog._place(index)
        QApplication.processEvents()
        lap_rect = dialog.laps.visualItemRect(other)
        dialog.progress.setValue(1500)
        assert 'Entry 1.00   Now 2.50   Exit 7.00 s' in other.text()
        assert 'Wheel -25.0 deg' in dialog.items[1].text()
        for text in ('Speed 22.5 m/s', 'Wheel -50.0 deg',
                     'Accel pedal 4.0%', 'Brake 60.0%',
                     'Throttle 20.0%', 'Device Z -12.0 deg/s',
                     'Drift +3.0 deg'):
            assert text in other.text()
        dialog.progress.setValue(2500)
        assert 'Wheel --' in other.text()
        assert 'Speed --' in other.text()
        dialog.progress.setValue(4000)
        assert 'Brake --' in other.text()
        dialog.progress.setValue(6000)
        QApplication.processEvents()
        assert 'Wheel -140.0 deg' in other.text()
        assert dialog.laps.visualItemRect(other) == lap_rect
        assert dialog.laps.horizontalScrollBar().maximum() == 0
        dialog.rate.setCurrentText('0.25x')
        dialog.play.click()
        QTest.qWait(100)
        before = dialog.clock.elapsed()
        dialog._tick()
        assert round(before / 4) <= dialog.progress.value()
        assert dialog.progress.value() <= round(dialog.clock.elapsed() / 4)
        dialog.rate.setCurrentText('0.5x')
        assert dialog.timer.isActive()
    finally:
        dialog.close()
        QApplication.processEvents()


def test_missing_position(tmp_path):
    from PySide6.QtWidgets import QApplication, QLabel
    from solvcon.apps.suspension import _corners

    pilot.RManager.instance.setUp()
    path = tmp_path / 'no_map.csv'
    path.write_text('time (s),speed (m/s)\n0,1\n1,2\n')
    dialog = _corners.open_corners(None, rc.read_csv(path), 1, 0)
    try:
        label = dialog.findChild(QLabel)
        assert label and 'GPS' in label.text()
    finally:
        dialog.close()
        QApplication.processEvents()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
