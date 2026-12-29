"""Verify the native live loop with scripted clocks and no device access."""

import json
import os
import stat
import struct
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tracklab import devices, live


class Clock:
    ns = 10_000_000_000

    def monotonic_ns(self):
        return self.ns

    def monotonic(self):
        return self.ns / 1e9

    def thread_time_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(devices, "time", clock)
    fake_os = Mock(spec=os, wraps=os)
    fake_os.O_RDONLY = os.O_RDONLY
    fake_os.O_RDWR = os.O_RDWR
    fake_os.open.side_effect = AssertionError("unexpected device open")
    monkeypatch.setattr(devices, "os", fake_os)
    return clock


def test_mock_native_cli_and_dummy_force(capsys, monkeypatch):
    statuses = []
    run_live = live.run_live

    def run(**kwargs):
        return run_live(**kwargs, on_status=statuses.append)

    monkeypatch.setattr(live, "run_live", run)
    assert live.main(["--duration", "0.12"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "mock"
    assert report["samples"] == report["steps"] == report["publications"] == 40
    assert report["deadline_misses"] == report["worst_start_lag_ms"] == 0
    assert report["force_updates"] == 40
    assert report["force_submission_attempts"] == 40
    assert report["nonzero_force_updates"] > 30
    assert 0.019 < report["peak_force_nm"] <= 0.02
    assert [status.step for status in statuses] == list(range(1, 41))
    assert [s.snapshot["time"] for s in statuses] == pytest.approx(
        [index * 0.003 for index in range(1, 41)],
    )
    assert statuses[0].snapshot["throttle"] == 0.12
    assert statuses[-1].snapshot["throttle"] == 0.0
    assert statuses[-1].snapshot["brake"] == 0.1
    assert statuses[-1].snapshot["gear"] == 2
    assert statuses[0].force_nm == 0
    assert all(abs(a.force_nm - b.force_nm) <= 0.0151
               for a, b in zip(statuses, statuses[1:]))
    devices.os.open.assert_not_called()


def test_mock_command_uses_last_publication_only(clock):
    calls = []
    latest = []

    def poll():
        calls.append(len(latest))
        return dict(steer=len(latest) / 10)

    report = live.run_live(duration=0.009, mock_command=poll,
                           on_status=latest.append)
    assert report.reason == "duration"
    assert calls == [0, 1, 2]
    assert [s.snapshot["steer"] for s in latest] == [0.0, 0.1, 0.2]
    with pytest.raises(ValueError, match="mock_command"):
        live.run_live(config={}, mock_command=poll)
    with pytest.raises(ValueError, match="mock_command"):
        live.run_live(mock_command={})
    devices.os.open.assert_not_called()


def test_setup_override_is_forwarded(monkeypatch):
    setup = live.Setup(substeps=4)
    runner = Mock()
    runner.step.return_value = {"steering_torque": 0.0}
    build = Mock(return_value=runner)
    monkeypatch.setattr(live, "build", build)
    assert live.run_live(duration=0.003, setup=setup).reason == "duration"
    assert build.call_args.args[0] is setup


def test_mock_timing_rows_stop_on_third_step(monkeypatch, clock):
    rows = np.full((5, 3), 42, dtype="int64")
    calls = []

    def step(**command):
        calls.append(command)
        clock.ns += 3_000_000 if len(calls) == 3 else 500_000
        return {"steering_torque": 0.0}

    runner = SimpleNamespace(step=step)
    monkeypatch.setattr(live, "build", lambda setup: runner)
    disable = live._MockForce.disable

    def slow_cleanup(output):
        clock.ns += 200_000
        disable(output)

    monkeypatch.setattr(live._MockForce, "disable", slow_cleanup)
    report = live.run_live(duration=0.015, rows=rows)
    assert report.reason == "overrun"
    assert report.steps == 3 and report.publications == 2
    assert report.deadline_misses == 1
    assert report.detection_to_cleanup_ms == pytest.approx(0.2)
    np.testing.assert_array_equal(rows[:2], [
        [0, 500_000, 500_000], [3_000_000, 3_500_000, 500_000],
    ])
    assert np.all(rows[2:] == -1)
    devices.os.open.assert_not_called()


def test_mock_timing_rows_callback_and_finite_run(clock):
    rows = np.empty((3, 3), dtype="int64")

    def callback(status):
        clock.ns += 100_000

    report = live.run_live(duration=0.009, rows=rows, on_status=callback)
    assert report.reason == "duration"
    assert report.publications == 3
    assert report.detection_to_cleanup_ms is None
    np.testing.assert_array_equal(rows, [
        [0, 100_000, 100_000],
        [3_000_000, 3_100_000, 100_000],
        [6_000_000, 6_100_000, 100_000],
    ])
    devices.os.open.assert_not_called()


def test_mock_timing_rows_late_callback_and_validation(clock):
    rows = np.empty((2, 3), dtype="int64")

    def callback(status):
        if status.step == 2:
            clock.ns += 3_000_000

    report = live.run_live(duration=0.006, rows=rows, on_status=callback)
    assert report.reason == "overrun"
    assert report.publications == 2
    assert np.all(rows[0] >= 0) and np.all(rows[1] == -1)
    with pytest.raises(ValueError, match="mock"):
        live.run_live(config={}, rows=rows)
    with pytest.raises(ValueError, match="timing buffer"):
        live.run_live(duration=0.006, rows=np.empty((2, 3), dtype="float64"))
    devices.os.open.assert_not_called()


def _event(value, kind, index, stamp=0):
    return struct.pack("=IhBB", stamp, value, kind, index)


@pytest.fixture
def hardware(monkeypatch, clock):
    config = {
        "joystick": {
            "path": "/dev/input/by-id/fake-joystick",
            "wheel": dict(axis=0, right=1000, center=0, left=-1000,
                          max_angle_rad=2),
            "throttle": dict(axis=1, released=0, pressed=1000),
            "brake": dict(axis=2, released=1000, pressed=0),
            "clutch": dict(axis=3, released=0, pressed=1000),
            "shift_up": 4,
            "shift_down": 5,
            "deadman": 6,
            "timeout_s": 0.0055,
        },
        "force_feedback": {
            "enabled": True,
            "continuous_update_verified": True,
            "path": "/dev/input/by-id/fake-event-joystick",
            "calibration": dict(full_scale_nm=2, max_nm=0.1,
                                slew_nm_s=5, direction=16384),
        },
    }
    initial = b"".join(
        _event(value, 0x82, index)
        for index, value in enumerate((-500, 600, 750, 250))
    ) + _event(0, 0x81, 4) + _event(0, 0x81, 5) + _event(1, 0x81, 6)
    queue = deque()

    def read(fd, size):
        if clock.ns % 3_000_000 != 1_000_000:
            raise BlockingIOError
        event = queue.popleft() if queue else None
        if event is None:
            raise BlockingIOError
        return event

    devices.os.open.side_effect = lambda path, flags: (
        43 if path == config["force_feedback"]["path"] else 42
    )
    devices.os.read.side_effect = read
    devices.os.close.side_effect = lambda fd: None
    nodes = {
        "/sys/dev/char/13:0": "/sys/devices/fake/input/input8/js0",
        "/sys/dev/char/13:64": "/sys/devices/fake/input/input8/event0",
    }
    stats = {
        fd: SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(13, n))
        for fd, n in ((42, 0), (43, 64))
    }
    devices.os.fstat.side_effect = stats.__getitem__
    devices.os.stat.side_effect = lambda path: (
        stats[43] if path == config["force_feedback"]["path"] else stats[42]
    )
    devices.os.path.islink.side_effect = lambda path: True
    devices.os.path.realpath.side_effect = (
        lambda path, *, strict: nodes[path]
    )
    sink = Mock(shutdown_errors=[])
    backend = Mock(return_value=sink)
    real_backend = devices._EvdevConstant
    monkeypatch.setattr(devices, "_EvdevConstant", backend)
    commands = []

    def step(**command):
        commands.append((clock.ns, command))
        clock.ns += 1_000_000
        return {"steering_torque": 1.0}

    runner = SimpleNamespace(step=step)
    monkeypatch.setattr(live, "build", lambda setup: runner)
    return SimpleNamespace(config=config, initial=initial, queue=queue,
                           sink=sink, backend=backend, commands=commands,
                           runner=runner, nodes=nodes,
                           real_backend=real_backend)


@pytest.mark.parametrize("enable_ff", [False, True])
def test_hardware_mapping_pacing_and_output_gate(hardware, enable_ff):
    hardware.queue.extend([hardware.initial, None,
                           _event(1, 1, 4, stamp=1), None])
    reports = []
    report = live.run_live(config=hardware.config, enable_ff=enable_ff,
                           duration=0.009, on_status=reports.append)
    assert report.reason == "duration"
    assert report.mean_poll_to_step_ms == report.max_poll_to_step_ms == 1
    assert reports[0].poll_to_step_ms == reports[0].input_to_completion_ms == 1
    assert report.steps == report.publications == len(reports) == 3
    initial = dict(steer=1.0, throttle=0.6, brake=0.25, clutch=0.75, gear=0)
    assert hardware.commands == [
        (10_000_000_000, initial),
        (10_003_000_000, {**initial, "gear": 1}),
        (10_006_000_000, {**initial, "gear": 1}),
    ]
    devices.os.close.assert_called_once_with(42)
    if enable_ff:
        hardware.backend.assert_called_once_with(
            hardware.config["force_feedback"]["path"], 16384,
        )
        hardware.sink.close.assert_called_once()
        assert 0 < reports[1].force_nm <= 0.015
    else:
        hardware.backend.assert_not_called()
        assert report.force_updates == 0


def test_enable_flag_without_config_permission_opens_nothing(hardware):
    hardware.config["force_feedback"]["enabled"] = False
    with pytest.raises(ValueError, match="force_feedback.enabled"):
        live.run_live(config=hardware.config, enable_ff=True)
    hardware.backend.assert_not_called()
    devices.os.open.assert_not_called()


@pytest.mark.parametrize("verification", [None, False, 1, "true"])
def test_continuity_flag_required_before_hardware_open(hardware, verification):
    force = hardware.config["force_feedback"]
    if verification is None:
        del force["continuous_update_verified"]
    else:
        force["continuous_update_verified"] = verification
    with pytest.raises(ValueError, match="continuous_update_verified"):
        live.run_live(config=hardware.config, enable_ff=True)
    hardware.backend.assert_not_called()
    devices.os.open.assert_not_called()

    hardware.queue.append(hardware.initial)
    report = live.run_live(config=hardware.config, duration=0.003)
    assert report.reason == "duration"
    assert report.force_updates == 0
    hardware.backend.assert_not_called()


def test_deadman_must_not_be_a_shift_button(hardware):
    hardware.config["joystick"]["deadman"] = 4
    with pytest.raises(ValueError, match="distinct from shift"):
        live.run_live(config=hardware.config, enable_ff=True)
    devices.os.open.assert_not_called()


def test_uninitialized_input_cannot_arm_output(hardware):
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "invalid-input"
    assert report.steps == report.force_updates == 0
    hardware.backend.assert_not_called()
    devices.os.close.assert_called_once_with(42)


def test_slow_enable_closes_without_sending_force(hardware, clock):
    hardware.queue.append(hardware.initial)

    def enable(path, direction):
        clock.ns += 2_000_000
        return hardware.sink

    hardware.backend.side_effect = enable
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "overrun"
    assert report.steps == report.deadline_misses == 1
    assert report.publications == report.force_updates == 0
    hardware.sink.play.assert_not_called()
    hardware.sink.close.assert_called_once()
    devices.os.close.assert_called_once_with(42)


@pytest.mark.parametrize(("fault", "reason"), [
    ("stale", "invalid-input"),
    ("disconnect", "error"),
    ("interrupt", "interrupted"),
    ("output", "error"),
    ("slow-step", "overrun"),
    ("slow-callback", "overrun"),
])
def test_fault_stops_armed_output(hardware, clock, fault, reason):
    hardware.queue.extend([hardware.initial, None,
                           _event(1, 1, 4, stamp=1), None])
    if fault == "disconnect":
        hardware.queue.append(b"")
    if fault == "output":
        hardware.sink.play.side_effect = OSError("output gone")

    original_step = hardware.runner.step

    def step(**command):
        if fault == "slow-step" and len(hardware.commands) == 2:
            clock.ns += 3_000_000
        return original_step(**command)

    def status(value):
        if value.step == 2:
            if fault == "interrupt":
                raise KeyboardInterrupt
            if fault == "slow-callback":
                clock.ns += 3_000_000

    hardware.runner.step = step
    report = live.run_live(config=hardware.config, enable_ff=True,
                           on_status=status)
    assert report.reason == reason
    assert report.steps == (3 if fault in ("stale", "slow-step") else 2)
    assert report.publications == (1 if fault == "output"
                                   else 3 if fault == "stale" else 2)
    hardware.sink.close.assert_called_once()
    devices.os.close.assert_called_once_with(42)
    if reason == "overrun":
        assert report.deadline_misses == 1
        assert report.worst_deadline_overrun_ms == 1
        hardware.sink.play.assert_called_once()


@pytest.mark.parametrize("key", ["clutch", "shift_up", "shift_down",
                                 "deadman"])
def test_missing_hardware_mapping_opens_nothing(hardware, key):
    del hardware.config["joystick"][key]
    with pytest.raises(ValueError, match=key):
        live.run_live(config=hardware.config, enable_ff=(key == "deadman"))
    devices.os.open.assert_not_called()


@pytest.mark.parametrize("initially_held", [True, False])
def test_deadman_release_latches_for_the_run(hardware, initially_held):
    if initially_held:
        hardware.queue.extend([hardware.initial, None])
        released = _event(0, 1, 6, stamp=1)
    else:
        released = hardware.initial[:-8] + _event(0, 0x81, 6)
    hardware.queue.append(released + _event(1, 1, 6, stamp=2))
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "invalid-input"
    assert report.steps == int(initially_held)
    hardware.sink.play.assert_not_called()
    assert hardware.sink.close.call_count == int(initially_held)


@pytest.fixture
def evdev(monkeypatch, hardware):
    monkeypatch.setattr(devices, "_EvdevConstant", hardware.real_backend)
    monkeypatch.setattr(devices.platform, "machine", lambda: "x86_64")
    events = []
    upload = Mock()
    erase = Mock()

    def ioctl(fd, request, arg, mutate=False):
        assert fd == 43
        if request == devices._EVIOCGBIT_FF:
            arg[10] |= 4
        elif request == devices._EVIOCSFF:
            upload()
            struct.pack_into("@h", arg, 2, 5)
        else:
            assert request == devices._EVIOCRMFF
            erase()

    def write(fd, data):
        assert fd == 43
        events.append(struct.unpack("@llHHi", data)[-1])
        return len(data)

    monkeypatch.setattr(devices.fcntl, "ioctl", Mock(side_effect=ioctl))
    devices.os.write.side_effect = write
    return SimpleNamespace(events=events, upload=upload, erase=erase)


def test_mismatched_opened_device_never_arms(hardware, evdev):
    hardware.nodes["/sys/dev/char/13:64"] = (
        "/sys/devices/other/input/input9/event0"
    )
    hardware.queue.append(hardware.initial)
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "error"
    assert "not the same input device" in report.error
    devices.fcntl.ioctl.assert_not_called()
    assert evdev.events == []
    closed = [call.args[0] for call in devices.os.close.call_args_list]
    assert closed == [43, 42]


def test_retargeted_symlink_cannot_authorize_opened_fd(hardware, evdev):
    stat_path = devices.os.stat.side_effect
    joystick_path = hardware.config["joystick"]["path"]
    devices.os.stat.side_effect = lambda path: stat_path(joystick_path)
    hardware.queue.append(hardware.initial)
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "error"
    assert "does not match the configured symlink" in report.error
    devices.fcntl.ioctl.assert_not_called()
    assert evdev.events == []


@pytest.mark.parametrize("delay_ms", [2, 100])
def test_late_upload_reports_cleanup_failure(hardware, evdev, clock, delay_ms):
    hardware.queue.extend([hardware.initial, None, _event(1, 1, 4, 1), None])

    def slow_upload():
        clock.ns += delay_ms * 1_000_000

    evdev.upload.side_effect = slow_upload
    evdev.erase.side_effect = OSError("erase failed")
    devices.os.close.side_effect = OSError("close failed")
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "overrun"
    assert report.deadline_misses == 1
    assert report.max_force_submission_ms == delay_ms
    assert report.force_submission_attempts == 2
    assert report.publications == 1
    assert evdev.events == [0]
    evdev.erase.assert_called_once()
    assert report.shutdown_errors == [
        "FF erase: erase failed", "FF close: close failed",
        "joystick close: close failed",
    ]


def test_verified_device_can_submit_and_stop(hardware, evdev):
    hardware.queue.extend([hardware.initial, None, _event(1, 1, 4, 1), None])
    report = live.run_live(config=hardware.config, enable_ff=True,
                           duration=0.006)
    assert report.reason == "duration"
    assert report.nonzero_force_updates == 1
    assert evdev.events == [1, 0]
    evdev.erase.assert_called_once()


def test_release_during_upload_vetoes_play(hardware, evdev):
    hardware.queue.extend([hardware.initial, None, _event(1, 1, 4, 1), None])

    def release():
        batch = _event(0, 1, 6, 2) + _event(1, 1, 6, 3)
        devices.os.read.side_effect = [batch, BlockingIOError]

    evdev.upload.side_effect = release
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "invalid-input"
    assert report.publications == 1
    assert evdev.events == [0]
    evdev.erase.assert_called_once()


@pytest.mark.parametrize("during_upload", [False, True])
def test_release_vetoes_refresh_of_active_effect(
    hardware, evdev, during_upload,
):
    hardware.config["joystick"]["timeout_s"] = 0.020
    hardware.queue.extend([
        hardware.initial, None, _event(1, 1, 4, 1), None,
        _event(-490, 2, 0, 2), None,
    ])

    def release():
        batch = _event(0, 1, 6, 3) + _event(1, 1, 6, 4)
        devices.os.read.side_effect = [batch, BlockingIOError]

    step = hardware.runner.step

    def step_then_release(**command):
        snapshot = step(**command)
        if len(hardware.commands) == 3:
            if during_upload:
                evdev.upload.side_effect = release
            else:
                release()
        return snapshot

    hardware.runner.step = step_then_release
    report = live.run_live(config=hardware.config, enable_ff=True)
    assert report.reason == "invalid-input"
    assert report.publications == 2
    assert evdev.upload.call_count == 1 + during_upload
    assert evdev.events == [1, 0]
    evdev.erase.assert_called_once()
    closed = [call.args[0] for call in devices.os.close.call_args_list]
    assert closed == [43, 42]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
