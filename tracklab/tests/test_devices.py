"""Exercise Linux device protocols without opening hardware."""

import errno
import os
import struct
from collections import deque
from unittest.mock import Mock

import pytest

from tracklab import devices


SAFE = dict(steer=0.0, throttle=0.0, brake=0.0, clutch=0.0, gear=0)


@pytest.fixture(autouse=True)
def io(monkeypatch):
    fake_os = Mock(spec=os)
    for name in ("O_RDONLY", "O_RDWR"):
        setattr(fake_os, name, getattr(os, name))
    fake_os.fspath.side_effect = os.fspath
    fake_os.path = os.path
    fake_os.open.return_value = 42
    fake_os.write.side_effect = lambda fd, data: len(data)
    fake_os.read.side_effect = AssertionError("unscripted read")
    fake_ioctl = Mock(side_effect=AssertionError("unscripted ioctl"))
    monkeypatch.setattr(devices, "os", fake_os)
    monkeypatch.setattr(devices, "fcntl", Mock(ioctl=fake_ioctl))
    monkeypatch.setattr(devices, "sys", Mock(platform="linux"))
    monkeypatch.setattr(devices, "platform", Mock(machine=lambda: "x86_64"))
    monkeypatch.setattr(devices, "time", Mock(monotonic=lambda: 10.0))
    return fake_os, fake_ioctl


def _event(stamp, value, kind, index):
    return struct.pack("=IhBB", stamp, value, kind, index)


def _initial(stamp=1):
    return b"".join(
        _event(stamp, value, kind, index)
        for value, kind, index in (
            (-200, 0x82, 2), (500, 0x82, 4), (-100, 0x82, 1),
            (700, 0x82, 8), (1, 0x81, 3), (0, 0x81, 7),
        )
    )


@pytest.fixture
def joystick(io):
    queue = deque()

    def read(fd, size):
        assert fd == 42
        if not queue:
            raise BlockingIOError(errno.EAGAIN, "empty")
        data = queue.popleft()
        if isinstance(data, Exception):
            raise data
        assert len(data) <= size
        return data

    io[0].read.side_effect = read
    wheel = devices.WheelAxis(2, 800, -200, -1000, 2.0)
    throttle = devices.PedalAxis(4, 1000, 0)
    brake = devices.PedalAxis(1, -100, 900)
    clutch = devices.PedalAxis(8, 700, -300)
    js = devices.Joystick(
        "joystick", wheel=wheel, throttle=throttle, brake=brake,
        clutch=clutch, shift_up=3, shift_down=7, timeout_s=0.5,
    )
    return js, queue


def test_joystick_calibrated_inputs_and_gear_edges(io, joystick):
    js, queue = joystick
    assert js.poll(10.0) == SAFE
    io[0].open.assert_not_called()
    with js:
        queue.append(_initial(0xffffffff))
        assert js.poll(10.0) == {**SAFE, "throttle": 0.5, "clutch": 1.0}
        assert js.valid
        queue.extend((
            _event(0, -600, 2, 2) + _event(0, 1500, 2, 1)
            + _event(0, 200, 2, 8) + _event(0, 1, 1, 3),
            _event(1, 0, 1, 3) + _event(1, 1, 1, 3)
            + _event(1, 1, 1, 3),
        ))
        assert js.poll(10.1) == dict(
            steer=1.0, throttle=0.5, brake=1.0, clutch=0.5, gear=1,
        )
        for stamp in range(2, 12):
            queue.append(_event(stamp, 0, 1, 7)
                         + _event(stamp, 1, 1, 7))
        assert js.poll(10.2)["gear"] == -1
        for stamp in range(12, 24):
            queue.append(_event(stamp, 0, 1, 3)
                         + _event(stamp, 1, 1, 3))
        queue.append(_event(24, 300, 2, 2))
        result = js.poll(10.3)
        assert result["gear"] == 6
        assert result["steer"] == -1.0
    assert not js.valid
    io[0].open.assert_called_once_with(
        "joystick", os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC,
    )
    io[0].close.assert_called_once_with(42)


def test_joystick_missing_clutch_is_disengaged(io, joystick):
    _, queue = joystick
    js = devices.Joystick(
        "joystick", wheel=devices.WheelAxis(2, 800, -200, -1000, 2.0),
        throttle=devices.PedalAxis(4, 1000, 0),
        brake=devices.PedalAxis(1, -100, 900),
    )
    with js:
        queue.append(_initial())
        assert js.poll(10.0) == {**SAFE, "throttle": 0.5}


def test_joystick_expires_without_mapped_events(joystick):
    js, queue = joystick
    with js:
        queue.append(_initial())
        assert js.poll(10.0)["throttle"] == 0.5
        queue.append(_event(2, 100, 2, 99))
        assert js.poll(10.4)["throttle"] == 0.5
        assert js.poll(10.6) == SAFE
        assert not js.valid
        queue.append(_event(3, 800, 2, 4))
        assert js.poll(10.7)["throttle"] == 0.2


def test_live_freshness_cannot_be_revived_by_a_queued_event(joystick):
    js, queue = joystick
    with js:
        queue.append(_initial())
        js.poll(10.0, fail_stale=True)
        assert js.valid
        js.poll(10.4, fail_stale=True)
        queue.append(_event(2, 800, 2, 4))
        assert js.poll(10.5, fail_stale=True) == SAFE
        assert not js.valid
        assert len(queue) == 1


@pytest.mark.parametrize(("data", "now", "message"), [
    (b"", 10.1, "disconnected"),
    (OSError(errno.ENODEV, "removed"), 10.1, "removed"),
    (b"\0", 10.1, "malformed"),
    (_event(0, 2, 2, 4), 10.1, "out of order"),
    (_event(2, 2, 1, 3), 10.1, "invalid joystick button"),
    (_initial(2), 10.1, "queue overrun"),
    (_event(2, 2, 2, 4) * 129, 10.1, "poll overrun"),
    (_event(2, 2, 2, 4), 11.0, "clock reversed or stalled"),
    (b"", float("nan"), "invalid joystick poll time"),
])
def test_joystick_stream_fault_is_safe(io, joystick, data, now, message):
    js, queue = joystick
    with js:
        queue.append(_initial())
        assert js.poll(10.0)["throttle"] == 0.5
        queue.append(data)
        assert js.poll(now) == SAFE
        assert message in str(js.error)
        assert not js.valid
        assert js.poll(10.2) == SAFE
    io[0].close.assert_called_once_with(42)


def test_joystick_requires_initial_values(joystick):
    js, queue = joystick
    with js:
        queue.append(_event(1, -200, 0x82, 2))
        assert js.poll(10.0) == SAFE
        queue.append(_event(2, 100, 2, 4))
        assert js.poll(10.1) == SAFE
        assert "did not initialize" in str(js.error)


class FakeForce:
    def __init__(self, fake_os, fake_ioctl):
        self.log = []
        self.supported = True
        self.fail_play = None
        self.upload = Mock(return_value=5)
        fake_os.write.side_effect = self.write
        fake_os.close.side_effect = self.close
        fake_ioctl.side_effect = self.ioctl

    def ioctl(self, fd, request, arg, mutate=False):
        assert fd == 42
        if request == 0x80104535:
            assert mutate and len(arg) == 16
            if self.supported:
                arg[10] |= 4
        elif request == 0x40304580:
            assert mutate and len(arg) == 48
            assert struct.unpack_from("@H", arg, 0)[0] == 0x52
            effect_id = struct.unpack_from("@h", arg, 2)[0]
            assert effect_id in (-1, 5)
            assert struct.unpack_from("@H", arg, 4)[0] == 0x4000
            assert arg[6:10] == b"\0" * 4
            assert arg[12:16] == b"\0" * 4
            length = struct.unpack_from("@H", arg, 10)[0]
            level = struct.unpack_from("@h", arg, 16)[0]
            assert arg[18:] == b"\0" * 30
            self.log.append(("upload", level, length, effect_id))
            struct.pack_into("@h", arg, 2, self.upload())
        else:
            assert request == 0x40044581
            assert arg == 5
            self.log.append("erase")

    def write(self, fd, data):
        assert fd == 42
        sec, usec, kind, code, value = struct.unpack("@llHHi", data)
        assert (sec, usec, kind, code) == (0, 0, 0x15, 5)
        self.log.append(("play", value))
        if value and self.fail_play is not None:
            if isinstance(self.fail_play, Exception):
                raise self.fail_play
            return self.fail_play
        return len(data)

    def close(self, fd):
        assert fd == 42
        self.log.append("close")


@pytest.fixture
def force(io, monkeypatch):
    sink = FakeForce(*io)
    cfg = devices.ForceCalibration(8.0, 1.0, 5.0, 0x4000)
    stem = "/dev/input/by-id/fake"
    source = Mock(_path=stem + "-joystick", _input_parent="/sys/input8",
                  _clutch=object(), _buttons={1: -1, 2: 1}, _deadman=3,
                  _timeout=0.5, deadman_held=True, error=None,
                  fresh_until=20.0)
    monkeypatch.setattr(devices, "_input_parent", lambda *args: "/sys/input8")
    ff = devices.ForceFeedback(stem + "-event-joystick", cfg, source=source,
                               continuous_update_verified=True)
    update = ff.update

    def update_at(torque, stamp, now):
        clock = round(now * 1e9) if now < float("inf") else 10_020_000_000
        devices.time.monotonic_ns.return_value = clock
        return update(torque, stamp, now, deadline_ns=clock + 1_000_000)

    monkeypatch.setattr(ff, "update", update_at)
    return ff, sink


def test_force_requires_separate_enable_and_cleans_up(io, force):
    ff, sink = force
    with pytest.raises(RuntimeError, match="abnormal exit"):
        with ff:
            assert ff.update(1.0, 10.0, 10.0) == 0
            io[0].open.assert_not_called()
            assert not sink.log
            ff.enable()
            assert ff.enabled
            assert ff.update(1.0, 10.0, 10.0) == 0
            assert ff.update(1.0, 10.01, 10.01) > 0
            raise RuntimeError("abnormal exit")
    assert not ff.enabled
    assert sink.log[-3:] == [("play", 0), "erase", "close"]
    ff.disable()
    io[0].open.assert_called_once_with(
        "/dev/input/by-id/fake-event-joystick",
        os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC,
    )
    io[0].close.assert_called_once_with(42)


def test_force_slew_clamp_polarity_and_watchdog(force):
    ff, sink = force
    with ff:
        ff.enable()
        assert ff.update(100.0, 10.0, 10.0) == 0
        torques = [0.0]
        for tick in range(1, 100):
            now = 10.0 + tick * 0.01
            demand = 100.0 if tick <= 50 else -100.0
            actual = ff.update(demand, now, now)
            torques.append(actual)
            if tick == 1:
                assert 0 < actual <= 0.05
            assert abs(actual) <= 1.0
        assert actual == pytest.approx(-1.0, abs=8 / 32767)
        effects = [entry for entry in sink.log if entry[0] == "upload"]
        assert all(entry[2] == 60 for entry in effects)
        assert all(abs(a - b) <= 206 * 8 / 32767
                   for a, b in zip(torques, torques[1:]))
        # No calls during the pause. The last effect is a single short play;
        # resuming after its expiry must start the ramp from zero.
        assert sink.log[-1] == ("play", 1)
        assert ff.update(-100.0, 11.1, 11.1) == 0
        assert sink.log[-2:] == [("play", 0), "erase"]
        assert -0.051 < ff.update(-100.0, 11.11, 11.11) < 0


def test_force_updates_keep_same_effect_until_expiry(force):
    ff, sink = force
    with ff:
        ff.enable()
        assert ff.update(1.0, 10.0, 10.0) == 0
        assert ff.update(1.0, 10.01, 10.01) > 0
        assert ff.update(1.0, 10.02, 10.02) > 0
        assert sink.log == [
            ("upload", 204, 60, -1), ("play", 1),
            ("upload", 409, 60, 5), ("play", 1),
        ]
        assert ff.update(1.0, 10.081, 10.081) == 0
        assert sink.log[4:] == [("play", 0), "erase"]
        assert 0 < ff.update(1.0, 10.091, 10.091) <= 0.05
        assert sink.log[6:] == [("upload", 204, 60, -1), ("play", 1)]
    assert sink.log[8:] == [("play", 0), "erase", "close"]


@pytest.mark.parametrize("fault", [
    "ioctl", "exception", "new-id", "expiry", "late",
])
def test_force_refresh_failure_cleans_up_existing_effect(force, fault):
    ff, sink = force
    ff.enable()
    assert ff.update(1.0, 10.0, 10.0) == 0
    assert ff.update(1.0, 10.01, 10.01) > 0
    if fault == "ioctl":
        sink.upload.side_effect = OSError("update failed")
    elif fault == "exception":
        sink.upload.side_effect = RuntimeError("unexpected failure")
    elif fault == "new-id":
        sink.upload.return_value = 7
    else:
        def delay():
            # For expiry, cross the old watchdog but stay within the slot.
            devices.time.monotonic_ns.return_value = (
                10_070_250_000 if fault == "expiry" else 10_021_000_000
            )
            return 5

        sink.upload.side_effect = delay
    now = 10.0695 if fault == "expiry" else 10.02
    if fault == "exception":
        with pytest.raises(RuntimeError, match="unexpected failure"):
            ff.update(1.0, now, now)
    else:
        assert ff.update(1.0, now, now) == 0
        assert isinstance(ff.error, OSError)
        if fault == "expiry":
            assert "effect expired" in str(ff.error)
        if fault == "late":
            assert "deadline expired" in str(ff.error)
    assert not ff.enabled
    assert [entry[0] for entry in sink.log if isinstance(entry, tuple)] == [
        "upload", "play", "upload", "play",
    ]
    assert sink.log[-3:] == [("play", 0), "erase", "close"]


@pytest.mark.parametrize(("torque", "stamp", "now"), [
    (None, None, 10.03),
    (float("nan"), 10.03, 10.03),
    (float("inf"), 10.03, 10.03),
    (1.0, float("nan"), 10.03),
    (1.0, 10.04, 10.03),
    (1.0, 10.00, 10.03),
    (1.0, 10.01, 10.12),
    (1.0, 10.01, 10.01),
    (1.0, 10.02, float("inf")),
])
def test_force_invalid_or_stale_state_stops(force, torque, stamp, now):
    ff, sink = force
    with ff:
        ff.enable()
        assert ff.update(1.0, 10.0, 10.0) == 0
        assert ff.update(1.0, 10.01, 10.01) > 0
        assert ff.update(torque, stamp, now) == 0
        assert sink.log[-2:] == [("play", 0), "erase"]


def test_force_watchdog_does_not_outlive_state_freshness(force):
    ff, sink = force
    with ff:
        ff.enable()
        assert ff.update(1.0, 10.0, 10.04) == 0
        assert ff.update(1.0, 10.0, 10.075) > 0
        assert sink.log[-2][0] == "upload"
        assert 23 <= sink.log[-2][2] <= 24
        assert ff.update(1.0, 10.0, 10.101) == 0
        assert sink.log[-2:] == [("play", 0), "erase"]


def test_force_watchdog_reserves_time_before_input_expires(force):
    ff, sink = force
    ff._source.fresh_until = 10.017
    with ff:
        ff.enable()
        assert ff.update(1.0, 10.0, 10.0) == 0
        assert ff.update(1.0, 10.01, 10.01) > 0
        assert sink.log[-2][0] == "upload"
        assert 5 <= sink.log[-2][2] <= 6


@pytest.mark.parametrize("failure", [OSError(errno.ENODEV, "removed"), 0])
def test_force_write_failure_disarms(force, failure):
    ff, sink = force
    ff.enable()
    assert ff.update(1.0, 10.0, 10.0) == 0
    sink.fail_play = failure
    assert ff.update(1.0, 10.01, 10.01) == 0
    assert not ff.enabled
    assert isinstance(ff.error, OSError)
    assert sink.log[-4:] == [("play", 1), ("play", 0), "erase", "close"]
    assert ff.update(1.0, 10.02, 10.02) == 0


def test_force_rejects_unsupported_device(force):
    ff, sink = force
    sink.supported = False
    with pytest.raises(OSError, match="does not support FF_CONSTANT"):
        ff.enable()
    assert not ff.enabled
    assert sink.log == ["close"]


def test_force_enable_without_verified_source_opens_nothing(io):
    cfg = devices.ForceCalibration(8.0, 1.0, 5.0, 0x4000)
    ff = devices.ForceFeedback("evdev", cfg, continuous_update_verified=True)
    with pytest.raises(devices.UnsafeInput, match="verified input"):
        ff.enable()
    io[0].open.assert_not_called()


@pytest.mark.parametrize("verification", [{}, *(
    {"continuous_update_verified": value}
    for value in (False, 1, "true", None)
)])
def test_force_requires_continuity_acknowledgement(io, force, verification):
    armed, _ = force
    ff = devices.ForceFeedback(armed._path, armed._calibration,
                               source=armed._source, **verification)
    with pytest.raises(devices.UnsafeInput,
                       match="continuous_update_verified"):
        ff.enable()
    io[0].open.assert_not_called()
    io[1].assert_not_called()


@pytest.mark.parametrize("values", [
    (8.0, 2.1, 5.0, 0), (1.0, 1.1, 5.0, 0), (8.0, 1.0, 10.1, 0),
    (8.0, 1.0, float("inf"), 0), (8.0, 1.0, 5.0, -1),
    (True, 1.0, 5.0, 0), (8.0, True, 5.0, 0), (8.0, 1.0, True, 0),
    (8.0, 1.0, 5.0, True),
])
def test_force_rejects_invalid_calibration(values):
    with pytest.raises(ValueError):
        devices.ForceCalibration(*values)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
