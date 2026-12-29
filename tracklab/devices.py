"""Opt-in Linux joystick input and constant-force wheel output."""

import fcntl
import math
import os
import platform
import re
import stat
import struct
import sys
import time
from dataclasses import dataclass


_OPEN_FLAGS = os.O_NONBLOCK | os.O_CLOEXEC
_JS_EVENT = struct.Struct("=IhBB")
_JS_BUTTON = 1
_JS_AXIS = 2
_JS_INIT = 0x80
_JS_MAX_EVENTS = 128
_BY_ID = "/dev/input/by-id"
_SAFE = dict(steer=0.0, throttle=0.0, brake=0.0, clutch=0.0, gear=0)


def _finite(value):
    try:
        return isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        return False


def _index(value):
    if type(value) is not int or not 0 <= value <= 255:
        raise ValueError("joystick axis and button indices must be 0-255")


def _raw(*values):
    if any(type(v) is not int or not -32768 <= v <= 32767 for v in values):
        raise ValueError("calibration endpoints must be signed 16-bit ints")


@dataclass(frozen=True)
class WheelAxis:
    """Raw right, center and left positions; angle at either stop in rad."""

    axis: int
    right: int
    center: int
    left: int
    max_angle_rad: float

    def __post_init__(self):
        _index(self.axis)
        _raw(self.right, self.center, self.left)
        if (not min(self.right, self.left) < self.center
                < max(self.right, self.left)):
            raise ValueError("wheel center must be between its endpoints")
        if not _finite(self.max_angle_rad) or self.max_angle_rad <= 0:
            raise ValueError("wheel angle must be positive and finite")

    def _angle(self, raw):
        left = (raw - self.center) / (self.left - self.center)
        if left >= 0:
            return min(1.0, left) * self.max_angle_rad
        right = (raw - self.center) / (self.right - self.center)
        return -min(1.0, right) * self.max_angle_rad


@dataclass(frozen=True)
class PedalAxis:
    """Raw released and pressed endpoints, in either polarity."""

    axis: int
    released: int
    pressed: int

    def __post_init__(self):
        _index(self.axis)
        _raw(self.released, self.pressed)
        if self.released == self.pressed:
            raise ValueError("pedal endpoints must differ")

    def _travel(self, raw):
        travel = (raw - self.released) / (self.pressed - self.released)
        return max(0.0, min(1.0, travel))


class _JoystickState:
    def __init__(self, axes, buttons, deadman):
        self.axes = dict.fromkeys(axes)
        self.buttons = dict.fromkeys(buttons)
        self.steps = buttons
        self.deadman = deadman
        if deadman is not None:
            self.buttons[deadman] = None
        self.released = False
        self.initial_events = set()
        self.timestamp = None
        self.initializing = True
        self.gear = 0

    @property
    def ready(self):
        return (None not in self.axes.values()
                and None not in self.buttons.values())

    def accept(self, stamp, value, kind, index):
        initial = bool(kind & _JS_INIT)
        kind &= ~_JS_INIT
        if kind not in (_JS_AXIS, _JS_BUTTON):
            raise ValueError("invalid joystick event type")
        if kind == _JS_BUTTON and value not in (0, 1):
            raise ValueError("invalid joystick button state")
        if initial:
            key = (kind, index)
            if not self.initializing or key in self.initial_events:
                raise ValueError("joystick queue overrun")
            self.initial_events.add(key)
        else:
            if not self.ready:
                raise ValueError("joystick mapping did not initialize")
            self.initializing = False
        if (self.timestamp is not None
                and (stamp - self.timestamp) % (1 << 32) >= (1 << 31)):
            raise ValueError("joystick events are out of order")
        self.timestamp = stamp
        if kind == _JS_AXIS and index in self.axes:
            self.axes[index] = value
            return True
        if kind == _JS_BUTTON and index in self.buttons:
            if index == self.deadman:
                if not value:
                    self.released = True
            elif not initial and value and not self.buttons[index]:
                step = self.steps[index]
                self.gear = max(-1, min(6, self.gear + step))
            self.buttons[index] = value
            return True
        return False


def _by_id_stem(path, suffix):
    directory, name = os.path.split(path)
    if directory != _BY_ID or not name.endswith(suffix) or name == suffix:
        raise ValueError("FF needs paired /dev/input/by-id joystick paths")
    return name[:-len(suffix)]


def _input_parent(fd, path, interface):
    opened = os.fstat(fd)
    selected = os.stat(path)
    if (not os.path.islink(path) or not stat.S_ISCHR(opened.st_mode)
            or not stat.S_ISCHR(selected.st_mode)
            or opened.st_rdev != selected.st_rdev):
        raise OSError("opened device does not match the configured symlink")
    number = f"{os.major(opened.st_rdev)}:{os.minor(opened.st_rdev)}"
    node = os.path.realpath(f"/sys/dev/char/{number}", strict=True)
    parent, name = os.path.split(node)
    if (not re.fullmatch(interface + r"\d+", name)
            or not re.fullmatch(r"input\d+", os.path.basename(parent))):
        raise OSError("unexpected sysfs input interface")
    return parent


class Joystick:
    """Read an explicitly selected Linux joydev path without blocking.

    Call :meth:`open` or use a context manager to opt in. Pass the current
    ``time.monotonic()`` to each poll, sampled after opening. Joydev reports
    changes only; after ``timeout_s`` without a mapped event, the controls
    go neutral until a mapped event arrives. A stalled poll loop, malformed
    stream, overrun or disconnect closes the device and clears :attr:`valid`.
    Call :meth:`open` to reconnect after inspecting :attr:`error`.
    """

    def __init__(self, path, *, wheel, throttle, brake, clutch=None,
                 shift_up=None, shift_down=None, deadman=None, timeout_s=1.0,
                 verify_identity=False):
        axes = [wheel.axis, throttle.axis, brake.axis]
        if clutch is not None:
            axes.append(clutch.axis)
        if len(set(axes)) != len(axes):
            raise ValueError("mapped joystick axes must be distinct")
        buttons = {}
        for index, step in ((shift_down, -1), (shift_up, 1)):
            if index is not None:
                _index(index)
                if index in buttons:
                    raise ValueError("shift buttons must be distinct")
                buttons[index] = step
        if deadman is not None:
            _index(deadman)
            if deadman in buttons:
                raise ValueError("deadman must be distinct from shift buttons")
        if not _finite(timeout_s) or timeout_s <= 0:
            raise ValueError("joystick timeout must be positive and finite")
        self._path = os.fspath(path)
        self._wheel = wheel
        self._throttle = throttle
        self._brake = brake
        self._clutch = clutch
        self._axes = axes
        self._buttons = buttons
        self._deadman = deadman
        self._timeout = timeout_s
        self._verify_identity = verify_identity
        self._input_parent = None
        self._fd = None
        self._valid = False
        self.error = None
        self.shutdown_errors = []

    @property
    def valid(self):
        """Whether the last poll returned fresh, initialized controls."""
        return self._valid

    @property
    def deadman_held(self):
        """A release latches false until the input is explicitly reopened."""
        return (self.valid and self._deadman is not None
                and self._state.buttons[self._deadman] == 1
                and not self._state.released)

    @property
    def fresh_until(self):
        """Drain-clock freshness deadline for the last valid controls."""
        return self._seen + self._timeout if self.valid else None

    def open(self):
        if self._fd is not None:
            return
        if sys.platform != "linux":
            raise OSError("joydev requires Linux")
        self._state = _JoystickState(self._axes, self._buttons, self._deadman)
        self._seen = None
        self._polled = time.monotonic()
        self._fd = os.open(self._path, os.O_RDONLY | _OPEN_FLAGS)
        self.error = None
        self.shutdown_errors.clear()
        try:
            if self._verify_identity:
                self._input_parent = _input_parent(self._fd, self._path, "js")
        except BaseException:
            self.close()
            raise

    def close(self):
        self._valid = False
        fd, self._fd = self._fd, None
        self._input_parent = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError as exc:
                self.shutdown_errors.append(f"joystick close: {exc}")

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def _drain(self):
        remaining = _JS_MAX_EVENTS
        seen = False
        while True:
            try:
                chunk = os.read(self._fd, (remaining + 1) * _JS_EVENT.size)
            except BlockingIOError:
                return seen
            if not chunk:
                raise OSError("joystick disconnected")
            count, tail = divmod(len(chunk), _JS_EVENT.size)
            if tail or count > remaining:
                raise ValueError("malformed joystick read or poll overrun")
            remaining -= count
            for event in _JS_EVENT.iter_unpack(chunk):
                seen |= self._state.accept(*event)

    def poll(self, now, *, fail_stale=False):
        """Return steer (rad, positive left), pedals (0-1) and gear."""
        self._valid = False
        if self._fd is None:
            return _SAFE.copy()
        try:
            if not _finite(now) or now < 0:
                raise ValueError("invalid joystick poll time")
            if not 0 <= now - self._polled <= self._timeout:
                raise ValueError("joystick poll clock reversed or stalled")
            self._polled = now
            if (fail_stale and self._seen is not None
                    and now - self._seen >= self._timeout):
                return _SAFE.copy()
            if self._drain():
                self._seen = now
        except (OSError, ValueError) as exc:
            self.error = exc
            self.close()
            return _SAFE.copy()
        if (not self._state.ready or self._seen is None
                or now - self._seen >= self._timeout):
            return _SAFE.copy()
        self._valid = True
        axes = self._state.axes
        return dict(
            steer=self._wheel._angle(axes[self._wheel.axis]),
            throttle=self._throttle._travel(axes[self._throttle.axis]),
            brake=self._brake._travel(axes[self._brake.axis]),
            clutch=(1.0 - self._clutch._travel(axes[self._clutch.axis])
                    if self._clutch is not None else 0.0),
            gear=self._state.gear,
        )


_FF_CONSTANT = 0x52
_EV_FF = 0x15
_INPUT_EVENT = struct.Struct("@llHHi")
# 64-bit asm-generic evdev ABI: ff_effect has an eight-aligned union at 16.
_FF_EFFECT = struct.Struct("@HhHHHHH2xh30x")
_EVIOCSFF = 0x40304580
_EVIOCRMFF = 0x40044581
_FF_BITS_SIZE = 16
_EVIOCGBIT_FF = 0x80104535
_MAX_TORQUE_NM = 2.0
_MAX_SLEW_NM_S = 10.0
_MAX_STATE_AGE_S = 0.100
_WATCHDOG_MS = 60
_MAX_LEVEL = 32767


class UnsafeInput(ValueError):
    """The physical force interlock could not establish safe input."""


@dataclass(frozen=True)
class ForceCalibration:
    """Full-scale wheel torque at the configured device gain (Nm).

    ``direction`` is the evdev direction for positive (leftward) torque.
    The software limits requested torque before evdev quantization, with
    ceilings of 2 Nm and 10 Nm/s. It does not bound physical torque slew.
    """

    full_scale_nm: float
    max_nm: float
    slew_nm_s: float
    direction: int

    def __post_init__(self):
        if any(isinstance(value, bool)
               for value in (self.full_scale_nm, self.max_nm, self.slew_nm_s)):
            raise ValueError("force feedback calibration must be numeric")
        if (not _finite(self.full_scale_nm) or self.full_scale_nm <= 0
                or not _finite(self.max_nm)
                or not 0 < self.max_nm <= min(self.full_scale_nm,
                                              _MAX_TORQUE_NM)):
            raise ValueError("invalid force feedback torque calibration")
        if (not _finite(self.slew_nm_s)
                or not 0 < self.slew_nm_s <= _MAX_SLEW_NM_S):
            raise ValueError("invalid force feedback slew limit")
        if type(self.direction) is not int or not 0 <= self.direction < 65536:
            raise ValueError("invalid evdev force direction")


class _TorqueLimiter:
    def __init__(self, calibration):
        self.calibration = calibration
        self.last_now = None
        self.last_tick = None
        self.last_state = None
        self.expires = None
        self.torque = 0.0

    def step(self, target, state_time, now):
        previous = self.last_tick
        if (not _finite(now) or now < 0
                or (self.last_now is not None and now <= self.last_now)):
            self.reset()
            return 0, 0
        self.last_now = now
        if (not _finite(target) or not _finite(state_time) or state_time < 0
                or not 0 <= now - state_time < _MAX_STATE_AGE_S
                or (self.last_state is not None
                    and state_time < self.last_state)):
            self.reset()
            return 0, 0
        self.last_state = state_time
        length = min(_WATCHDOG_MS, int(
            (_MAX_STATE_AGE_S - (now - state_time)) * 1000))
        if not length:
            self.reset()
            return 0, 0
        if (previous is None or now - previous >= _WATCHDOG_MS / 1000
                or (self.expires is not None and now >= self.expires)):
            previous = now
            self.torque = 0.0
        self.last_tick = now
        cfg = self.calibration
        change = max(-cfg.max_nm, min(cfg.max_nm, target)) - self.torque
        step = cfg.slew_nm_s * (now - previous)
        self.torque += max(-step, min(step, change))
        level = int(self.torque / cfg.full_scale_nm * _MAX_LEVEL)
        return level, length

    def reset(self):
        self.last_tick = None
        self.expires = None
        self.torque = 0.0


class _EvdevConstant:
    def __init__(self, path, direction):
        if (sys.platform != "linux" or _INPUT_EVENT.size != 24
                or platform.machine() not in ("x86_64", "aarch64")):
            raise OSError("evdev force requires x86-64 or AArch64 Linux")
        self.fd = os.open(path, os.O_RDWR | _OPEN_FLAGS)
        self.direction = direction
        self.effect_id = -1
        self.shutdown_errors = []

    def verify(self, path, source):
        parent = _input_parent(self.fd, path, "event")
        if (parent != source._input_parent
                or parent != _input_parent(source._fd, source._path, "js")):
            raise OSError("joystick and FF are not the same input device")
        bits = bytearray(_FF_BITS_SIZE)
        fcntl.ioctl(self.fd, _EVIOCGBIT_FF, bits, True)
        if not bits[_FF_CONSTANT // 8] & (1 << (_FF_CONSTANT % 8)):
            raise OSError("evdev device does not support FF_CONSTANT")

    def play(self, level, length, guard):
        effect_id = self.effect_id
        effect = bytearray(_FF_EFFECT.pack(
            _FF_CONSTANT, effect_id, self.direction, 0, 0, length,
            0, level))
        guard()
        fcntl.ioctl(self.fd, _EVIOCSFF, effect, True)
        uploaded_id = struct.unpack_from("@h", effect, 2)[0]
        if uploaded_id < 0 or (effect_id >= 0 and uploaded_id != effect_id):
            raise OSError("unexpected evdev effect ID")
        self.effect_id = uploaded_id
        guard()
        self._write(1)

    def _write(self, value):
        event = _INPUT_EVENT.pack(0, 0, _EV_FF, self.effect_id, value)
        if os.write(self.fd, event) != len(event):
            raise OSError("short evdev force feedback write")

    def stop(self):
        if self.effect_id >= 0:
            try:
                self._write(0)
            except OSError as exc:
                self.shutdown_errors.append(f"FF stop: {exc}")
                raise
            finally:
                try:
                    fcntl.ioctl(self.fd, _EVIOCRMFF, self.effect_id)
                except OSError as exc:
                    self.shutdown_errors.append(f"FF erase: {exc}")
                    raise
                else:
                    self.effect_id = -1

    def close(self):
        try:
            self.stop()
        finally:
            try:
                os.close(self.fd)
            except OSError as exc:
                self.shutdown_errors.append(f"FF close: {exc}")
                raise


class ForceFeedback:
    """Optional evdev torque output. Call :meth:`enable` explicitly.

    Use from one runtime thread. A context manages cleanup but never enables
    output itself. Physical output requires a verified joystick, a held
    deadman and ``continuous_update_verified=True``. On the exact driver
    and wheel, bench-verify in-place FF_CONSTANT updates, retriggering
    without a zero gap, and the short watchdog (at most 60 ms requested).
    Physical slew, OS latency and behavior during stalled calls cannot be
    guaranteed. An I/O failure disables output and is available in
    :attr:`error`. Cleanup failures are in :attr:`shutdown_errors`.
    """

    def __init__(self, path, calibration, *, source=None,
                 continuous_update_verified=False):
        if type(calibration) is not ForceCalibration:
            raise TypeError("force feedback requires a ForceCalibration")
        self._path = os.fspath(path)
        self._calibration = calibration
        self._source = source
        self._continuous_update_verified = continuous_update_verified
        if source is not None:
            if (_by_id_stem(source._path, "-joystick")
                    != _by_id_stem(self._path, "-event-joystick")):
                raise ValueError("joystick and FF by-id names must match")
            if (source._clutch is None or len(source._buttons) != 2
                    or source._deadman is None or source._timeout > 1.0):
                raise ValueError("FF needs full controls, a deadman and a "
                                 "joystick timeout of at most one second")
        self._limiter = _TorqueLimiter(calibration)
        self._device = None
        self.error = None
        self.shutdown_errors = []

    @property
    def enabled(self):
        return self._device is not None

    def enable(self):
        if self._device is None:
            if self._continuous_update_verified is not True:
                raise UnsafeInput(
                    "FF requires continuous_update_verified: true"
                )
            source = self._source
            if (source is None or source._input_parent is None
                    or not source.deadman_held):
                raise UnsafeInput("FF needs verified input and held deadman")
            self.shutdown_errors.clear()
            self._device = _EvdevConstant(self._path,
                                          self._calibration.direction)
            try:
                self._device.verify(self._path, source)
            except BaseException:
                self.disable()
                raise
            self._limiter = _TorqueLimiter(self._calibration)
            self.error = None

    def disable(self):
        device, self._device = self._device, None
        if device is not None:
            try:
                device.close()
            except OSError as exc:
                if not device.shutdown_errors:
                    self.shutdown_errors.append(f"FF close: {exc}")
            finally:
                self.shutdown_errors.extend(device.shutdown_errors)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.disable()

    def _check_slot(self, deadline_ns, effect_expiry=None):
        current_ns = time.monotonic_ns()
        if type(deadline_ns) is not int or current_ns >= deadline_ns:
            raise TimeoutError("FF submission deadline expired")
        if effect_expiry is not None and current_ns / 1e9 >= effect_expiry:
            raise TimeoutError("FF effect expired during refresh")
        return current_ns

    def _guard_output(self, deadline_ns, effect_expiry):
        current_ns = self._check_slot(deadline_ns, effect_expiry)
        source = self._source
        source.poll(current_ns / 1e9, fail_stale=True)
        if source.error is not None:
            raise source.error
        if not source.deadman_held:
            raise UnsafeInput("FF deadman released or input stale")
        self._check_slot(deadline_ns, effect_expiry)

    def update(self, torque_nm, state_time, now, *, deadline_ns=None):
        """Return commanded Nm; pass None for missing/paused state.

        ``state_time`` is the source sample's monotonic timestamp in seconds,
        on the same clock as ``now``. Never restamp a stale sample on retry.
        Physical output needs an absolute monotonic slot deadline in ns.
        """
        if self._device is None:
            return 0.0
        try:
            effect_expiry = self._limiter.expires
            level, length = self._limiter.step(torque_nm, state_time, now)
            if self._source is not None:
                self._check_slot(deadline_ns)
                if not self._source.deadman_held:
                    raise UnsafeInput("FF deadman released or input stale")
                if level:
                    # Reserve replay time from the latest possible start.
                    expires = min(state_time + _MAX_STATE_AGE_S,
                                  self._source.fresh_until)
                    length = min(length, int(1000 * (
                        expires - deadline_ns / 1e9
                    )))
            if level and length > 0:
                self._device.play(
                    level, length,
                    lambda: self._guard_output(deadline_ns, effect_expiry),
                )
                if self._source is not None:
                    self._check_slot(deadline_ns, effect_expiry)
                self._limiter.expires = now + length / 1000
                return level / _MAX_LEVEL * self._calibration.full_scale_nm
            if level:
                self._limiter.reset()
            self._limiter.expires = None
            self._device.stop()
        except (OSError, UnsafeInput) as exc:
            self.error = exc
            self.disable()
        except BaseException:
            self.disable()
            raise
        return 0.0


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
