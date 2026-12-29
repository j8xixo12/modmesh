"""Run one native vehicle step per 3 ms wall-clock slot.

The default run has scripted input and a dummy force feedback (FF) sink.
Use --hardware-config PATH to opt in to Linux joydev. Physical FF also
requires --enable-ff, an enabled force_feedback section, and explicit
verification of continuous updates. Example JSON (replace both by-id paths
and calibrate for the same physical wheel)::

    {
      "joystick": {
        "path": "/dev/input/by-id/usb-MY_WHEEL-joystick",
        "wheel": {"axis": 0, "right": 32767, "center": 0,
                  "left": -32767, "max_angle_rad": 7.85},
        "throttle": {"axis": 1, "released": 32767, "pressed": -32767},
        "brake": {"axis": 2, "released": 32767, "pressed": -32767},
        "clutch": {"axis": 3, "released": 32767, "pressed": -32767},
        "shift_up": 4, "shift_down": 5, "deadman": 6, "timeout_s": 0.5
      },
      "force_feedback": {
        "enabled": true,
        "continuous_update_verified": true,
        "path": "/dev/input/by-id/usb-MY_WHEEL-event-joystick",
        "calibration": {"full_scale_nm": 8, "max_nm": 1,
                        "slew_nm_s": 5, "direction": 16384}
      }
    }

Use measured endpoints, polarity and torque at the device's current gain.
Hardware driving requires clutch and both shift buttons. The FF section
and deadman mapping are optional for input-only driving. For FF, hold the
distinct deadman button before the first poll and through the run; releasing
it ends the run even if pressed again in the same poll. FF only supports
paired joydev and evdev interfaces on the same Linux input device.
Set continuous_update_verified to true only after bench-verifying in-place
FF_CONSTANT updates, retriggering without a zero gap, and the short watchdog
on the exact driver and wheel.

Joydev sends changes only: steady controls can time out. The timeout is
at most one second, measures gaps since mapped events were drained, and
cannot prove individual sensors are healthy or detect all queued old input.
Missing initialization, stale input or a missed deadline ends the run
without reconnecting or catching up. Software limits requested torque and
slew before quantization. Physical slew, OS latency, and the behavior of
stalled calls cannot be guaranteed. The 60 ms replay limit relies on the
OS and driver; use a physical cutoff for a hard stop.
Poll-to-step excludes kernel queue time. FF submission measures the
software update call, including any upload/play, without sensing delivery.
"""

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .devices import ForceCalibration, ForceFeedback, Joystick
from .devices import PedalAxis, UnsafeInput, WheelAxis
from .vehicle import PERIOD, Setup, build


_NS = 1_000_000_000
_PERIOD_NS = round(PERIOD * _NS)


@dataclass(frozen=True)
class Status:
    """Latest native snapshot and poll-to-step timing for one control step."""

    step: int
    snapshot: dict
    force_nm: float
    input_to_completion_ms: float
    start_lag_ms: float

    @property
    def poll_to_step_ms(self):
        return self.input_to_completion_ms


@dataclass
class RunReport:
    """Counts and measured wall-clock timings; zero when no sample exists."""

    mode: str
    reason: str = "duration"
    error: str | None = None
    samples: int = 0
    steps: int = 0
    publications: int = 0
    deadline_misses: int = 0
    mean_poll_to_step_ms: float = 0.0
    max_poll_to_step_ms: float = 0.0
    worst_start_lag_ms: float = 0.0
    worst_deadline_overrun_ms: float = 0.0
    force_updates: int = 0
    nonzero_force_updates: int = 0
    peak_force_nm: float = 0.0
    force_submission_attempts: int = 0
    mean_force_submission_ms: float = 0.0
    max_force_submission_ms: float = 0.0
    detection_to_cleanup_ms: float | None = None
    shutdown_errors: list[str] = field(default_factory=list)


class _MockJoystick:
    valid = True
    error = None
    shutdown_errors = ()

    def __init__(self, command=None):
        self.index = 0
        self.command = command

    def poll(self, now, *, fail_stale=False):
        if self.command is not None:
            return self.command()
        index = self.index
        self.index += 1
        return dict(steer=0.2 if index < 25 else -0.15,
                    throttle=0.12 if index < 25 else 0.0,
                    brake=0.0 if index < 25 else 0.1,
                    clutch=1.0, gear=1 if index < 30 else 2)


class _DummySink:
    level = 0
    shutdown_errors = ()

    def play(self, level, length, guard):
        self.level = level

    def stop(self):
        self.level = 0

    close = stop


class _MockForce(ForceFeedback):
    def __init__(self):
        super().__init__("dummy", ForceCalibration(2.0, 0.02, 5.0, 0))

    def enable(self):
        self._device = _DummySink()


def _path(value):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("device path must be a nonempty string")
    return value


def _hardware(config, enable_ff):
    if not isinstance(config, dict) or config.keys() - {
        "joystick", "force_feedback"
    }:
        raise ValueError("expected joystick and optional force_feedback")
    joystick = dict(config["joystick"])
    joystick["path"] = _path(joystick["path"])
    joystick["wheel"] = WheelAxis(**joystick["wheel"])
    if joystick["wheel"].max_angle_rad > 10:
        raise ValueError("wheel max_angle_rad exceeds the native 10 rad limit")
    for pedal in ("throttle", "brake", "clutch"):
        if pedal not in joystick:
            raise ValueError(f"hardware driving requires {pedal} calibration")
        joystick[pedal] = PedalAxis(**joystick[pedal])
    for shift in ("shift_up", "shift_down"):
        if joystick.get(shift) is None:
            raise ValueError(f"hardware driving requires {shift}")
    timeout = joystick.get("timeout_s", 1.0)
    if type(timeout) not in (int, float) or not 0 < timeout <= 1.0:
        raise ValueError("hardware timeout_s must be in (0, 1]")
    source = Joystick(**joystick, verify_identity=enable_ff)
    output = None
    if enable_ff:
        force = config.get("force_feedback")
        if not isinstance(force, dict) or force.get("enabled") is not True:
            raise ValueError("FF requires force_feedback.enabled: true")
        verified = force.get("continuous_update_verified")
        if verified is not True:
            raise ValueError(
                "FF requires force_feedback.continuous_update_verified: true"
            )
        if force.keys() != {
            "enabled", "continuous_update_verified", "path", "calibration"
        }:
            raise ValueError("FF requires a path and torque calibration")
        output = ForceFeedback(
            _path(force["path"]), ForceCalibration(**force["calibration"]),
            source=source, continuous_update_verified=verified,
        )
    return source, output


class _DeadlineMiss(Exception):
    def __init__(self, now):
        super().__init__("3 ms step deadline missed")
        self.detected_ns = now


def _check_deadline(now, deadline, report):
    if now >= deadline:
        report.deadline_misses += 1
        report.worst_deadline_overrun_ms = (now - deadline) / 1e6
        raise _DeadlineMiss(now)


def _drive(runner, source, output, count, on_status, report, rows=None):
    clock = time.monotonic_ns
    origin = clock()
    total_ns = 0
    total_submission_ns = 0
    physical_ff = report.mode == "hardware" and output is not None
    for index in range(count):
        release = origin + index * _PERIOD_NS
        deadline = release + _PERIOD_NS
        sampled = clock()
        while sampled < release:
            time.sleep((release - sampled) / _NS)
            sampled = clock()
        if rows is not None:
            cpu_start = time.thread_time_ns()
        lag_ms = (sampled - release) / 1e6
        report.worst_start_lag_ms = max(report.worst_start_lag_ms, lag_ms)
        _check_deadline(sampled, deadline, report)
        command = source.poll(sampled / _NS, fail_stale=True)
        report.samples += 1
        if source.error is not None:
            raise source.error
        if not source.valid:
            raise UnsafeInput("joystick controls missing or stale")
        if physical_ff and not source.deadman_held:
            raise UnsafeInput("FF deadman not held or released")
        _check_deadline(clock(), deadline, report)

        snapshot = runner.step(**command)
        completed = clock()
        report.steps += 1
        total_ns += completed - sampled
        latency_ms = (completed - sampled) / 1e6
        report.mean_poll_to_step_ms = total_ns / report.steps / 1e6
        report.max_poll_to_step_ms = max(
            report.max_poll_to_step_ms, latency_ms,
        )
        _check_deadline(completed, deadline, report)

        force_nm = 0.0
        if output is not None:
            torque = snapshot["steering_torque"]
            if not math.isfinite(torque):
                raise ValueError("non-finite steering torque")
            if not output.enabled:
                output.enable()
            now = clock()
            _check_deadline(now, deadline, report)
            force_nm = output.update(torque, sampled / _NS, now / _NS,
                                     deadline_ns=deadline)
            submitted = clock()
            elapsed = submitted - now
            total_submission_ns += elapsed
            report.force_submission_attempts += 1
            report.mean_force_submission_ms = (
                total_submission_ns / report.force_submission_attempts / 1e6
            )
            report.max_force_submission_ms = max(
                report.max_force_submission_ms, elapsed / 1e6,
            )
            _check_deadline(submitted, deadline, report)
            if output.error is not None:
                raise output.error
            report.force_updates += 1
            report.nonzero_force_updates += int(force_nm != 0)
            report.peak_force_nm = max(report.peak_force_nm, abs(force_nm))

        report.publications += 1
        if on_status is not None:
            on_status(Status(index + 1, snapshot, force_nm,
                             latency_ms, lag_ms))
            _check_deadline(clock(), deadline, report)
        if rows is not None:
            cpu = time.thread_time_ns() - cpu_start
            finish = clock()
            _check_deadline(finish, deadline, report)
            rows[index] = sampled - origin, finish - origin, cpu


def run_live(*, duration=0.15, setup=None, config=None, enable_ff=False,
             on_status=None, rows=None, mock_command=None):
    """Run a finite mock or hardware session and return a RunReport.

    ``duration`` is seconds, rounded up to a whole step (maximum one hour).
    ``config`` is the hardware mapping described above. ``enable_ff`` must
    be True along with both config flags to arm physical output. A synchronous
    ``on_status(Status)`` callback must return within the same slot; use it
    to replace a latest value rather than performing dashboard I/O in it.
    Only completed, on-time steps are sent to the callback. A late callback
    ends the run, as does a device or simulation fault. Errors are reported
    after closing the devices; invalid arguments raise before opening them.

    With no hardware config, ``mock_command()`` can supply a command per
    poll, for instance from the latest state received by ``on_status``.
    For mock runs only, ``rows`` may be a writable numpy int64 array of shape
    (ceil(duration / 0.003), 3). It is sentinel-filled with -1 via
    ``ticks.buffer``. Each completed on-time publication replaces one row
    with start and finish monotonic nanoseconds relative to loop origin and
    thread CPU nanoseconds. Start is after the release wait; finish follows
    the synchronous callback and its deadline check. Service includes input,
    simulation, dummy force, accounting and callback, but excludes waits,
    row storage and cleanup. A miss or other fault leaves an incomplete
    sentinel suffix, including the missed attempt. ``publications`` counts
    dispatches, so it can include a callback that missed its deadline.
    With rows, mock overruns report detection-to-cleanup elapsed milliseconds,
    from the failing deadline check until the cleanup stack has unwound.
    """
    if type(duration) not in (float, int) or not 0 < duration <= 3600:
        raise ValueError("duration must be positive and at most 3600 seconds")
    if type(enable_ff) is not bool or (enable_ff and config is None):
        raise ValueError("physical FF enable requires a hardware config")
    if on_status is not None and not callable(on_status):
        raise TypeError("on_status must be callable")
    if mock_command is not None and (config is not None
                                     or not callable(mock_command)):
        raise ValueError("mock_command requires a callable and no hardware")
    count = math.ceil(duration / PERIOD)
    if rows is not None:
        if config is not None:
            raise ValueError("timing rows are only available for mock runs")
        from . import ticks

        rows = ticks.buffer(count, rows)
    if config is None:
        source, output = _MockJoystick(mock_command), _MockForce()
        report = RunReport("mock")
        default_setup = Setup(speed=5.0, scalar=True)
    else:
        source, output = _hardware(config, enable_ff)
        report = RunReport("hardware")
        default_setup = Setup(scalar=True)
    try:
        runner = build(default_setup if setup is None else setup)
        with ExitStack() as cleanup:
            if config is not None:
                cleanup.callback(source.close)
                source.open()
            if output is not None:
                cleanup.callback(output.disable)
            _drive(runner, source, output, count, on_status, report, rows)
    except (_DeadlineMiss, UnsafeInput) as exc:
        report.reason = (
            "overrun" if isinstance(exc, _DeadlineMiss) else "invalid-input"
        )
        report.error = str(exc)
        if rows is not None and isinstance(exc, _DeadlineMiss):
            report.detection_to_cleanup_ms = (
                time.monotonic_ns() - exc.detected_ns
            ) / 1e6
    except KeyboardInterrupt:
        report.reason = "interrupted"
    except Exception as exc:
        report.reason, report.error = "error", str(exc)
    for device in (output, source):
        if device is not None:
            report.shutdown_errors.extend(device.shutdown_errors)
    if report.shutdown_errors and report.reason == "duration":
        report.reason = "error"
        report.error = "; ".join(report.shutdown_errors)
    return report


def main(argv=None):
    """CLI entry point; return nonzero for any abnormal stop."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--duration", type=float, default=0.15,
                        help="run duration in seconds (default: 0.15)")
    parser.add_argument("--hardware-config", type=Path,
                        help="JSON mapping; omit for no-hardware mock")
    parser.add_argument("--enable-ff", action="store_true",
                        help="request physical FF with an enabled config")
    args = parser.parse_args(argv)
    try:
        config = None
        if args.hardware_config is not None:
            with args.hardware_config.open(encoding="utf-8") as stream:
                config = json.load(stream)
            if not isinstance(config, dict):
                raise ValueError("hardware config must be a JSON object")
        report = run_live(duration=args.duration, config=config,
                          enable_ff=args.enable_ff)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(report), sort_keys=True))
    if report.reason == "interrupted":
        return 130
    return int(report.reason != "duration")


if __name__ == "__main__":
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
