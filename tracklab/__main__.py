"""Run the dry asphalt MX-5 research car. Synthetic inputs by default."""

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys

from . import circuit, study, telemetry
from .tools import tire_args
from .validation import CASES, STRESS, scenario
from .vehicle import PERIOD, Setup


def _base():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path,
                        help="write JSON to a new file instead of stdout")
    return parser


def _car(parser):
    parser.add_argument("--profile", choices=("hybrid", "street", "cup"),
                        default="hybrid")
    parser.add_argument("--substeps", type=int, default=3)
    parser.add_argument("--stations", choices=(1, 3, 9), type=int)
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument("--dense", action="store_true")
    tire_args.add_arguments(parser)
    parser.add_argument("--no-abs", action="store_true")
    parser.add_argument("--open-diff", action="store_true")


def _options(args, setup):
    setup = replace(setup, profile=args.profile, substeps=args.substeps,
                    scalar=args.scalar, schur=not args.dense,
                    stations=args.stations or setup.stations,
                    abs_enabled=setup.abs_enabled and not args.no_abs,
                    lsd=not args.open_diff)
    return tire_args.apply(args, setup)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="action")
    base = _base()
    run = commands.add_parser("run", parents=[base],
                              help="drive a deterministic maneuver")
    run.add_argument("case", choices=CASES + STRESS, nargs="?",
                     default="shift")
    run.add_argument("--telemetry", type=Path, help="write a new NPZ archive")
    _car(run)
    lap = commands.add_parser("lap", parents=[base],
                              help="drive one rolling, synthetic stadium lap")
    lap.add_argument("--telemetry", type=Path, help="write a new NPZ archive")
    _car(lap)
    commands.add_parser("matrices", parents=[base],
                        help="cross-check both native solvers at every stage")
    for name, help_text in (
            ("suite", "vehicle, suspension, surfaces and complete laps"),
            ("lapcheck", "fixed-command convergence and feedback laps"),
            ("edge", "split-road discontinuity and ABS diagnostics"),
            ("convergence", "dense reference and resolution checks"),
            ("recording", "private local regression; requires prior data")):
        option = commands.add_parser(name, parents=[base], help=help_text)
        option.add_argument("--jobs", type=int, default=1)
        if name == "lapcheck":
            option.add_argument("--thermal", action="store_true")
        if name == "convergence":
            option.add_argument("cases", nargs="+",
                                choices=(*CASES, *STRESS, "all", "stress"))
        if name == "edge":
            option.add_argument("--unresolved", action="store_true",
                                help="diagnose the original unsplit RK steps")
        if name == "recording":
            option.add_argument("--archive", type=Path, required=True)
            option.add_argument("--replay", type=Path, required=True)
            option.add_argument("--log", type=Path, required=True)
            option.add_argument("--stream", action="store_true")
    commands.add_parser("live", help="mock wheel or explicit joydev session")
    commands.add_parser("dashboard", help="PySide6 live telemetry display")
    commands.add_parser("tune", help="compare suspensions with fixed inputs")
    return cli


def execute(args, capture=None):
    if args.action == "matrices":
        return study.audit_matrices()
    if args.action == "suite":
        return study.suite(args.jobs)
    if args.action == "edge":
        from . import edge
        return edge.diagnose(args.jobs, resolve_edges=not args.unresolved)
    if args.action == "convergence":
        cases = CASES if args.cases == ["all"] else args.cases
        if cases == ["stress"]:
            cases = STRESS
        return study.convergence(cases, args.jobs)
    if args.action == "lapcheck":
        from . import lapcheck
        if args.thermal:
            return dict(environment=study.environment(),
                        **lapcheck.thermal_study(args.jobs))
        return dict(environment=study.environment(),
                    **lapcheck.study(args.jobs))
    if args.action == "recording":
        from .recording import regression
        return regression(args)
    if args.action == "lap":
        cfg = _options(args, Setup(road="circuit", speed=9.0, rpm=4100.0,
                                   stations=9))
        callback = capture.append if capture is not None else None
        return dict(configuration=asdict(cfg),
                    result=circuit.lap(cfg, on_snapshot=callback))
    if args.action == "run":
        initial, commands = scenario(args.case)
        cfg = _options(args, initial)
        callback = capture.append if capture is not None else None
        return dict(configuration=asdict(cfg), case=args.case,
                    result=study.summarize(args.case, cfg, commands,
                                           on_snapshot=callback))
    raise ValueError("unsupported command")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "live":
        from . import live
        return live.main(argv[1:])
    if argv and argv[0] == "dashboard":
        from . import dashboard
        return dashboard.main(argv[1:])
    if argv and argv[0] == "tune":
        from .tools import tune
        return tune.main(argv[1:])
    cli = parser()
    args = cli.parse_args(argv)
    if args.action in ("run", "lap"):
        try:
            initial = (scenario(args.case)[0] if args.action == "run"
                       else Setup(road="circuit", speed=9.0, rpm=4100.0,
                                  stations=9))
            _options(args, initial)
        except ValueError as exc:
            cli.error(str(exc))
    target = getattr(args, "telemetry", None)
    if args.output is not None and os.path.lexists(args.output):
        cli.error("output exists; use a new path")
    if target is not None and os.path.lexists(target):
        cli.error("telemetry exists; use a new path")
    if (target is not None and args.output is not None
            and target.resolve() == args.output.resolve()):
        cli.error("output and telemetry must use different paths")
    capture = None
    if target is not None:
        if args.action == "run":
            _, commands = scenario(args.case)
            capacity = len(commands) + 1
        else:
            capacity = math.floor(60.0 / PERIOD) + 1
        capture = telemetry.Telemetry(capacity)
    result = execute(args, capture)
    report = json.dumps(result, indent=2, allow_nan=False, sort_keys=True)
    if capture is not None:
        capture.save(target)
    if args.output is not None:
        with args.output.open("x", encoding="ascii") as f:
            print(report, file=f)
    else:
        print(report)
    return int(args.action == "lapcheck" and args.thermal
               and not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
