"""Change suspension rates while replaying the same local driver controls."""

import argparse
from dataclasses import asdict, replace
import os
from pathlib import Path

from tracklab import fixed, paired
from tracklab.tools import private_replay, tire_args, tune_settings
from tracklab.vehicle import ALIGNMENT_LIMITS, Setup, Suspension


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tracklab/lab tune",
        description=__doc__,
        epilog="No settings: rear bar x1.25. Explicit settings: other rates "
        "stay at x1.00 and alignment deltas at zero. Only B changes.")
    parser.add_argument("--inputs", type=Path,
                        help="private frozen inputs; default: synthetic demo")
    parser.add_argument("--window", type=int, help="1-based index, default 1")
    parser.add_argument("--resume", type=Path,
                        help="match a saved A/B directory to the current "
                        "inputs and recompute its settings")
    parser.add_argument("--save", type=Path,
                        help="save both runs in a new directory without Qt")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--reference", action="store_true",
                        help="dense explicit wheels, 0.125 ms inner steps")
    method.add_argument("--verify", action="store_true",
                        help="compare 1, 0.25 and 0.125 ms for A and B; "
                        "display or save the 0.125 ms pair")
    tire_args.add_arguments(parser)
    parser.add_argument("--stations", choices=(1, 3, 9), type=int,
                        help="research contact stations")
    parser.add_argument("--profile", choices=("hybrid", "street", "cup"),
                        help="research vehicle profile")
    for name in asdict(paired.BASE):
        if name in ALIGNMENT_LIMITS:
            lo, hi = ALIGNMENT_LIMITS[name]
            parser.add_argument("--" + name.replace("_", "-"), type=float,
                                metavar="DEGREES",
                                help=f"delta in degrees [{lo}, {hi}]")
            continue
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            metavar="FACTOR",
                            help="positive" if name.endswith("_spring")
                            else "nonnegative (zero disables)")
    args = parser.parse_args(argv)
    selected = {k: vars(args)[k] for k in asdict(paired.BASE)
                if vars(args)[k] is not None}
    try:
        if args.resume and (selected or args.window is not None
                            or args.verify or args.reference
                            or tire_args.specified(args)
                            or args.stations is not None
                            or args.profile is not None):
            parser.error("--resume already selects window, method, settings "
                         "and model")
        suspension = Suspension(**selected) if selected else paired.REAR_BAR
        model = tire_args.apply(args, Setup())
        model = replace(model, **{name: getattr(args, name)
                                  for name in ("stations", "profile")
                                  if getattr(args, name) is not None})
        if args.save and os.path.lexists(args.save):
            parser.error("output exists; choose a new directory")
        if args.inputs:
            private_replay.protect()
            windows = fixed.load(args.inputs)
        else:
            windows = (fixed.demo(),)
        if args.resume:
            index, suspension, level, model = tune_settings.restore(
                args.resume, windows, with_model=True)
        else:
            index = 0 if args.window is None else args.window - 1
            if not 0 <= index < len(windows):
                parser.error(f"choose a window from 1 to {len(windows)}")
            level = "verify" if args.verify else (24 if args.reference else 3)
        if args.save:
            window = windows[index]
            verification = None
            if level == "verify":
                options = {} if model == Setup() else {"model": model}
                captures, verification = paired.verified_pair(
                    window, suspension, **options)
            else:
                captures = paired.pair(window, suspension, level, model=model)
            paired.save_pair(args.save, *captures, verification=verification)
            print("Saved A.npz, B.npz and pair.json. Keep these files local.")
            if verification:
                if not verification["passed"]:
                    print("Checks failed:", *verification["failures"])
                    return 1
                print("Numerical checks passed for both cars at all levels.")
            return 0
        tune_settings.check_precision(suspension)
        from .tune_window import show
        return show(windows, index, suspension, level, model=model)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
