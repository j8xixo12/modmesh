# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Open a local TrackLab simulation without loading a driving log."""

import argparse
import pathlib
import sys

from . import _simresult


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=pathlib.Path)
    parser.add_argument("--check", action="store_true",
                        help="validate the capture without opening a window")
    args = parser.parse_args(argv)
    try:
        loader = (_simresult.load_local if sys.platform == 'linux'
                  else _simresult.load)
        result = loader(args.capture)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.check:
        times = result['time']
        print(f"{len(times)} samples, {times[-1]:.3f} s, 3 ms period")
        return 0

    from PySide6.QtWidgets import QApplication
    from . import _simview

    app = QApplication.instance() or QApplication([])
    if app.platformName() in ('minimal', 'offscreen'):
        parser.error("playback needs a display; use --check for validation")
    window = _simview.SimulationWindow(result, args.capture.name)
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
