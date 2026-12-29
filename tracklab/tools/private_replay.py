"""Run a local freeze, collection, report or playback with dumps disabled."""

import ctypes
import os
import runpy
import sys


_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4


def protect():
    """Disable Linux process dumps before reading any driving data."""
    if sys.platform != "linux":
        raise RuntimeError("private playback requires Linux dump protection")
    try:
        prctl = ctypes.CDLL(None).prctl
        if (prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0
                or prctl(_PR_GET_DUMPABLE, 0, 0, 0, 0) != 0):
            raise RuntimeError("could not disable process dumps")
    except (AttributeError, OSError) as exc:
        raise RuntimeError("process dump protection unavailable") from exc
    os.umask(0o077)


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else None
    if action in ("collect", "freeze"):
        from . import paired_study
        return paired_study.main()
    modules = {"report": "tracklab.tools.paired_report",
               "view": "solvcon.apps.suspension"}
    if action not in modules:
        raise SystemExit("choose freeze, collect, report or view")
    sys.argv.pop(1)
    runpy.run_module(modules[action], run_name="__main__", alter_sys=True)


# Spawn restarts the interpreter. Protect the worker before it unpickles a job.
if __name__ in ("__main__", "__mp_main__"):
    protect()
    if __name__ == "__main__":
        raise SystemExit(main())


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
