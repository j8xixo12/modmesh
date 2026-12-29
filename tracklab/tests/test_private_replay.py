"""Exercise the private entry points using synthetic data only."""

import os
import subprocess
import sys

import pytest

from tracklab.tools import private_replay


def test_unavailable_dump_control_stops_before_changing_mask(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(private_replay.ctypes, "CDLL", lambda path: object())
    monkeypatch.setattr(os, "umask", lambda mask: pytest.fail("set umask"))
    with pytest.raises(RuntimeError, match="protection unavailable"):
        private_replay.protect()


@pytest.mark.parametrize("answers", [[-1], [0, 1], [0, -1]])
def test_fail_before_reading_if_dumpability_is_uncertain(monkeypatch, answers):
    class Lib:
        def prctl(self, *args):
            return answers.pop(0)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(private_replay.ctypes, "CDLL", lambda path: Lib())
    monkeypatch.setattr(os, "umask", lambda mask: pytest.fail("set umask"))
    with pytest.raises(RuntimeError, match="disable process dumps"):
        private_replay.protect()
    assert not answers


@pytest.mark.skipif(sys.platform != "linux", reason="Linux prctl")
def test_spawned_workers_are_protected_before_deserializing(tmp_path):
    (tmp_path / "probe.py").write_text(
        "import ctypes, os\n"
        "def status():\n"
        "    return ctypes.CDLL(None).prctl(3, 0, 0, 0, 0), os.umask(0o077)\n")
    code = """
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import runpy
import sys
from probe import status
from tracklab.tools import paired_study

def probe():
    assert status() == (0, 0o077)
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(1, mp_context=ctx) as pool:
        assert pool.submit(status).result(timeout=20) == (0, 0o077)
    print('worker verified')

paired_study.main = probe
sys.argv = ['private_replay', 'collect']
runpy.run_module('tracklab.tools.private_replay', run_name='__main__',
                 alter_sys=True)
"""
    search = os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", "")))
    run = subprocess.run([sys.executable, "-B", "-c", code], check=True,
                         env=dict(os.environ, PYTHONPATH=search),
                         text=True, capture_output=True, timeout=60)
    assert "worker verified" in run.stdout


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
