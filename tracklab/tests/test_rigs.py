import hashlib
import json

import pytest

from tracklab import rigs


@pytest.fixture
def stub_audits(monkeypatch):
    calls = []

    def audit(name):
        def run(*args):
            calls.append((name, args))
            return {"name": name, "args": args}
        return run

    for name in ("tirerig", "fastwheel", "axlerig", "handling",
                 "differential", "skidpad"):
        monkeypatch.setattr(getattr(rigs, name), "audit", audit(name))
    monkeypatch.setattr(rigs.hardpoints, "coordinates", audit("hardpoints"))
    monkeypatch.setattr(rigs.study, "environment", audit("environment"))
    monkeypatch.setattr(rigs.provenance, "verify", audit("provenance"))
    monkeypatch.setattr(rigs, "_sources", lambda: {"source.py": "abc"})

    def draw(path):
        calls.append(("drawing", ()))
        path.write_bytes(b"synthetic drawing")

    monkeypatch.setattr(rigs.hardpoints, "draw", draw)
    return calls


def test_cli_wiring_and_hashes(tmp_path, stub_audits):
    output = tmp_path / "reports"
    assert rigs.main([str(output), "--jobs", "3"]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert ("axlerig", ("street",)) in stub_audits
    assert ("axlerig", ("hybrid",)) in stub_audits
    assert ("axlerig", ("cup",)) in stub_audits
    for name in ("handling", "differential", "skidpad"):
        assert (name, (3,)) in stub_audits
    assert len(manifest["items"]) == 13
    for item in manifest["items"].values():
        data = (output / item["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        if item["file"].endswith(".json"):
            json.loads(data)


def test_existing_directory_and_invalid_jobs_are_untouched(
        tmp_path, stub_audits):
    output = tmp_path / "reports"
    output.mkdir()
    (output / "old").write_text("keep")
    assert rigs.main([str(output)]) == 1
    assert (output / "old").read_text() == "keep"
    other = tmp_path / "other"
    assert rigs.main([str(other), "--jobs", "0"]) == 1
    assert not other.exists()
    assert not stub_audits


def test_failed_or_nonfinite_result_keeps_other_outputs(tmp_path, stub_audits,
                                                        monkeypatch):
    def fail():
        raise RuntimeError("audit failed")

    monkeypatch.setattr(rigs.tirerig, "audit", fail)
    monkeypatch.setattr(rigs.fastwheel, "audit",
                        lambda: {"value": float("nan")})
    output = tmp_path / "reports"
    assert rigs.main([str(output)]) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"
    assert manifest["items"]["tirerig"]["status"] == "failed"
    assert manifest["items"]["fastwheel"]["status"] == "failed"
    assert not (output / "fastwheel.json").exists()
    assert manifest["items"]["hardpoints"]["status"] == "complete"
    assert (output / "hardpoints.json").exists()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
