"""The temporary upstream Pillow build must be included in the security gate."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import audit_locked as audit


def test_audit_inputs_preserve_registry_pins_and_require_exact_source():
    pin = f"pillow @ {audit.ARCHIVE}\n"
    registry = "numpy==2.4.0 ; python_version >= '3.11'\n"
    pillow = dict(
        name="pillow",
        version=audit.VERSION,
        source={"url": audit.ARCHIVE},
        sdist={"hash": audit.DIGEST},
    )
    lock = {"package": [pillow]}
    assert audit.audit_inputs(lock, pin + registry) == {
        "pypi": registry,
        "osv": f"pillow=={audit.VERSION}\n",
    }
    for export in (
        registry,
        pin + pin,
        pin + "other @ https://example.com/other.tar.gz",
    ):
        with pytest.raises(ValueError):
            audit.audit_inputs(lock, export)
    for change in (
        dict(version="13.0.0"),
        dict(sdist={"hash": "wrong"}),
        dict(source={"url": "other"}),
    ):
        with pytest.raises(ValueError):
            audit.audit_inputs({"package": [pillow | change]}, pin + registry)


@pytest.mark.parametrize("service", ["pypi", "osv"])
def test_audit_rejects_skips_and_findings(tmp_path, monkeypatch, service):
    lock = Path("uv.lock").read_bytes()
    monkeypatch.chdir(tmp_path)
    Path("uv.lock").write_bytes(lock)
    Path("audit-requirements.txt").write_text(
        f"numpy==2.4.0\npillow @ {audit.ARCHIVE}\n"
    )

    def run(command, check):
        current = command[command.index("--vulnerability-service") + 1]
        assert "--strict" in command
        dep = (
            dict(name="pillow", version=audit.VERSION, vulns=[])
            if current == "osv"
            else dict(name="numpy", version="2.4.0", vulns=[])
        )
        if current == service:
            dep.update(change)
        Path(command[-1]).write_text(json.dumps({"dependencies": [dep]}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audit.subprocess, "run", run)
    if service == "osv":
        # A clean report for the old PyPI release cannot clear the patched build.
        change = {"version": "13.0.0"}
        with pytest.raises(ValueError, match="locked Pillow build"):
            audit.main()
    change = {"vulns": [{"id": "test-finding"}]}
    assert audit.main() == 1
    change = {"skip_reason": "test-skip"}
    with pytest.raises(ValueError, match="skipped"):
        audit.main()
