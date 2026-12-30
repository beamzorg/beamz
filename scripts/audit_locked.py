"""Audit the complete uv export, including the unreleased Pillow security fix."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

# Upstream python-pillow/Pillow#10641. Remove the source split when a fixed
# PyPI release replaces this archive. Never infer a version from a URL.
COMMIT = "f1d7ae17507a9131ee5f7599dd045a6ef4d40e08"
ARCHIVE = f"https://github.com/python-pillow/Pillow/archive/{COMMIT}.tar.gz"
DIGEST = "sha256:df52016021bf423b62e56a09d5feb303d3ff429c320df4b2dbe7dff6bff25e05"
VERSION = "13.1.0.dev0"


def audit_inputs(lock, export):
    """Match the reviewed archive, its actual build version and the uv export."""
    (pillow,) = (p for p in lock["package"] if p["name"] == "pillow")
    if (
        pillow["source"] != {"url": ARCHIVE}
        or pillow["sdist"]["hash"] != DIGEST
        or pillow["version"] != VERSION
    ):
        raise ValueError("Unexpected Pillow source, archive digest or build version")
    requirements = export.splitlines()
    source = f"pillow @ {ARCHIVE}"
    if requirements.count(source) != 1:
        raise ValueError("The complete export must include the locked Pillow archive")
    requirements.remove(source)
    if any(" @ " in line for line in requirements):
        raise ValueError("Unverified direct dependency in audit export")
    return {"pypi": "\n".join(requirements) + "\n", "osv": f"pillow=={VERSION}\n"}


def main():
    lock = tomllib.loads(Path("uv.lock").read_text())
    inputs = audit_inputs(lock, Path("audit-requirements.txt").read_text())
    failed = False
    for service, pins in inputs.items():
        requirements = Path(f"audit-{service}.txt")
        requirements.write_text(pins)
        # pip-audit skips direct URLs. Query OSV using the verified upstream
        # version, and retain the PyPI service for every registry dependency.
        report = Path(f"python-audit-{service}.json")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--strict",
                "--no-deps",
                "--disable-pip",
                "--vulnerability-service",
                service,
                "--requirement",
                str(requirements),
                "--format",
                "json",
                "--output",
                str(report),
            ],
            check=False,
        )
        failed |= result.returncode != 0
        dependencies = json.loads(report.read_text())["dependencies"]
        if not dependencies or any("skip_reason" in d for d in dependencies):
            raise ValueError(f"{service} audit is empty or skipped a dependency")
        if service == "osv" and [(d["name"], d["version"]) for d in dependencies] != [
            ("pillow", VERSION)
        ]:
            raise ValueError("OSV did not audit the locked Pillow build")
        for dep in dependencies:
            for finding in dep["vulns"]:
                print(dep["name"], dep["version"], finding["id"])
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
