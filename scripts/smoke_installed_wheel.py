"""Install one BeamZ wheel in an isolated environment and load its Rust extension."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import venv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel_directory", type=Path)
    return parser.parse_args()


def _venv_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def main() -> None:
    args = parse_args()
    wheels = sorted(args.wheel_directory.glob("beamz-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            f"Expected one BeamZ wheel in {args.wheel_directory}, found {len(wheels)}"
        )

    with tempfile.TemporaryDirectory() as directory:
        smoke_wheel(wheels[0].resolve(), Path(directory).resolve())


def smoke_wheel(wheel: Path, environment: Path) -> None:
    # Match python -m venv. A copied macOS interpreter can lose libpython.
    venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(environment)
    python = _venv_python(environment)
    subprocess.run(
        [python, "-m", "pip", "install", "--disable-pip-version-check", wheel],
        check=True,
    )
    subprocess.run([python, "-m", "pip", "check"], check=True, cwd=environment)
    smoke = """
import json
import beamz
from beamz.design.raster import _native

# ENGINE_VERSION also includes the raster cache compatibility revision.
assert beamz.__version__ == _native.ENGINE_VERSION.partition("-geometry-")[0]
report = json.loads(
    _native.inspect_mesh(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [(0, 1, 2)],
    )
)
assert report["triangles"] == 1
print(f"Loaded Rust extension {_native.__file__}")
"""
    subprocess.run([python, "-c", smoke], check=True, cwd=environment)
    doctor = python.with_name("beamz.exe" if os.name == "nt" else "beamz")
    subprocess.run([doctor, "doctor"], check=True, cwd=environment)


if __name__ == "__main__":
    main()
