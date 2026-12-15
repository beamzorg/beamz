"""Import and checkpoint compatibility for reorganized packages."""

import importlib
import pickle
from pathlib import Path

import pytest

from beamz._cache_tokens import cache_token


@pytest.mark.parametrize(
    ("group", "names"),
    [
        ("backend", "_ordering _scipy _tensor_yee _yee constants solver"),
        ("spatial", "_sampling discrete fields line plane"),
        ("support", "_bend _cache _symmetry constitutive policy"),
    ],
)
def test_mode_module_aliases(group, names):
    for name in names.split():
        old = importlib.import_module(f"beamz.devices.modes.{name}")
        new = importlib.import_module(f"beamz.devices.modes.{group}.{name}")
        assert old is new


def test_mode_identity_survives_move():
    from beamz.devices.modes import solve_grid
    from beamz.devices.modes.spatial.discrete import ModePlaneSpec

    assert (
        pickle.loads(b"cbeamz.devices.modes.discrete\nModePlaneSpec\n.")
        is ModePlaneSpec
    )
    assert cache_token(solve_grid) == (
        "callable",
        "beamz.devices.modes.solver",
        "solve_grid",
    )


def test_source_directories_have_at_most_six_entries():
    root = Path(__file__).resolve().parents[2] / "beamz" / "devices" / "modes"
    directories = {p.parent for p in root.rglob("*.py")}
    for directory in directories:
        modules = set(directory.glob("*.py")) - {directory / "__init__.py"}
        children = {p for p in directories if p.parent == directory}
        assert len(modules | children) <= 6, directory
