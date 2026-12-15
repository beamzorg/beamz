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


@pytest.mark.parametrize(
    ("group", "names"),
    [
        ("compile", "backend"),
        (
            "compile.arrays",
            "boundary_masks material_blocks region_materials tensor_regions",
        ),
        (
            "compile.physics",
            "anisotropic ccpr dispersion interface_dispersion kernels pole_stability",
        ),
        ("compile.resources", "_cuda_abi memory preparation_trace"),
        ("execute.gradients", "host_checkpoint spectral_adjoint"),
        ("results", "observe result_io"),
    ],
)
def test_simulation_module_aliases(group, names):
    for name in names.split():
        old = importlib.import_module(f"beamz.simulation.{name}")
        new = importlib.import_module(f"beamz.simulation.{group}.{name}")
        assert old is new


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("differentiable", "gradients.coefficients"),
        ("differentiation", "gradients.autodiff"),
        ("distributed", "sharding.exchange"),
        ("distributed_sources", "sharding.sources"),
        ("distributed_monitors", "sharding.monitors"),
        ("distributed_differentiation", "sharding.gradients"),
        ("jax_sharding", "sharding.jax_stencil"),
        ("sharding", "sharding.placement"),
    ],
)
def test_renamed_execution_modules(old, new):
    assert importlib.import_module(
        f"beamz.simulation.{old}"
    ) is importlib.import_module(f"beamz.simulation.execute.{new}")


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("api", "Simulation"),
        ("compile", "CompiledProgramKey"),
        ("execute", "forward_step"),
        ("results", "SimulationResults"),
        ("results", "MonitorResults"),
        ("results", "RunProgress"),
    ],
)
def test_legacy_simulation_pickle_and_cache_identity(module, name):
    path = f"beamz.simulation.{module}"
    expected = getattr(importlib.import_module(path), name)
    assert pickle.loads(f"c{path}\n{name}\n.".encode()) is expected
    assert cache_token(expected) == ("callable", path, name)


def test_checkpoint_of_objective_capturing_a_moved_module():
    from beamz.optimization.optimizer import _function_token
    from beamz.simulation.compile.physics import kernels

    def objective():
        return kernels

    assert _function_token(objective)[-1] == (
        ("kernels", ("module", "beamz.simulation.kernels")),
    )


@pytest.mark.parametrize("package", ["devices/modes", "simulation"])
def test_source_directories_have_at_most_six_entries(package):
    root = Path(__file__).resolve().parents[2] / "beamz" / package
    directories = {p.parent for p in root.rglob("*.py")}
    for directory in directories:
        modules = set(directory.glob("*.py")) - {directory / "__init__.py"}
        children = {p for p in directories if p.parent == directory}
        assert len(modules | children) <= 6, directory
