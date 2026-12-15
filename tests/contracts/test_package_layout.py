"""Import and checkpoint compatibility for reorganized packages."""

import pickle
from importlib import import_module
from pathlib import Path

import pytest

from beamz._cache_tokens import cache_token

MODES = "beamz.devices.modes"
SIM = "beamz.simulation"


@pytest.mark.parametrize(
    "package,group,names",
    [
        (MODES, "backend", "_ordering _scipy _tensor_yee _yee constants solver"),
        (MODES, "spatial", "_sampling discrete fields line plane"),
        (MODES, "support", "_bend _cache _symmetry constitutive policy"),
        (SIM, "compile", "backend"),
        (
            SIM,
            "compile.arrays",
            "boundary_masks material_blocks region_materials tensor_regions",
        ),
        (
            SIM,
            "compile.physics",
            "anisotropic ccpr dispersion interface_dispersion kernels pole_stability",
        ),
        (SIM, "compile.resources", "_cuda_abi memory preparation_trace"),
        (SIM, "execute.gradients", "host_checkpoint spectral_adjoint"),
        (SIM, "results", "observe result_io"),
    ],
)
def test_module_aliases(package, group, names):
    for name in names.split():
        original = import_module(f"{package}.{name}")
        assert original is import_module(f"{package}.{group}.{name}")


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
    original = import_module(f"{SIM}.{old}")
    assert original is import_module(f"{SIM}.execute.{new}")


@pytest.mark.parametrize(
    "path,name",
    [
        (f"{MODES}.discrete", "ModePlaneSpec"),
        (f"{MODES}.solver", "solve_grid"),
        (f"{SIM}.api", "Simulation"),
        (f"{SIM}.compile", "CompiledProgramKey"),
        (f"{SIM}.compile", "_compile_grid"),
        (f"{SIM}.execute", "forward_step"),
        (f"{SIM}.execute", "_field_diagnostics"),
        (f"{SIM}.results", "SimulationResults"),
        (f"{SIM}.results", "MonitorResults"),
        (f"{SIM}.results", "RunProgress"),
    ],
)
def test_legacy_pickle_and_cache_identity(path, name):
    expected = getattr(import_module(path), name)
    assert pickle.loads(f"c{path}\n{name}\n.".encode()) is expected
    assert cache_token(expected) == ("callable", path, name)


def test_split_modules_keep_their_beamz_imports():
    model = import_module(f"{SIM}.model")
    assert import_module(f"{SIM}.api").SimulationState is model.SimulationState
    assert import_module(f"{SIM}.compile").CompiledProgram is model.CompiledProgram
    assert import_module(f"{SIM}.execute").RunConfig is model.RunConfig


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
