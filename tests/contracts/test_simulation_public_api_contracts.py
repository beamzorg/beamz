from __future__ import annotations

import inspect
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest

import beamz
import beamz.design as design
import beamz.devices as devices
import beamz.devices.sources as sources
import beamz.simulation as simulation
from beamz._cache_tokens import cache_token

pytestmark = pytest.mark.unit


STABLE_SIMULATION_EXPORTS = {
    "Absorber",
    "AutoTermination",
    "GaussianPulse",
    "GridSpec",
    "ModeSpec",
    "MonitorResults",
    "PEC",
    "PML",
    "Periodic",
    "Bloch",
    "Port",
    "RunProgress",
    "RunTermination",
    "Simulation",
    "SimulationResults",
    "SimulationRun",
    "SimulationState",
    "inf",
}

REMOVED_UNUSED_HOOK_EXPORTS = {
    "BoundaryHookSpec",
    "MonitorHookSpec",
    "SnapshotHookSpec",
    "SolverPhaseProgram",
    "SourceHookSpec",
    "UpdateKernelSpec",
    "register_boundary_lowerer",
    "register_monitor_lowerer",
    "register_update_kernel",
}


def test_simulation_package_all_is_only_core_public_surface():
    assert set(simulation.__all__) == STABLE_SIMULATION_EXPORTS
    for name in STABLE_SIMULATION_EXPORTS:
        assert hasattr(simulation, name), name


def test_top_level_beamz_reexports_only_supported_simulation_api():
    top_level_exports = STABLE_SIMULATION_EXPORTS & set(beamz.__all__)

    assert top_level_exports
    for name in top_level_exports:
        if name == "inf":
            assert getattr(beamz, name) == getattr(simulation, name)
        else:
            assert getattr(beamz, name) is getattr(simulation, name), name


def test_compiled_engine_internals_are_not_public_package_exports():
    for name in (
        "CompiledProgram",
        "ShardingConfig",
        "compile_simulation",
    ):
        assert name not in simulation.__all__
        assert name not in beamz.__all__
        assert not hasattr(simulation, name)


def test_public_surface_excludes_internal_extension_hooks():
    for namespace in (beamz, simulation):
        for name in REMOVED_UNUSED_HOOK_EXPORTS:
            assert not hasattr(namespace, name), name


def test_public_specs_have_consistent_reexports():
    assert beamz.GridSpec is simulation.GridSpec is design.GridSpec
    assert beamz.GaussianPulse is simulation.GaussianPulse is sources.GaussianPulse
    assert beamz.ModeSpec is simulation.ModeSpec is sources.ModeSpec
    assert beamz.PEC is simulation.PEC is devices.PEC
    assert beamz.PML is simulation.PML is devices.PML
    assert beamz.Absorber is simulation.Absorber is devices.Absorber
    assert beamz.Periodic is simulation.Periodic is devices.Periodic
    assert beamz.Bloch is simulation.Bloch is devices.Bloch
    assert hasattr(design, "MaterialGrid")
    assert hasattr(design, "build_material_grid")


def test_public_simulation_methods_have_reference_docstrings():
    public_classes = (
        simulation.Simulation,
        simulation.AutoTermination,
        simulation.RunTermination,
        simulation.SimulationState,
        simulation.SimulationRun,
        simulation.SimulationResults,
        simulation.MonitorResults,
        simulation.GridSpec,
        simulation.Port,
        simulation.GaussianPulse,
        simulation.ModeSpec,
        simulation.PEC,
        simulation.PML,
        simulation.Absorber,
        simulation.Periodic,
        simulation.Bloch,
    )

    for cls in public_classes:
        assert inspect.getdoc(cls), cls.__name__
        for name, descriptor in vars(cls).items():
            if name.startswith("_"):
                continue
            if isinstance(descriptor, property):
                member = descriptor.fget
            elif isinstance(descriptor, (classmethod, staticmethod)):
                member = descriptor.__func__
            elif inspect.isfunction(descriptor):
                member = descriptor
            else:
                continue
            doc = inspect.getdoc(member) or ""
            assert doc, f"{cls.__name__}.{name}"
            assert "Returns\n-------" in doc, f"{cls.__name__}.{name}"


def test_execution_docstrings_explain_the_state_lifecycle():
    class_docs = "\n".join(
        inspect.getdoc(cls) or ""
        for cls in (
            simulation.Simulation,
            simulation.SimulationState,
            simulation.SimulationRun,
            simulation.SimulationResults,
        )
    )
    for term in ("run", "advance", "step", "donat", "continuation"):
        assert term in class_docs.lower()

    run_doc = inspect.getdoc(simulation.Simulation.run) or ""
    advance_doc = inspect.getdoc(simulation.Simulation.advance) or ""
    assert "normal user-facing execution method" in run_doc
    assert "results plus next state" in advance_doc
    assert "donate_state" in advance_doc
    assert "Examples\n--------" in run_doc
    assert "Examples\n--------" in advance_doc


def test_material_grid_has_array_aware_value_equality(monkeypatch):
    values = np.arange(4.0).reshape(2, 2)
    first = design.MaterialGrid(
        permittivity=values,
        conductivity=np.zeros((2, 2)),
        permeability=np.ones((2, 2)),
        resolution=0.5,
        shape=(2, 2),
    )
    equivalent = replace(first, permittivity=np.asfortranarray(values))
    changed = replace(first, permittivity=values + 1)
    values[:] = 99
    assert first == equivalent
    assert first != changed

    def rehash(_):
        pytest.fail("Immutable material snapshots must not be rehashed.")

    monkeypatch.setattr("beamz._cache_tokens.array_cache_token", rehash)
    assert np.array_equal(first.permittivity, np.arange(4.0).reshape(2, 2))
    assert first == equivalent
    assert hash(first) == hash(equivalent)
    assert first != changed
    assert cache_token(first) == cache_token(equivalent)
    assert cache_token(first) != cache_token(changed)


def test_lowering_and_mutable_registry_internals_are_not_public():
    import beamz.devices.monitors as monitors
    from beamz.devices import visualization

    for name in (
        "CompiledSourceSpec",
        "SourceLoweringContext",
        "compile_source_specs",
        "has_source_lowerer",
        "lower_source",
    ):
        assert name not in sources.__all__
        assert not hasattr(sources, name)
    for name in ("CompiledMonitorSpec", "compile_monitor_specs"):
        assert name not in monitors.__all__
        assert not hasattr(monitors, name)
    assert not hasattr(visualization, "register_visual_spec_handler")
    assert "RegularGrid" not in design.__all__
    assert "RegularGrid" not in simulation.__all__
    assert "RegularGrid" not in beamz.__all__


def test_reused_material_snapshot_does_not_need_content_fingerprints(monkeypatch):
    from beamz import _cache_tokens
    from beamz.simulation import compile as compile_module

    # Comparing distinct snapshots already in the cache may fingerprint content.
    # Isolate this test of scan-free compilation and reuse of one owned snapshot.
    monkeypatch.setattr(compile_module, "_PROGRAM_CACHE", OrderedDict())

    original = _cache_tokens.array_cache_token

    def token(value):
        assert np.shape(value) != (8, 9), "unchanged owned material must not be scanned"
        return original(value)

    grid = design.MaterialGrid(np.ones((8, 9)), 0.0, 1.0, 1e-7, (8, 9))
    sim = simulation.Simulation(material_grid=grid, time=np.arange(3) * 1e-17)
    first = sim.compile(backend="jax")
    monkeypatch.setattr(_cache_tokens, "array_cache_token", token)
    assert sim.compile(backend="jax") is first
    # Resident sessions use the simulation itself as a weak dictionary key.
    equivalent = simulation.Simulation(material_grid=grid, time=sim.time)
    assert {sim: first}[equivalent] is first
    assert grid._cache_spec is None


def test_simulation_keys_compare_distinct_snapshot_contents():
    def make(epsilon):
        grid = design.MaterialGrid(np.full((8, 9), epsilon), 0.0, 1.0, 1e-7, (8, 9))
        return simulation.Simulation(material_grid=grid, time=np.arange(3) * 1e-17)

    first, copied, changed = make(1.0), make(1.0), make(2.0)
    registry = {first: "first", changed: "changed"}
    assert first == copied and first != changed
    assert registry[copied] == "first"
    assert registry[changed] == "changed"


@pytest.mark.parametrize("warm_shape", [(5, 6), (8, 10)])
def test_unrelated_prepared_material_does_not_fingerprint_a_new_shape(
    monkeypatch: pytest.MonkeyPatch, warm_shape: tuple[int, int]
) -> None:
    import importlib

    from beamz import _cache_tokens

    compiler = importlib.import_module("beamz.simulation.compile")
    monkeypatch.setattr(compiler, "_PROGRAM_CACHE", OrderedDict())
    warm = design.MaterialGrid(np.ones(warm_shape), 0.0, 1.0, 1e-7, warm_shape)
    simulation.Simulation(material_grid=warm, time=np.arange(3) * 1e-17).compile(
        backend="jax"
    )
    original = _cache_tokens.array_cache_token

    def token(value):
        assert np.shape(value) != (8, 9), (
            "unrelated cache entries must not scan material"
        )
        return original(value)

    monkeypatch.setattr(_cache_tokens, "array_cache_token", token)
    grid = design.MaterialGrid(np.ones((8, 9)), 0.0, 1.0, 1e-7, (8, 9))
    sim = simulation.Simulation(material_grid=grid, time=np.arange(3) * 1e-17)
    first = sim.compile(backend="jax")
    assert sim.compile(backend="jax") is first
    assert grid._cache_spec is None


def test_matching_material_metadata_keeps_content_dedup_and_distinction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    compiler = importlib.import_module("beamz.simulation.compile")
    monkeypatch.setattr(compiler, "_PROGRAM_CACHE", OrderedDict())
    grids = tuple(
        design.MaterialGrid(np.full((8, 9), value), 0.0, 1.0, 1e-7, (8, 9))
        for value in (1.0, 2.0, 1.0)
    )
    programs = tuple(
        simulation.Simulation(material_grid=grid, time=np.arange(3) * 1e-17).compile(
            backend="jax"
        )
        for grid in grids
    )
    assert grids[0] == grids[2] and grids[0] != grids[1]
    assert hash(grids[0]) == hash(grids[1]) == hash(grids[2])
    assert programs[0] is programs[2]
    assert programs[0] is not programs[1]


def test_simulation_lookup_defers_material_fingerprint_until_collision():
    from weakref import WeakKeyDictionary

    def scene(value):
        shape = (8, 9)
        grid = design.MaterialGrid(np.full(shape, value), 0.0, 1.0, 1e-7, shape)
        return simulation.Simulation(material_grid=grid, time=np.arange(3) * 1e-17)

    first, equal, changed = (scene(value) for value in (1.0, 1.0, 2.0))
    owners = WeakKeyDictionary({first: "original"})
    assert owners[first] == "original"
    assert first.material_grid._cache_spec is None
    assert hash(first) == hash(equal) == hash(changed)
    assert owners[equal] == "original"
    assert changed not in owners
    assert cache_token(first) == cache_token(equal)
    assert cache_token(first) != cache_token(changed)
