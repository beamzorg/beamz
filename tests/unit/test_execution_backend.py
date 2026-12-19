from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import beamz as bz
from beamz.design import MaterialGrid, RectilinearGrid
from beamz.design.raster import Grid, Material, RasterOptions, Scene, rasterize
from beamz.simulation import backend as backend_runtime
from beamz.simulation import sharding as sharding_runtime


class _FakeDevice:
    platform = "gpu"
    device_kind = "NVIDIA H100 80GB HBM3"
    compute_capability = (9, 0)


def _extension(
    *targets, abi_version=backend_runtime.CUDA_ABI_VERSION, complete_streamed=True
):
    targets = set(targets)
    if complete_streamed and "beamz_cuda_streamed" in targets:
        targets.update(backend_runtime.CUDA_STREAMED_TARGETS)
    return SimpleNamespace(
        __version__="0.4.0",
        __abi_version__=abi_version,
        registrations=lambda: {target: object() for target in targets},
    )


def test_auto_preserves_jax_when_cuda_is_not_visible(monkeypatch):
    monkeypatch.setattr(backend_runtime, "_gpu_devices", lambda: ())

    assert backend_runtime.resolve_backend("auto") == "jax"
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="no visible"):
        backend_runtime.resolve_backend("cuda")


def test_unsupported_gpu_falls_back_before_loading_kernels(monkeypatch):
    from beamz.simulation.cuda.engine._runtime import _dispatch

    extension = _extension("beamz_cuda_streamed")
    extension.coherent_backend_version = 1
    extension.cuda_architectures = "80-real,86-real,89-real,90"
    extension.device_info = lambda: {"name": "T4", "major": 7, "minor": 5}
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setattr(backend_runtime, "_load_extension", lambda: extension)
    monkeypatch.setattr(
        backend_runtime,
        "_gpu_devices",
        lambda: (SimpleNamespace(compute_capability="7.5"),),
    )
    status = backend_runtime.cuda_backend_status()
    assert not status.available and "SM75" in status.reason
    assert backend_runtime.resolve_backend("auto") == "jax"
    simulation = SimpleNamespace(is_3d=True)
    _, plan = _dispatch(simulation)
    assert plan.binding == "jax" and "SM75" in plan.reason
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="SM75"):
        _dispatch(simulation, backend="cuda")
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="SM75"):
        backend_runtime.resolve_backend("cuda_streamed")


def test_cuda_custom_build_honors_real_and_virtual_architectures():
    extension = SimpleNamespace(cuda_architectures="75-real,80-virtual,90")
    backend_runtime._require_cuda_architecture(extension, 75)
    backend_runtime._require_cuda_architecture(extension, 90)
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="SM86"):
        backend_runtime._require_cuda_architecture(extension, 86)
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="SM100"):
        backend_runtime._require_cuda_architecture(extension, 100)


def test_coherent_cuda_status_honors_optional_ffi_registration(monkeypatch):
    extension = _extension("beamz_cuda_streamed", "beamz_cuda_program")
    extension.coherent_backend_version = 1
    extension.device_info = lambda: {"name": "GPU", "major": 9, "minor": 0}
    registered = []
    monkeypatch.setattr(backend_runtime, "_load_extension", lambda: extension)
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)
    monkeypatch.setattr(
        backend_runtime.jax.ffi,
        "register_ffi_target",
        lambda name, capsule, **kwargs: registered.append(name),
    )
    status = backend_runtime.cuda_backend_status(register=False)
    assert status.available and not registered
    assert backend_runtime.cuda_backend_status().targets == status.targets
    assert sorted(registered) == list(status.targets)


def test_portable_import_without_custom_call_target_traits():
    """A fresh CPU import must work when the optional JAXLIB enum is absent."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import jaxlib.xla_client as xc; "
            "hasattr(xc, 'CustomCallTargetTraits') and delattr(xc, 'CustomCallTargetTraits'); "
            "import beamz; "
            "from beamz.simulation.backend import resolve_backend; "
            "assert resolve_backend('auto') == 'jax'",
        ],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        check=True,
        capture_output=True,
        text=True,
    )


def test_cuda_registration_without_custom_call_target_traits(monkeypatch):
    from jaxlib import xla_client

    monkeypatch.delattr(xla_client, "CustomCallTargetTraits", raising=False)
    extension = _extension("beamz_cuda_streamed", "beamz_cuda_program")
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)
    registrations = []
    monkeypatch.setattr(
        backend_runtime.jax.ffi,
        "register_ffi_target",
        lambda name, _capsule, **options: registrations.append((name, options)),
    )
    targets = backend_runtime.register_cuda_ffi_targets(extension)
    assert sorted(name for name, _ in registrations) == list(targets)
    assert all(
        options == {"platform": "CUDA", "api_version": 1}
        for _, options in registrations
    )


def test_auto_preserves_jax_for_unsupported_2d_simulations(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "auto" else backend,
    )
    simulation = bz.Simulation(
        domain=(0.4 * bz.um, 0.3 * bz.um),
        resolution=0.1 * bz.um,
        time=np.arange(3) * 1e-17,
    )

    program = simulation.compile(backend="auto")

    assert program.config.backend == "jax"


@pytest.mark.parametrize("backend", ["cuda_streamed", "cuda_mstep"])
@pytest.mark.parametrize("polarization", ["tm", "te"])
def test_explicit_cuda_rejects_2d_simulations(backend, polarization):
    simulation = bz.Simulation(
        domain=(0.4 * bz.um, 0.3 * bz.um),
        resolution=0.1 * bz.um,
        polarization=polarization,
        time=np.arange(3) * 1e-17,
    )

    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="3D simulation"):
        simulation.compile(backend=backend)


def _rectilinear_3d_simulation():
    grid = RectilinearGrid(
        np.asarray((0.0, 0.1, 0.3)),
        np.asarray((0.0, 0.15, 0.3)),
        np.asarray((0.0, 0.1, 0.3)),
    )
    shape = (2, 2, 2)
    materials = MaterialGrid(
        permittivity=np.ones(shape, dtype=np.float32),
        conductivity=np.float32(0.0),
        permeability=np.float32(1.0),
        resolution=0.1,
        shape=shape,
        grid=grid,
    )
    return bz.Simulation(material_grid=materials, time=np.arange(3) * 1e-17)


def test_auto_selects_streamed_cuda_for_rectilinear_3d_simulations(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "auto" else backend,
    )

    program = _rectilinear_3d_simulation().compile(backend="auto")

    assert program.config.backend == "cuda_streamed"


def test_explicit_streamed_cuda_accepts_rectilinear_3d_simulations(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "cuda_streamed" else backend,
    )

    program = _rectilinear_3d_simulation().compile(backend="cuda_streamed")

    assert program.config.backend == "cuda_streamed"
    assert program.config.metric_kind == "rectilinear"


def test_auto_preserves_jax_for_multi_device_sharding(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "auto" else backend,
    )
    monkeypatch.setattr(sharding_runtime, "_jax_devices_for_config", lambda _cfg: ())

    program = _rectilinear_3d_simulation().compile(
        backend="auto", sharding={"num_devices": 2}
    )

    assert program.config.backend == "jax"


def _full_tensor_3d_simulation():
    material_grid = MaterialGrid.from_raster_result(
        rasterize(
            Scene(
                (
                    Material(
                        epsilon_r=(
                            (3.0, 0.2, 0.0),
                            (0.2, 2.0, 0.0),
                            (0.0, 0.0, 1.0),
                        )
                    ),
                )
            ),
            Grid.uniform((0.0, 0.0, 0.0), (0.3, 0.3, 0.3), (3, 3, 3)),
            options=RasterOptions(smoothing="farjadpour_full"),
        )
    )
    return bz.Simulation(material_grid=material_grid, time=np.arange(3) * 1e-17)


def test_auto_preserves_jax_for_full_tensor_permittivity(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "auto" else backend,
    )

    program = _full_tensor_3d_simulation().compile(backend="auto")

    assert program.config.backend == "jax"


def test_explicit_streamed_cuda_compiles_full_tensor_permittivity(monkeypatch):
    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda _: "cuda_streamed")
    program = _full_tensor_3d_simulation().compile(backend="cuda_streamed")
    assert program.config.backend == "cuda_streamed"
    assert program.coefficients.e_inverse_offdiagonal.size > 0


def test_tensor_cuda_accepts_sharding_that_resolves_to_one_device(monkeypatch):
    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda _: "cuda_streamed")
    monkeypatch.setattr(sharding_runtime, "_jax_devices_for_config", lambda _: ())
    program = _full_tensor_3d_simulation().compile(
        backend="cuda_streamed", sharding=True
    )
    assert not program.sharding.layout.enabled
    assert program.coefficients.e_inverse_offdiagonal.size > 0


def test_cuda_status_exposes_complete_diagnostics():
    status = backend_runtime.CudaBackendStatus(
        available=True,
        extension_version="0.3.0",
        abi_version=3,
        targets=("beamz_cuda_streamed",),
        gpu_devices=("NVIDIA H100 80GB HBM3",),
        compute_capabilities=(90,),
    )

    assert status.as_dict() == {
        "available": True,
        "extension_version": "0.3.0",
        "abi_version": 3,
        "targets": ("beamz_cuda_streamed",),
        "gpu_devices": ("NVIDIA H100 80GB HBM3",),
        "compute_capabilities": (90,),
        "reason": None,
    }


def test_cuda_defaults_to_validated_streamed_target_on_sm90(monkeypatch):
    extension = _extension("beamz_cuda_streamed")
    monkeypatch.setattr(backend_runtime, "_gpu_devices", lambda: (_FakeDevice(),))
    monkeypatch.setattr(backend_runtime, "_load_extension", lambda: extension)
    monkeypatch.setattr(
        backend_runtime,
        "register_cuda_ffi_targets",
        lambda module=None: tuple(sorted(extension.registrations())),
    )

    assert backend_runtime.resolve_backend("cuda") == "cuda_streamed"
    assert backend_runtime.resolve_backend("cuda_streamed") == "cuda_streamed"
    assert backend_runtime.resolve_backend("auto") == "cuda_streamed"


@pytest.mark.parametrize("present", [False, True])
def test_mstep_is_explicit_and_requires_its_optional_target(monkeypatch, present):
    from beamz.simulation._cuda_abi import CUDA_MSTEP_TARGET

    extension = _extension(
        "beamz_cuda_streamed", *((CUDA_MSTEP_TARGET,) if present else ())
    )
    monkeypatch.setattr(backend_runtime, "_gpu_devices", lambda: (_FakeDevice(),))
    monkeypatch.setattr(backend_runtime, "_load_extension", lambda: extension)
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)
    registered = []
    monkeypatch.setattr(
        backend_runtime.jax.ffi,
        "register_ffi_target",
        lambda name, capsule, **kwargs: registered.append(name),
    )
    registrations = extension.registrations()
    probes = []

    def targets():
        probes.append(True)
        return registrations

    extension.registrations = targets
    assert backend_runtime.resolve_backend("auto") == "cuda_streamed"
    assert len(probes) == 1
    assert (CUDA_MSTEP_TARGET in registered) == present
    if present:
        assert backend_runtime.resolve_backend("cuda_mstep") == "cuda_mstep"
    else:
        with pytest.raises(backend_runtime.CudaBackendUnavailable, match="cuda_mstep"):
            backend_runtime.resolve_backend("cuda_mstep")


def test_mstep_rejects_nonuniform_metrics(monkeypatch):
    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda backend: backend)
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match="uniform"):
        _rectilinear_3d_simulation().compile(backend="cuda_mstep")


@pytest.mark.parametrize(
    ("extension", "message"),
    [
        (_extension("beamz_cuda_streamed", abi_version=1), "ABI mismatch"),
        (
            _extension("beamz_cuda_streamed", complete_streamed=False),
            "missing required streamed FFI targets",
        ),
    ],
)
def test_incompatible_cuda_extension_falls_back_or_fails_explicitly(
    monkeypatch, extension, message
):
    monkeypatch.setattr(backend_runtime, "_gpu_devices", lambda: (_FakeDevice(),))
    monkeypatch.setattr(backend_runtime, "_load_extension", lambda: extension)
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)

    status = backend_runtime.cuda_backend_status()

    assert not status.available
    assert message in (status.reason or "")
    assert backend_runtime.resolve_backend("auto") == "jax"
    with pytest.raises(backend_runtime.CudaBackendUnavailable, match=message):
        backend_runtime.resolve_backend("cuda_streamed")


@pytest.mark.parametrize("include_mstep", [False, True])
def test_typed_ffi_registrations_use_cuda_api_v1(monkeypatch, include_mstep):
    extension = _extension(
        "beamz_cuda_streamed",
        "beamz_cuda_program",
        *(("beamz_cuda_mstep",) if include_mstep else ()),
    )
    registrations = []
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)
    monkeypatch.setattr(
        backend_runtime.jax.ffi,
        "register_ffi_target",
        lambda name, capsule, **kwargs: registrations.append((name, capsule, kwargs)),
    )

    targets = backend_runtime.register_cuda_ffi_targets(extension)

    assert targets == (
        "beamz_cuda_adjoint",
        "beamz_cuda_material_adjoint",
        *(("beamz_cuda_mstep",) if include_mstep else ()),
        "beamz_cuda_program",
        "beamz_cuda_sharded",
        "beamz_cuda_streamed",
        "beamz_cuda_tensor_media",
    )
    assert {name for name, _, _ in registrations} == set(targets)
    # Plugins can replay this queue after registration returns. A nonzero
    # Python-side trait aborts replay on CUDA plugins that only accept the
    # capture metadata declared by the native handlers.
    assert all(
        options == {"platform": "CUDA", "api_version": 1}
        for _, _, options in registrations
    )


def test_cuda_registration_does_not_hide_other_plugin_errors(monkeypatch):
    extension = _extension("beamz_cuda_streamed")
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)

    def register(*_args, **_kwargs):
        raise RuntimeError("bad FFI capsule")

    monkeypatch.setattr(backend_runtime.jax.ffi, "register_ffi_target", register)
    with pytest.raises(RuntimeError, match="bad FFI capsule"):
        backend_runtime.register_cuda_ffi_targets(extension)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("xla", "jax"),
        ("cuda-streamed", "cuda_streamed"),
        ("cuda-mstep", "cuda_mstep"),
    ],
)
def test_backend_aliases(value, expected):
    assert backend_runtime.normalize_backend(value) == expected


def test_backend_participates_in_compiled_program_identity():
    from beamz.simulation.compile import CompiledProgramKey

    simulation = bz.Simulation(
        domain=(0.4 * bz.um, 0.3 * bz.um),
        resolution=0.1 * bz.um,
        time=np.arange(3) * 1e-17,
    )
    jax_key = CompiledProgramKey.from_request(
        simulation.to_request(num_steps=2, backend="jax")
    )
    cuda_key = CompiledProgramKey.from_request(
        simulation.to_request(num_steps=2, backend="cuda_streamed")
    )
    mstep_key = CompiledProgramKey.from_request(
        simulation.to_request(num_steps=2, backend="cuda_mstep")
    )

    assert jax_key != cuda_key
    assert jax_key.backend == "jax"
    assert cuda_key.backend == "cuda_streamed"
    assert mstep_key.backend == "cuda_mstep"
    assert mstep_key != cuda_key


def test_cuda_policy_participates_in_compiled_program_identity():
    from beamz.simulation.compile import CompiledProgramKey

    simulation = _rectilinear_3d_simulation()
    request = simulation.to_request(num_steps=2, backend="cuda_streamed")
    default_key = CompiledProgramKey.from_request(
        replace(
            request,
            run=replace(request.run, cuda_flags=backend_runtime.CUDA_DEFAULT_FLAGS),
        )
    )
    uncached_key = CompiledProgramKey.from_request(
        replace(
            request,
            run=replace(
                request.run,
                cuda_flags=(
                    backend_runtime.CUDA_DEFAULT_FLAGS
                    & ~backend_runtime.CUDA_GRAPH_CACHE
                ),
            ),
        )
    )
    smaller_cache_key = CompiledProgramKey.from_request(
        replace(
            request,
            run=replace(
                request.run,
                cuda_flags=backend_runtime.CUDA_DEFAULT_FLAGS,
                cuda_graph_cache_capacity=8,
            ),
        )
    )

    assert default_key != uncached_key
    assert default_key != smaller_cache_key


def test_cuda_policy_is_snapshotted_when_program_is_compiled(monkeypatch):
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda backend: "cuda_streamed" if backend == "cuda_streamed" else backend,
    )
    monkeypatch.delenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", raising=False)
    simulation = _rectilinear_3d_simulation()
    simulation.clear_compiled_cache()

    first = simulation.compile(backend="cuda_streamed")
    monkeypatch.setenv("BEAMZ_CUDA_DISABLE_GRAPH_CACHE", "1")
    monkeypatch.setenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", "8")
    second = simulation.compile(backend="cuda_streamed")

    assert first.config.cuda_flags & backend_runtime.CUDA_GRAPH_CACHE
    assert not second.config.cuda_flags & backend_runtime.CUDA_GRAPH_CACHE
    assert first.config.cuda_graph_cache_capacity == 32
    assert second.config.cuda_graph_cache_capacity == 8
    assert first is not second


@pytest.mark.parametrize("schedule", ["streamed", "mstep"])
def test_aliases_share_one_resolved_program_and_one_material_lookup_per_request(
    monkeypatch, schedule
):
    simulation = bz.Simulation(
        domain=(0.4 * bz.um,) * 3, resolution=0.1 * bz.um, time=np.arange(3) * 1e-17
    )
    original = bz.Simulation._material_grid
    lookups = []

    def lookup(self, **options):
        lookups.append(self)
        return original(self, **options)

    monkeypatch.setattr(bz.Simulation, "_material_grid", lookup)
    monkeypatch.setattr(
        backend_runtime,
        "resolve_backend",
        lambda name: "cuda_streamed" if name == "cuda" else name,
    )
    explicit = simulation.compile(backend="cuda", schedule=schedule)
    assert simulation.compile(backend=f"cuda-{schedule}") is explicit
    assert explicit.config.cuda_schedule == schedule
    assert len(lookups) == 2


def test_cuda_graph_cache_capacity_policy_is_bounded(monkeypatch):
    monkeypatch.delenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", raising=False)
    assert backend_runtime.cuda_graph_cache_capacity_from_env() == 32

    monkeypatch.setenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", "0")
    assert backend_runtime.cuda_graph_cache_capacity_from_env() == 0

    monkeypatch.setenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", "4097")
    with pytest.raises(ValueError, match="must be an integer from 0 to 4096"):
        backend_runtime.cuda_graph_cache_capacity_from_env()

    monkeypatch.setenv("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY", "many")
    with pytest.raises(ValueError, match="must be an integer from 0 to 4096"):
        backend_runtime.cuda_graph_cache_capacity_from_env()


def test_cuda_storage_axes_preserve_device_defaults(monkeypatch):
    monkeypatch.delenv("BEAMZ_CUDA_STORAGE_AXES", raising=False)
    assert backend_runtime.cuda_storage_axes_from_env() == (0, 1, 2)
    assert backend_runtime.cuda_storage_axes_from_env(sharded=True) == (2, 0, 1)
    monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", "012")
    assert backend_runtime.cuda_storage_axes_from_env(sharded=True) == (0, 1, 2)


@pytest.mark.parametrize("order", [None, "012", "201"])
def test_cuda_storage_axes_follow_single_device_fallback(monkeypatch, order):
    from beamz.simulation.execute import build_scan

    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda _: "cuda_streamed")
    monkeypatch.setattr(sharding_runtime, "_jax_devices_for_config", lambda _: ())
    monkeypatch.delenv("BEAMZ_CUDA_STORAGE_AXES", raising=False)
    if order is not None:
        monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", order)

    program = _rectilinear_3d_simulation().compile(
        backend="cuda_streamed", sharding=True
    )

    assert not program.sharding.layout.enabled
    assert program.config.cuda_storage_axes == tuple(map(int, order or "012"))
    if order == "201":
        with pytest.raises(ValueError, match="3D uniform-grid native graph"):
            build_scan(program)
    else:
        build_scan(program)


def test_cuda_storage_axes_are_snapshotted_and_cache_separated(monkeypatch):
    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda backend: backend)
    simulation = _rectilinear_3d_simulation()
    monkeypatch.delenv("BEAMZ_CUDA_STORAGE_AXES", raising=False)
    canonical = simulation.compile(backend="cuda_streamed")
    monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", "120")
    permuted = simulation.compile(backend="cuda_streamed")
    assert canonical.config.cuda_storage_axes == (0, 1, 2)
    assert permuted.config.cuda_storage_axes == (1, 2, 0)
    assert canonical is not permuted
    monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", "012")
    # With automatic layout search removed, the same explicit/default axes
    # describe the same immutable preparation and reuse one program.
    explicit = simulation.compile(backend="cuda_streamed")
    assert explicit.config.cuda_storage_axes == (0, 1, 2)
    assert explicit is canonical
    assert simulation.compile(backend="cuda_streamed") is explicit
    monkeypatch.delenv("BEAMZ_CUDA_STORAGE_AXES")
    assert simulation.compile(backend="cuda_streamed") is canonical


@pytest.mark.parametrize("order", ["021", "210", "auto", "123", ""])
def test_cuda_storage_axes_reject_unsupported_orders(order, monkeypatch):
    monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", order)
    with pytest.raises(ValueError, match="must be 012, 120, or 201"):
        backend_runtime.cuda_storage_axes_from_env()


def test_cuda_storage_axes_refuse_unsupported_scan(monkeypatch):
    from beamz.simulation.execute import build_scan

    monkeypatch.setattr(backend_runtime, "resolve_backend", lambda backend: backend)
    monkeypatch.setenv("BEAMZ_CUDA_STORAGE_AXES", "120")
    program = _rectilinear_3d_simulation().compile(backend="cuda_streamed")
    with pytest.raises(ValueError, match="uniform-grid native graph"):
        build_scan(program)


@pytest.mark.parametrize("name", ["hopper", "cuda_hopper", "cuda-hopper"])
def test_removed_hopper_backend_is_rejected(name, monkeypatch):
    with pytest.raises(ValueError, match="Unknown execution backend"):
        backend_runtime.resolve_backend(name)
    monkeypatch.setenv("BEAMZ_EXECUTION_BACKEND", name)
    with pytest.raises(ValueError, match="Unknown execution backend"):
        backend_runtime.normalize_backend(None)


def test_obsolete_extension_targets_are_not_registered(monkeypatch):
    extension = _extension("beamz_cuda_streamed", "beamz_cuda_hopper")
    registered = []
    monkeypatch.setattr(backend_runtime, "_REGISTERED_MODULE", None)
    monkeypatch.setattr(
        backend_runtime.jax.ffi,
        "register_ffi_target",
        lambda name, capsule, **kwargs: registered.append(name),
    )
    targets = backend_runtime.register_cuda_ffi_targets(extension)
    assert set(targets) == backend_runtime.CUDA_STREAMED_TARGETS
    assert set(registered) == backend_runtime.CUDA_STREAMED_TARGETS
