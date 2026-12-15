"""Lower requests to immutable programs and cache equivalent preparations."""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax

from beamz._cache_tokens import HashToken, cache_token
from beamz._helpers import env_bool
from beamz.design.discretization import MaterialGrid
from beamz.devices._boundary_compile import lower_boundaries
from beamz.lattice import component_shapes
from beamz.simulation.compile.arrays.coefficients import _compile_coefficients
from beamz.simulation.compile.assembly import (
    _check_magnetic_cfl,
    _compile_boundary,
    _compile_derivative_metrics,
    _compile_grid,
    _loop_kind,
    _prepare_compilation,
    _run_fields,
    _validate_media,
    _wavevector,
)
from beamz.simulation.compile.backend import _FIELD_PADDING, _CudaOptions, _resolve_run
from beamz.simulation.compile.resources.preparation_trace import (
    preparation_phase,
    trace_preparation,
)
from beamz.simulation.execute.sharding.placement import (
    build_sharding_plan,
    lower_compiled_arrays,
    lower_derivative_metrics,
    normalize_sharding_config,
    sharding_cache_token,
)
from beamz.simulation.model import (
    CompiledProgram,
    DomainSpec,
    RunSpec,
    SimulationRequest,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompiledProgramKey(RunSpec):
    domain: DomainSpec
    materials: MaterialGrid
    sources: tuple[HashToken, ...]
    monitors: tuple[HashToken, ...]
    boundaries: tuple[HashToken, ...]
    cuda_tuning_policy: tuple = ()

    @classmethod
    def from_request(cls, request: SimulationRequest, tuning=()) -> CompiledProgramKey:
        return cls(
            **_run_fields(request.run),
            domain=request.domain,
            materials=request.materials,
            sources=tuple(map(cache_token, request.sources)),
            monitors=tuple(map(cache_token, request.monitors)),
            boundaries=tuple(map(cache_token, request.boundaries)),
            cuda_tuning_policy=tuning,
        )


def _preparation_key(key: CompiledProgramKey):
    """Horizon, observation plans and CUDA schedules share constitutive storage."""
    return (
        key.domain,
        key.materials,
        key.boundaries,
        key.dt,
        key.sharding,
        key.backend != "jax",
        key.cuda_flags & _FIELD_PADDING,
    )


_MAX_COMPILED_PROGRAMS = 4
_PROGRAM_CACHE: OrderedDict[CompiledProgramKey, CompiledProgram] = OrderedDict()


def _resolved_setup_device_context(resolved_device):
    """Place setup work on CPU only when explicitly requested."""
    if str(resolved_device).strip().lower() != "cpu":
        return nullcontext(None)
    try:
        devices = jax.devices("cpu")
        return jax.default_device(devices[0]) if devices else nullcontext(None)
    except Exception:
        return nullcontext(None)


def clear_program_cache() -> None:
    """Drop cached immutable compiled plans."""
    _PROGRAM_CACHE.clear()


def _cached(cache, key, capacity, prepare):
    """Keep the most recently used immutable grids or programs alive."""
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
        return value
    value = cache[key] = prepare()
    if len(cache) > capacity:
        cache.popitem(last=False)
    return value


@trace_preparation("compile_plan")
def compile_simulation(request: SimulationRequest) -> CompiledProgram:
    """Build an immutable executable plan from a simulation request."""
    _check_magnetic_cfl(request)
    vector = _wavevector(request)
    media, domain, bloch = request.materials, request.domain, any(vector)
    full_tensor = media.uses_full_permittivity
    _validate_media(request, bloch=bloch, full_tensor=full_tensor)
    # Resolve the actual mesh using shape metadata before any volume allocation.
    shapes = component_shapes(media.shape, domain.polarization_2d)
    metadata = SimpleNamespace(
        permittivity=SimpleNamespace(shape=media.shape),
        **{name: SimpleNamespace(shape=shape) for name, shape in shapes.items()},
    )
    sharding = build_sharding_plan(
        metadata,
        normalize_sharding_config(request.compiler_sharding),
        is_3d=domain.is_3d,
        aligned_components=True,
    )
    region_setup = (
        (sharding.layout.enabled or request._native_preparation)
        and not jax.config.read("jax_enable_x64")
        and domain.is_3d
        and not full_tensor
        and all(getattr(b, "formulation", "cpml") == "cpml" for b in request.boundaries)
    )
    # 1. Lower all boundaries once, then collocate materials on the resulting lattice.
    with preparation_phase("boundaries"):
        boundary_data = lower_boundaries(
            media,
            shapes,
            request.boundaries,
            domain.size,
            request.run.dt,
            polarization_2d=domain.polarization_2d,
            region_setup=region_setup,
            plane_2d=domain.plane_2d,
        )
    logical_grid = _compile_grid(
        request,
        boundary_data,
        shapes=shapes,
        complex_fields=bloch,
        region_setup=region_setup,
    )
    config, sources, monitors = _prepare_compilation(
        request, logical_grid, sharding, vector
    )
    periodic = boundary_data.periodic_axes
    fields = logical_grid
    tensors = media.yee_tensors
    if media.tensor_dispersion:
        from beamz.simulation.compile.physics.anisotropic import vacuum_coefficient_grid

        # Full static tensors (non-symmetric or off-diagonal-conductive media)
        # are applied box-locally after a vacuum E update; the plan itself is
        # compiled from ``logical_grid``.
        fields, tensors = vacuum_coefficient_grid(logical_grid, periodic)
    layout = sharding.layout
    coefficients, electric_inverse = _compile_coefficients(
        request,
        fields,
        config,
        tensors,
        periodic,
        region_setup=region_setup,
        full_tensor=full_tensor,
    )
    boundary = _compile_boundary(fields, config, boundary_data)
    coefficients, boundary = lower_compiled_arrays(coefficients, boundary, layout)
    metrics = lower_derivative_metrics(
        _compile_derivative_metrics(media, periodic), layout
    )
    if config.backend != "jax" and layout.enabled:
        from beamz.simulation.cuda.runtime.sharding import validate_sharded_config

        validate_sharded_config(config, boundary, sharding)
    from beamz.simulation.compile.physics.dispersion import compile_dispersion

    dispersion = compile_dispersion(
        logical_grid,
        config.dt,
        periodic,
        complex_fields=bloch,
        electric_inverse=electric_inverse,
    )
    program = CompiledProgram(
        grid=logical_grid,
        config=config,
        coefficients=coefficients,
        dispersion=dispersion,
        metrics=metrics,
        boundary=boundary,
        sources=sources,
        monitors=monitors,
        sharding=sharding,
    )

    if region_setup and not request._native_preparation:
        # Recipes retain only immutable inputs; the program owns one final runtime
        # representation. Continuation must never regenerate or transfer it.
        from beamz.simulation.execute.sharding.placement import place_tree

        with preparation_phase("coefficient_generation_and_placement"):
            program = replace(
                program, coefficients=place_tree(program, program.coefficients)
            )
    return program


def _lower_program(request, signature, factory):
    """Share constitutive storage across horizons, not across custom compilers."""
    if factory is compile_simulation:
        key = _preparation_key(signature)
        for candidate, program in reversed(_PROGRAM_CACHE.items()):
            if _preparation_key(candidate) != key:
                continue
            with preparation_phase("reuse_material_preparation"):
                config, sources, monitors = _prepare_compilation(
                    request, program.grid, program.sharding, _wavevector(request)
                )
                return replace(
                    program, config=config, sources=sources, monitors=monitors
                )
    return factory(request)


@trace_preparation("public_compile")
def compile_program(
    simulation,
    *,
    num_steps: int | None = None,
    sharding=None,
    backend: str | None = "auto",
    progress: bool = False,
    schedule: str | None = None,
    expected_runs: int = 1,
    setup_context_factory=None,
    compile_factory=None,
    backend_resolver=None,
    native_preparation: bool = False,
    native_options: _CudaOptions | None = None,
) -> CompiledProgram:
    """Compile or reuse the immutable program for one execution horizon."""
    steps = int(simulation.num_steps if num_steps is None else num_steps)
    if steps <= 0:
        raise ValueError("num_steps must be > 0")

    request = simulation.to_request(
        num_steps=steps,
        loop_kind=_loop_kind(os.getenv("BEAMZ_COMPILED_LOOP_KIND", "scan")),
        source_single_slab_dense=env_bool("BEAMZ_SOURCE_SINGLE_SLAB_DENSE"),
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
        sharding=sharding_cache_token(sharding),
        compiler_sharding=sharding,
        progress=progress,
    )
    run, overrides = _resolve_run(request, backend_resolver, native_options)
    request = replace(request, run=run, _native_preparation=native_preparation)
    setup_context_factory = setup_context_factory or _resolved_setup_device_context
    compile_factory = compile_factory or compile_simulation
    if native_preparation:
        with setup_context_factory("cpu"):
            return compile_factory(request)

    tuning = None
    if run.backend != "jax" and native_options is None:
        from beamz.simulation.cuda.mstep.tuning import tuning_policy_from_env

        policy = tuning_policy_from_env()
        if run.backend == "cuda_streamed" and policy[0] == "calibrate":
            tuning = policy
    signature = CompiledProgramKey.from_request(request, tuning or overrides)

    def prepare():
        budget = run._cuda_memory_budget_bytes
        device = "cpu" if budget or native_options else simulation.setup_device_resolved
        with setup_context_factory(device):
            program = _lower_program(request, signature, compile_factory)
        if tuning is not None:
            from beamz.simulation.cuda.mstep.tuning import select_program

            program = select_program(program, signature, tuning)
        if budget:
            from beamz.simulation.compile.resources.memory import _cuda_working_set

            _cuda_working_set(program, donate_state=True, enforce=True)
        return program

    return _cached(_PROGRAM_CACHE, signature, _MAX_COMPILED_PROGRAMS, prepare)
