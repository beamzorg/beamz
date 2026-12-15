"""Lower requests to immutable programs and cache equivalent preparations."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable as _Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass as _is_dataclass
from types import SimpleNamespace
from weakref import ref as _ref

import jax

from beamz._cache_tokens import HashToken, cache_token
from beamz._helpers import env_bool
from beamz.design.discretization import MaterialGrid
from beamz.devices._boundary_compile import lower_boundaries
from beamz.devices.sources.specs import CustomSource as _CustomSource
from beamz.devices.sources.time import GaussianPulse as _GaussianPulse
from beamz.devices.sources.time import SampledSignal as _SampledSignal
from beamz.lattice import component_shapes

from ..execute.sharding import placement
from ..execute.sharding.placement import build_sharding_plan
from ..model import CompiledProgram, DomainSpec, RunSpec, SimulationRequest
from . import assembly
from .arrays.coefficients import _compile_coefficients
from .backend import _FIELD_PADDING, _CudaOptions, _resolve_run
from .resources.preparation_trace import preparation_phase, trace_preparation


def _index_kind(index):
    # Boolean masks and integer gathers compare equal, even inside a tuple.
    if isinstance(index, tuple):
        return tuple(map(_index_kind, index))
    return type(index).__name__


def _source_token(source):
    token = cache_token(source)
    if isinstance(source, _CustomSource):
        return token, _index_kind(source.index)
    clock = getattr(source, "source_time", None)
    if clock is None or type(clock) in (_GaussianPulse, _SampledSignal):
        return token
    # Respect explicit waveform keys. Otherwise private constructor inputs
    # of a custom frozen pulse may also affect sample().
    if not _is_dataclass(clock) or any(
        callable(getattr(clock, hook, None))
        for hook in ("cache_spec", "canonical_spec")
    ):
        return token
    return token, tuple(
        (f.name, cache_token(getattr(clock, f.name)))
        for f in dataclass_fields(clock)
        if f.init and f.name.startswith("_") and f.metadata.get("beamz_cache", True)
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
            **assembly._run_fields(request.run),
            domain=request.domain,
            materials=request.materials,
            sources=tuple(map(_source_token, request.sources)),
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


def _compiler_ref(factory):
    # Avoid retaining a compiler's closure when it supports weak references.
    try:
        return _ref(factory)
    except TypeError:
        return lambda: factory


@dataclass(frozen=True, slots=True)
class _CachedProgram:
    program: CompiledProgram
    factory: _Callable[[], object]
    owner: _ref


_MAX_COMPILED_PROGRAMS = 4
_PROGRAM_CACHE: OrderedDict[CompiledProgramKey, _CachedProgram] = OrderedDict()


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


def _cached(cache, key, capacity, prepare, *, matches=None):
    """Keep the most recently used immutable grids or programs alive."""
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
        if matches is None or matches(value):
            return value
    value = cache[key] = prepare()
    if len(cache) > capacity:
        cache.popitem(last=False)
    return value


@trace_preparation("compile_plan")
def compile_simulation(request: SimulationRequest) -> CompiledProgram:
    """Build an immutable executable plan from a simulation request."""
    assembly._check_magnetic_cfl(request)
    media, domain = request.materials, request.domain
    full_tensor = media.uses_full_permittivity
    vector = assembly._validate_media(request, full_tensor)
    bloch = any(vector)
    # Resolve the actual mesh using shape metadata before any volume allocation.
    shapes = component_shapes(media.shape, domain.polarization_2d)
    metadata = SimpleNamespace(
        permittivity=SimpleNamespace(shape=media.shape),
        **{name: SimpleNamespace(shape=shape) for name, shape in shapes.items()},
    )
    sharding = build_sharding_plan(
        metadata,
        placement.normalize_sharding_config(request.compiler_sharding),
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
    logical_grid = assembly._compile_grid(
        request,
        boundary_data,
        shapes=shapes,
        complex_fields=bloch,
        region_setup=region_setup,
    )
    config = assembly._run_config(request, sharding)
    sources, monitors = assembly._compile_devices(
        request, logical_grid, sharding, config, vector
    )
    periodic = boundary_data.periodic_axes
    fields = logical_grid
    tensors = media.yee_tensors
    if media.tensor_dispersion:
        from .physics.anisotropic import vacuum_coefficient_grid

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
    boundary = assembly._compile_boundary(fields, config, boundary_data)
    coefficients, boundary = placement.lower_compiled_arrays(
        coefficients, boundary, layout
    )
    metrics = placement.lower_derivative_metrics(
        assembly._compile_derivative_metrics(media, periodic), layout
    )
    if config.backend != "jax" and layout.enabled:
        from ..cuda.runtime.sharding import validate_sharded_config

        validate_sharded_config(config, boundary, sharding)
    from .physics.dispersion import compile_dispersion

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
        from ..execute.sharding.placement import place_tree

        with preparation_phase("coefficient_generation_and_placement"):
            program = replace(
                program, coefficients=place_tree(program, program.coefficients)
            )
    return program


def _lower_program(request, signature, factory, simulation):
    """Share constitutive storage only between standard compiler products."""
    if factory is compile_simulation:
        key = _preparation_key(signature)
        for candidate, entry in reversed(_PROGRAM_CACHE.items()):
            if entry.factory() is not factory or _preparation_key(candidate) != key:
                continue
            with preparation_phase("reuse_material_preparation"):
                program = entry.program
                config = assembly._run_config(request, program.sharding)
                # Only this same immutable simulation guarantees identical
                # custom source behavior and device addresses across horizons.
                if (
                    entry.owner() is simulation
                    and candidate.backend == signature.backend
                ):
                    return replace(program, config=config)
                full_tensor = bool(program.coefficients.e_inverse_offdiagonal.size)
                vector = assembly._validate_media(request, full_tensor)
                sources, monitors = assembly._compile_devices(
                    request, program.grid, program.sharding, config, vector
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
        loop_kind=assembly._loop_kind(os.getenv("BEAMZ_COMPILED_LOOP_KIND", "scan")),
        source_single_slab_dense=env_bool("BEAMZ_SOURCE_SINGLE_SLAB_DENSE"),
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
        sharding=placement.sharding_cache_token(sharding),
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
        from ..cuda.mstep.tuning import tuning_policy_from_env

        policy = tuning_policy_from_env()
        if run.backend == "cuda_streamed" and policy[0] == "calibrate":
            tuning = policy
    signature = CompiledProgramKey.from_request(request, tuning or overrides)

    def prepare():
        budget = run._cuda_memory_budget_bytes
        device = "cpu" if budget or native_options else simulation.setup_device_resolved
        with setup_context_factory(device):
            program = _lower_program(request, signature, compile_factory, simulation)
        if tuning is not None:
            from ..cuda.mstep.tuning import select_program

            program = select_program(program, signature, tuning)
        if budget:
            from .resources.memory import _cuda_working_set

            _cuda_working_set(program, donate_state=True, enforce=True)
        return _CachedProgram(program, _compiler_ref(compile_factory), _ref(simulation))

    return _cached(
        _PROGRAM_CACHE,
        signature,
        _MAX_COMPILED_PROGRAMS,
        prepare,
        matches=lambda entry: entry.factory() is compile_factory,
    ).program
