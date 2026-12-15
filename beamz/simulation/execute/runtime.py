"""Place and restore state, cache executables and detach acquired results."""

from __future__ import annotations

import os
import pathlib
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter
from types import MappingProxyType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from beamz._helpers import env_bool
from beamz.lattice import _FIELD_COMPONENTS

from ..compile.resources.memory import _cuda_working_set
from ..compile.resources.preparation_trace import trace_preparation
from ..model import CompiledProgram, SimulationState, _copy_initial_field
from ..results import MonitorResults, SimulationPerformance, SimulationResults
from ..results import observe as monitor_runtime
from .scan import build_scan
from .sharding import placement as sharding_runtime
from .step import ScanResult

# Runtime owns executable caching and device placement; immutable plans own numerical
# meaning. Separating those lifetimes makes continuation and cache reuse safe.


def _init_persistent_cache():
    if (
        not env_bool("BEAMZ_ENABLE_JAX_PERSISTENT_CACHE")
        or env_bool("BEAMZ_DISABLE_JAX_PERSISTENT_CACHE")
        or os.environ.get("JAX_COMPILATION_CACHE_DIR")
    ):
        return
    cache_dir = os.getenv("BEAMZ_JAX_CACHE_DIR")
    if cache_dir is None:
        # Keep incompatible JAX executables in separate namespaces.
        root = pathlib.Path.home() / ".cache" / "beamz" / "jax_cache"
        version = f"jax-{jax.__version__}"
        abi = f"py{sys.version_info.major}{sys.version_info.minor}"
        arch = platform.machine() or "unknown"
        cache_dir = str(root / version / jax.default_backend() / arch / abi)
    try:
        from jax.experimental.compilation_cache import compilation_cache as cc

        cc.set_cache_dir(cache_dir)
    except Exception:
        jax.config.update("jax_compilation_cache_dir", cache_dir)


@dataclass(slots=True)
class _ExecutionCache:
    # Cache lowered/compiled functions per runtime signature. Keeping it outside immutable
    # plan equality prevents compilation artifacts from changing semantic identity.
    compiled_scan: Callable[..., ScanResult] | None = None
    compiled_scan_donating: Callable[..., ScanResult] | None = None
    executables: dict[bool, tuple[tuple, Any]] = field(default_factory=dict)
    private_program: CompiledProgram | None = None

    def scan(self, donate_state: bool) -> Any:
        return self.compiled_scan_donating if donate_state else self.compiled_scan


@lru_cache(maxsize=8)
def execution_cache(program: CompiledProgram) -> _ExecutionCache:
    """CompiledProgram has identity equality; both ownership variants share its LRU entry."""
    return _ExecutionCache()


def clear_execution_cache() -> None:
    from ..cuda.engine._runtime import _clear

    _clear()
    execution_cache.cache_clear()


def _promoted(value, dtype):
    dtype = jnp.result_type(value.dtype, dtype)
    return value if value.dtype == dtype else value.astype(dtype)


def _monitor_inputs(program, continuation, fields, steps):
    """Restore compatible history before allocating any recorder buffers."""
    recorders = [spec for spec in program.monitors if spec.recorder_index >= 0]
    if (
        program.monitors
        and continuation is not None
        and continuation.counts.shape == (len(program.monitors),)
        and tuple(value.shape[1:] for value in continuation.recorded_fields)
        == tuple(shape for spec in recorders for shape in spec.field_shapes)
    ):
        values = {
            key: getattr(continuation, key) for key in monitor_runtime.MONITOR_FIELDS
        }
    else:
        values = monitor_runtime.empty_monitor_values(program, num_steps=steps)
    recorded = list(values["recorded_fields"])
    for spec in recorders:
        for name, index in zip(
            spec.canonical_components, spec.field_buffer_indices, strict=True
        ):
            recorded[index] = _promoted(recorded[index], fields[name.lower()].dtype)
    values["recorded_fields"] = tuple(recorded)
    return values


@trace_preparation("initial_state")
def initial_program_state(
    program: CompiledProgram,
    *,
    t: float,
    current_step: int,
    continuation: SimulationState | None = None,
    monitor_steps: int | None = None,
) -> SimulationState:
    """Allocate or restore every runtime buffer required by a compiled plan."""
    from ..compile.physics import dispersion as media

    cpml, layout = program.boundary.cpml, program.sharding.layout

    def field(name: str):
        seed = getattr(program.grid, name)
        if continuation is not None:
            return _promoted(getattr(continuation, name.lower()), seed.dtype)
        if layout.enabled and isinstance(seed, np.ndarray) and not any(seed.strides):
            # Allocate the compiled zero lattice directly on its destination mesh.
            shape = layout.padded_shapes[name]
            target = sharding_runtime._array_sharding(
                program, jax.ShapeDtypeStruct(shape, seed.dtype), program.sharding.mesh
            )
            return jax.jit(
                lambda: jnp.zeros(shape, dtype=seed.dtype), out_shardings=target
            )()
        return _copy_initial_field(seed)

    def restore_psi(phase, dtype):
        terms = getattr(cpml, f"{phase}_terms")
        old = getattr(continuation, f"cpml_psi_{phase}_terms", ())
        shapes = tuple(term.slab.shape for term in terms)
        # A changed boundary plan invalidates the entire phase's memories.
        if len(old) != len(terms) or any(
            v.shape
            not in (term.slab.shape, sharding_runtime.logical_cpml_shape(layout, term))
            for v, term in zip(old, terms, strict=True)
        ):
            if layout.enabled:
                zero = np.zeros((), dtype=np.dtype(dtype))
                return tuple(np.broadcast_to(zero, s) for s in shapes)
            return tuple(jnp.zeros(s, dtype=dtype) for s in shapes)

        # Keep host slabs on the host and evolved device arrays on the device.
        return tuple(
            sharding_runtime._pad_high_to_shape(value.astype(dtype, copy=False), shape)
            for value, shape in zip(old, shapes, strict=True)
        )

    fields = {c.lower(): field(c) for c in _FIELD_COMPONENTS}
    return SimulationState(
        polarization=media.initial_polarization(program.dispersion, continuation)
        if program.dispersion is not None
        else (),
        **fields,
        cpml_psi_h_terms=restore_psi("h", fields["hx"].dtype),
        cpml_psi_e_terms=restore_psi("e", fields["ez"].dtype),
        **_monitor_inputs(program, continuation, fields, monitor_steps),
        t=jnp.asarray(t, dtype=jnp.float32),
        current_step=jnp.asarray(current_step, dtype=jnp.int32),
    )


def build_program_scan(program: CompiledProgram, *, donate_state: bool = False):
    """Build and cache the JIT scan only when execution first needs it."""
    cache = execution_cache(program)
    scan = build_scan(program, donate_state=bool(donate_state))
    cache.executables.pop(donate_state, None)
    if donate_state:
        cache.compiled_scan_donating = scan
    else:
        cache.compiled_scan = scan
    return scan


def program_is_compiled(
    program: CompiledProgram, *, donate_state: bool = False
) -> bool:
    """Return whether the requested ownership variant is already cached."""
    return execution_cache(program).scan(donate_state) is not None


def run_program(
    program: CompiledProgram, state: SimulationState, *, donate_state: bool = False
) -> SimulationState:
    """Place state and coefficients, then execute the program's cached scan."""
    scan, arguments = _prepare_execution(program, state, donate_state=donate_state)
    return scan(*arguments)


def _place_state(program, state):
    return sharding_runtime.prepare_state(
        program,
        state,
        replicated_fields=(*monitor_runtime.MONITOR_FIELDS, "t", "current_step"),
    )


def _prepare_execution(program, state, *, donate_state=False, eager=False):
    """Place inputs once and optionally compile before entering the runtime timer."""
    _cuda_working_set(program, donate_state=donate_state, enforce=True)
    state = _place_state(program, state)
    coeffs = sharding_runtime.place_tree(program, program.coefficients)
    arguments = _execution_arguments(program, state, coeffs)
    cache = execution_cache(program)
    # Starting mid-run without a checkpoint allocates only the remaining frames.
    # Retain one executable per ownership mode, never the history buffers.
    history = tuple(row.shape for row in state.recorded_steps)
    previous, scan = cache.executables.get(donate_state, ((), None))
    if scan is None or previous != history:
        scan = cache.scan(donate_state) or build_program_scan(
            program, donate_state=donate_state
        )
        if eager:
            scan = scan.lower(*arguments).compile()
            cache.executables[donate_state] = history, scan
    return scan, arguments


def _execution_arguments(program, state, coeffs):
    """Keep grid-sized ADE arrays out of the compiled loop's constant payload."""
    if program.dispersion is None or not program.dispersion.coefficients:
        return state, coeffs
    poles = tuple(record[1:] for record in program.dispersion.coefficients)
    return state, coeffs, poles


def cuda_schedule_report(program, *, donate_state=False):
    """Return the frozen schedule decision without executing a timing trial."""
    from copy import deepcopy

    scan = execution_cache(program).scan(donate_state) or build_program_scan(
        program, donate_state=donate_state
    )
    return deepcopy(scan.cuda_schedule_decision)


def _execution_report(program, *, donate_state, reason="", contract=None):
    decision = cuda_schedule_report(program, donate_state=donate_state)
    jax_backend = program.config.backend == "jax"
    report = {
        "backend": "jax" if jax_backend else "cuda",
        "binding": "jax" if jax_backend else "ffi",
        "schedule": decision.get("selected", "streamed"),
        "memory_budget_bytes": getattr(program.config, "_cuda_memory_budget_bytes", 0),
        "memory_contract": "estimated per-run working set including reserve; allocator reservations excluded",
        "reason": reason or decision.get("reason", ""),
    }
    if contract is not None:
        report.update(
            state_ownership=contract.ownership,
            initial_step=contract.initial_step,
            final_step=contract._stop,
        )
    return MappingProxyType(report)


def step_program(
    program: CompiledProgram, state: SimulationState, *, donate_state: bool = False
) -> SimulationState:
    """Execute a program compiled for exactly one canonical timestep."""
    if program.config.num_steps != 1:
        raise ValueError("CompiledProgram.step() requires num_steps=1.")
    return run_program(program, state, donate_state=donate_state)


def _decode_monitor_results(
    sim, program, state, *, owned_recordings: bool = False
) -> dict[str, MonitorResults]:
    """Detach packed rows, or just spectral coordinates for objective binding."""
    if state is None:
        empty = np.empty(0)
        return {
            spec.name: MonitorResults(
                monitor,
                {},
                empty,
                empty,
                empty,
                dft_frequencies=monitor.freqs.ravel(),
                sample_region=spec.sample_region,
            )
            for spec, monitor in zip(program.monitors, sim.monitors, strict=True)
        }
    # Final decoding reads every normalization weight. Copy that short vector
    # once, leaving the DFT fields and the checkpoint state untouched.
    if (
        isinstance(state, SimulationState)
        and isinstance(state.dft_weight_sum, jax.Array)
        and state.dft_weight_sum.size
        and len(state.dft_weight_sum.devices()) == 1
    ):
        state = state._replace(dft_weight_sum=np.asarray(state.dft_weight_sum))
    return {
        spec.name: MonitorResults.from_compiled_state(
            sim.monitors[spec.monitor_index],
            spec,
            state,
            program.config,
            owned_recordings=owned_recordings,
        )
        for spec in program.monitors
    }


def _compiled_source_launch_powers(program, source_count: int):
    """Return a source power only when all of its compiled terms agree."""
    powers: list[float | None] = [None] * int(source_count)
    conflicts = set()
    for spec in program.sources:
        index = int(getattr(spec, "source_index", -1))
        value = getattr(spec, "launched_power", None)
        if value is None or not 0 <= index < len(powers):
            continue
        power = float(value)
        first = powers[index]
        if first is None:
            first = powers[index] = power
        if not abs(power - first) <= 1e-10 * max(1.0, abs(first)):
            conflicts.add(index)
    return tuple(None if i in conflicts else p for i, p in enumerate(powers))


def runtime_inputs(
    program: CompiledProgram, state: SimulationState | None, *, monitor_steps: int
) -> SimulationState:
    """Initialize a fresh segment or restore its continuation buffers."""
    t, step = (program.config.t0, 0) if state is None else (state.t, state.current_step)
    return initial_program_state(
        program, t=t, current_step=step, continuation=state, monitor_steps=monitor_steps
    )


class _ProgramStepper:
    """Keep the scan, placed coefficients and state local to one execution."""

    def __init__(
        self, programs, state, *, monitor_steps, donate_state, timed, precompile=False
    ):
        self.programs = programs
        self.donate_state = donate_state
        self.timed = timed
        self.eager = timed or precompile
        first, *tails = programs.values()
        self.state = runtime_inputs(first, state, monitor_steps=monitor_steps)
        self._prepare(first)
        for tail in tails:
            if precompile and donate_state not in execution_cache(tail).executables:
                _prepare_execution(
                    tail, self.state, donate_state=donate_state, eager=True
                )

    def _prepare(self, program):
        self.program = program
        self.scan, arguments = _prepare_execution(
            program, self.state, donate_state=self.donate_state, eager=self.eager
        )
        self.state, *self.inputs = arguments

    def _advance(self, steps, *, snapshot=True):
        program = self.programs[steps]
        if program is not self.program:
            self._prepare(program)
        elif program.sharding.layout.enabled:
            # Scan results can use a different placement from the inputs.
            self.state = _place_state(program, self.state)
        started = perf_counter() if self.timed else 0.0
        self.state = self.scan(self.state, *self.inputs)
        self.state.ez.block_until_ready()
        elapsed = (
            max(perf_counter() - started, np.finfo(float).tiny) if self.timed else 0.0
        )
        # Observers that need only the clock can reuse the padded device state.
        state = (
            sharding_runtime.crop_state(program, self.state) if snapshot else self.state
        )
        return state, elapsed


def compiled_xla_memory_analysis(
    program: CompiledProgram, state: SimulationState, *, monitor_steps: int
) -> dict:
    """Return backend memory data for the exact placed program and state."""
    scan, arguments = _prepare_execution(
        program, runtime_inputs(program, state, monitor_steps=monitor_steps)
    )
    compiled = (
        scan if hasattr(scan, "memory_analysis") else scan.lower(*arguments).compile()
    )
    analysis = getattr(compiled, "memory_analysis", lambda: None)()
    if analysis is None:
        return {"available": False}
    scalars = (int, float, str, bool, type(None))
    report = {
        name: value
        for name in dir(analysis)
        if not name.startswith("_")
        and isinstance(value := getattr(analysis, name), scalars)
    }
    return {"available": True, **report}


def _run_results(
    simulation,
    program,
    state,
    *,
    steps=0,
    runtime_s=None,
    completed_steps=None,
    store_full_materials=False,
    termination=None,
    **decode_options,
) -> SimulationResults:
    """Detach observations and report execution-only timing for every backend."""
    stats = None
    if runtime_s is not None:
        stats = SimulationPerformance(
            runtime_s=runtime_s,
            cells=int(np.prod(program.grid.permittivity.shape)),
            steps=steps,
        )
    results = SimulationResults.from_run(
        simulation,
        runtime_fields=program.grid,
        monitor_results=_decode_monitor_results(
            simulation, program, state, **decode_options
        ),
        completed_steps=completed_steps,
        store_full_materials=store_full_materials,
        source_launch_powers=_compiled_source_launch_powers(
            program, len(simulation.sources)
        ),
        performance=stats,
    )
    if stats is not None:
        print(f"Simulation runtime: {stats.runtime_s:.2f} s")
        print(f"GCUPS: {stats.gcups:.3f}")
    if termination is not None:
        # This freshly detached result has not escaped to the caller yet.
        object.__setattr__(results, "termination", termination)
    return results


_init_persistent_cache()
