"""Scan execution, caching, continuation, and runtime placement."""

from __future__ import annotations

import inspect
import os
import pathlib
import platform
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz._helpers import (
    _finish_inline_progress,
    _print_inline_progress,
    _print_inline_status,
    env_bool,
)
from beamz.const import EPS_0, MU_0
from beamz.devices.monitors.compiler import vector_dft_only
from beamz.devices.sources.compiler import (
    BatchedSlabGroup,
    CompiledSourceSpec,
    batch_slab_specs,
)
from beamz.lattice import _ACTIVE_2D, _FIELD_COMPONENTS, component_axis_offsets_3d
from beamz.simulation.boundary_masks import compact_boundary_masks
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    RunConfig,
    SimulationState,
    UpdateCoefficients,
    _copy_initial_field,
    _StateContract,
)
from beamz.simulation.preparation_trace import trace_preparation

from . import distributed_sources
from . import kernels as update_runtime
from . import observe as monitor_runtime
from . import sharding as sharding_runtime
from .memory import _cuda_working_set, cuda_capacity_schedule
from .results import (
    MonitorResults,
    RunProgress,
    RunTermination,
    SimulationPerformance,
    SimulationResults,
    SimulationRun,
    _raw_dft_fields,
)

# Magnetic and electric injections follow the phase used for normalization.
SOURCE_PHASE_COMPONENTS = {
    phase: _FIELD_COMPONENTS[3:] if phase == "h" else _FIELD_COMPONENTS[:3]
    for phase in ("pre_e", "h", "e")
}
SourceBatchMap = dict[
    tuple[str, str], tuple[BatchedSlabGroup | None, tuple[CompiledSourceSpec, ...]]
]

# Native CUDA calls capture one graph node sequence per step. Keep captures small
# enough to instantiate predictably, then replay the same executable from an XLA loop.
# The even bound also keeps the temporal ping-pong kernel on its fast return layout.
CUDA_GRAPH_MAX_STEPS = 256


def _axis_integration_weights(edges, offset: float, count: int) -> np.ndarray:
    """Return control-volume widths for one edge- or center-aligned Yee axis."""
    edges = np.asarray(edges, dtype=np.float64)
    widths = np.diff(edges)
    count = int(count)
    if offset == 0.5:
        if count != widths.size:
            raise ValueError("Center-aligned Yee support does not match the grid.")
        return widths
    if offset != 0.0 or count != edges.size:
        raise ValueError("Edge-aligned Yee support does not match the grid.")
    padded = np.pad(widths, 1)
    return 0.5 * (padded[:-1] + padded[1:])


def _integration_widths(
    geometry, shape: tuple[int, ...], component: str | None = None
) -> tuple[np.ndarray, ...]:
    """Separable volume weights for a Yee component or the shared nodes."""
    offsets = component_axis_offsets_3d(component) if component else {}
    return tuple(
        _axis_integration_weights(
            getattr(geometry, axis + "_edges"), offsets.get(axis, 0.0), count
        )
        for axis, count in zip("zyx"[-len(shape) :], shape, strict=True)
    )


def _energy_terms(program: CompiledProgram, state: SimulationState | None = None):
    """Precompute field, material, and measure names for energy diagnostics.

    With ``state``, each full-grid material and measure takes the sharding of its
    field. A sharded run then integrates energy where the fields live instead of
    building whole-grid arrays on the default device.
    """
    grid, cfg = program.grid, program.config
    active = _FIELD_COMPONENTS if cfg.is_3d else _ACTIVE_2D[cfg.polarization_2d]
    extent = grid.geometry.extent
    volume = float(extent[0] * extent[1] * (extent[2] if cfg.is_3d else 1.0))

    def measure(shape: tuple, component: str | None = None, target=None):
        weights, *rest = _integration_widths(grid.geometry, shape, component)
        for width in rest:
            weights = weights[..., None] * width
        if target is None:
            return jnp.asarray(weights) / volume
        # Match jnp.asarray rounding on the host before placing each slice.
        weights = weights.astype(jax.dtypes.canonicalize_dtype(weights.dtype))
        return sharding_runtime._place_array(weights, target) / volume

    terms = []
    for component in active:
        name = component.lower()
        shape = getattr(grid, component).shape
        prefix, constant = ("eps_", EPS_0) if name[0] == "e" else ("mu_", MU_0)
        material = getattr(grid, prefix + name)
        target = getattr(getattr(state, name, None), "sharding", None)
        if target is not None and len(target.device_set) < 2:
            target = None
        if target is not None and getattr(material, "shape", ()) == shape:
            material = sharding_runtime._place_array(material, target)
        terms.append((name, material, measure(shape, component, target), constant))

    cross_terms = ()
    if grid.material_grid.uses_full_permittivity:
        nodes = np.asarray(grid.material_grid.yee_tensors["eps_node"])
        weights = measure(nodes.shape[1:])
        cross_terms = tuple(
            (left, right, jnp.asarray(nodes[i]), weights)
            for left, right, i in (("Ex", "Ey", 3), ("Ex", "Ez", 4), ("Ey", "Ez", 5))
            if left in active and right in active
        )
    widths = tuple(jnp.asarray(grid.geometry.cell_widths(a)) for a in ("x", "y", "z"))
    return tuple(terms), cross_terms, volume, widths


def _field_diagnostics(state: SimulationState, plan) -> tuple[float, float, bool]:
    """Compute integrated electromagnetic energy, maximum field, and finiteness."""
    terms, cross_terms, domain_measure, widths = plan
    energy_density = jnp.asarray(0.0, dtype=jnp.float32)
    max_field = jnp.asarray(0.0, dtype=jnp.float32)
    finite = jnp.asarray(True)
    for field_name, material, measure, constant in terms:
        values = jnp.asarray(getattr(state, field_name))
        finite = finite & jnp.all(jnp.isfinite(values))
        max_field = jnp.maximum(max_field, jnp.max(jnp.abs(values), initial=0.0))
        density = jnp.asarray(material) * jnp.abs(values) ** 2
        energy_density = energy_density + 0.5 * float(constant) * jnp.sum(
            density * jnp.asarray(measure)
        )
    centered = {}
    for left, right, material, measure in cross_terms:
        for component in (left, right):
            if component not in centered:
                centered[component] = update_runtime.collocate_yee_component(
                    getattr(state, component.lower()),
                    component,
                    "Node",
                    material.shape,
                    cell_widths=widths,
                )
        product = jnp.real(centered[left] * jnp.conj(centered[right]))
        energy_density = energy_density + float(EPS_0) * jnp.sum(
            material * product * jnp.asarray(measure)
        )
    return float(energy_density) * domain_measure, float(max_field), bool(finite)


def _remaining_source_activity(
    program: CompiledProgram, total_steps: int
) -> np.ndarray:
    """Return the maximum future source amplitude relative to each term's peak."""
    total_steps = int(total_steps)
    activity = np.zeros(total_steps, dtype=np.float64)
    waveforms = {id(src.waveform): src.waveform for src in program.sources}
    for values in waveforms.values():
        amplitude = np.abs(np.asarray(values).reshape(-1))
        peak = float(amplitude.max(initial=0.0))
        if peak > 0.0:
            samples = amplitude[:total_steps].astype(np.float64) / peak
            np.maximum(activity[: samples.size], samples, out=activity[: samples.size])
            if samples.size < total_steps:
                tail = activity[samples.size :]
                np.maximum(tail, samples[-1], out=tail)
    np.maximum.accumulate(activity[::-1], out=activity[::-1])
    return activity


def _source_residual(remaining_activity: np.ndarray, current_step: int) -> float:
    """Return the largest normalized source drive at or after ``current_step``."""
    index = int(current_step)
    if index < 0:
        raise ValueError("current_step must be non-negative.")
    return float(remaining_activity[index]) if index < remaining_activity.size else 0.0


def _selected_monitors(program: CompiledProgram, policy: AutoTermination):
    available = {
        spec.name: spec
        for spec in program.monitors
        if spec.dft_enabled
        and spec.freq_count > 0
        and spec.dft_point_count > 0
        and np.any(np.asarray(spec.dft_component_mask) > 0.0)
    }
    if policy.monitor_names:
        missing = set(policy.monitor_names) - available.keys()
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(
                "Automatic termination monitors must be applicable "
                f"frequency-domain monitors: {names}."
            )
        return {name: available[name] for name in policy.monitor_names}
    return available


def _monitor_vectors(monitors, state, config) -> dict[tuple[str, str, int], np.ndarray]:
    """Return one raw DFT convergence vector per monitor, component, and frequency."""
    values = {
        (name, component, frequency): vector
        for name, spec in monitors.items()
        for component, vectors in _raw_dft_fields(spec, state, config).items()
        for frequency, vector in enumerate(vectors)
    }
    if monitors and not values:
        raise ValueError("Automatic termination monitors produced no DFT data.")
    return values


def _relative_monitor_change(
    current: dict[tuple[str, str, int], np.ndarray],
    previous: dict[tuple[str, str, int], np.ndarray] | None,
):
    """Return the largest scale-safe change among cumulative monitor values."""
    if previous is None:
        return None
    if current.keys() != previous.keys():
        raise ValueError("Automatic termination monitor values changed structure.")
    changes = []
    for key, value in current.items():
        old = previous[key]
        if value.shape != old.shape:
            raise ValueError("Automatic termination monitor values changed shape.")
        delta = float(np.linalg.norm(value - old))
        norm = max(float(np.linalg.norm(value)), float(np.linalg.norm(old)))
        tiny = np.finfo(float).tiny
        changes.append(0.0 if delta <= tiny and norm <= tiny else delta / norm)
    return max(changes, default=0.0)


def _configured_dft_weight_sum(simulation, spec) -> float:
    """Return a monitor's DFT window weight through the configured time limit."""
    interval = max(1, int(spec.dft_record_interval))
    steps = np.arange(0, int(simulation.num_steps), interval, dtype=np.float64)
    times = float(simulation.time[0]) + (steps + 1) * float(simulation.dt)
    start, end = float(spec.dft_t_start), float(spec.dft_t_end)
    times = times[(times >= start) & (times <= end)]
    if not times.size or int(spec.dft_window_code) != 1 or not np.isfinite(end):
        return float(times.size)
    tau = np.clip((times - start) / max(end - start, 1e-30), 0.0, 1.0)
    return float(np.sum(0.5 * (1.0 - np.cos(2.0 * np.pi * tau))))


def compiled_source_batches(
    source_specs: tuple[CompiledSourceSpec, ...],
    *,
    host: bool = False,
) -> SourceBatchMap:
    # Apply sources in their scheduled leapfrog phase so amplitude normalization
    # matches field time.
    groups = defaultdict(list)
    for spec in source_specs:
        groups[spec.timing, spec.component].append(spec)
    return {
        (phase, name): batch_slab_specs(tuple(groups[phase, name]), host=host)
        for phase, components in SOURCE_PHASE_COMPONENTS.items()
        for name in components
    }


def _apply_specs(
    arr: jnp.ndarray,
    abs_step: jnp.ndarray,
    specs: tuple[CompiledSourceSpec, ...],
) -> jnp.ndarray:
    # Apply irregular specs in declaration order because overlapping injections add.
    for spec in specs:
        step = jnp.clip(abs_step, 0, len(spec.waveform) - 1)
        patch = (spec.coeff * spec.waveform[step]).astype(arr.dtype)
        starts = spec.slab_starts
        if spec.is_slab and starts is not None and spec.slab_sizes is not None:
            arr = _add_source_slab(arr, starts, patch)
        else:
            arr = arr.at[spec.index].add(patch)
    return arr


def _add_source_slab(arr, starts, patch):
    # Scatter-add expresses the exact identity derivative with respect to the
    # incoming field. Slice/read/update has the same forward value but its VJP
    # unnecessarily slices, zeroes and rebuilds whole field grids each step.
    axes = tuple(range(arr.ndim))
    origin = jnp.asarray(starts)
    shape = jnp.asarray(arr.shape)
    origin = jnp.where(origin < 0, origin + shape, origin)
    origin = jnp.clip(origin, 0, shape - jnp.asarray(patch.shape))
    return jax.lax.scatter_add(
        arr,
        origin.astype(jnp.int32),
        patch,
        jax.lax.ScatterDimensionNumbers(axes, (), axes),
        indices_are_sorted=True,
        unique_indices=True,
        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _apply_batched_slabs(
    arr: jnp.ndarray,
    abs_step: jnp.ndarray,
    group: BatchedSlabGroup,
    *,
    dense_single_slab: bool,
) -> jnp.ndarray:
    # Batch equal-shaped slabs so source count does not linearly grow generated code.
    safe_idx = jnp.clip(abs_step, 0, group.waveforms.shape[1] - 1)

    def patch(i: Any) -> jnp.ndarray | np.ndarray:
        return (group.coeffs[i] * group.waveforms[i, safe_idx]).astype(arr.dtype)

    if group.n == 1 and dense_single_slab:
        extents = zip(group.starts_tuple[0], arr.shape, group.max_sizes, strict=True)
        pads = tuple((start, n - start - size) for start, n, size in extents)
        coeff = jnp.pad(group.coeffs[0], pads)
        return arr + (coeff * group.waveforms[0, safe_idx]).astype(arr.dtype)
    if group.n <= 2:
        # Static scatter-add keeps a small source plane local to its field shard.
        out = arr
        for i, starts in enumerate(distributed_sources._clamped_starts(arr, group)):
            region = tuple(
                slice(s, s + n) for s, n in zip(starts, group.max_sizes, strict=True)
            )
            out = out.at[region].add(patch(i))
        return out

    def body(i: Any, out: jnp.ndarray) -> jnp.ndarray:
        return _add_source_slab(out, group.starts[i], patch(i))

    return jax.lax.fori_loop(0, group.n, body, arr)


def apply_source_phase(
    eng: SimulationState,
    abs_step: jnp.ndarray,
    batches: SourceBatchMap,
    timing: str,
    *,
    dense_single_slab: bool,
    sharding_plan=None,
    local_single_owner: bool = False,
) -> SimulationState:
    updates = {}
    sharded = sharding_plan is not None and sharding_plan.layout.enabled
    for component in SOURCE_PHASE_COMPONENTS[timing]:
        batch, rest = batches[timing, component]
        if batch is None and not rest:
            continue
        name = component.lower()
        value = getattr(eng, name)
        dtype = value.dtype
        if batch is not None:
            if sharded and (
                local_single_owner
                or distributed_sources.requires_local_injection(
                    value, batch, sharding_plan
                )
            ):
                value = distributed_sources.apply_batched_slabs(
                    value, abs_step, batch, sharding_plan
                )
            else:
                value = _apply_batched_slabs(
                    value, abs_step, batch, dense_single_slab=dense_single_slab
                )
        updates[name] = _apply_specs(value, abs_step, rest).astype(dtype)
    return eng._replace(**updates)


ScanResult = SimulationState


@jax.custom_vjp
def _known_primal(value, known):
    """Use an already computed primal while preserving this operation's VJP."""
    return known


def _known_primal_forward(value, known):
    return known, ()


def _known_primal_backward(_residuals, cotangent):
    return cotangent, None


_known_primal.defvjp(_known_primal_forward, _known_primal_backward)


def constrain_phase(
    state,
    boundary,
    timing,
    *,
    kernel_owns_pec=False,
    known_fields=None,
    sharding_plan=None,
):
    """Restore the phase boundary before substituting any saved primal fields."""
    if kernel_owns_pec and known_fields is None:
        return state
    components = SOURCE_PHASE_COMPONENTS[timing]
    names = tuple(component.lower() for component in components)
    values = tuple(getattr(state, name) for name in names)
    if not kernel_owns_pec:
        masks = tuple(getattr(boundary.metallic, name + "_mask") for name in names)
        values = update_runtime.apply_post_source_boundaries(
            values,
            masks,
            components=components,
            periodic_axes=boundary.periodic_axes,
            periodic_phases=boundary.periodic_phases,
            material_shape=boundary.material_shape,
            logical_shapes=boundary.logical_component_shapes,
            sharding_plan=sharding_plan,
        )
    if known_fields is not None:
        values = tuple(
            _known_primal(value, getattr(known_fields, name))
            for name, value in zip(names, values, strict=True)
        )
    return state._replace(**dict(zip(names, values, strict=True)))


@overload
def forward_step(
    carry,
    *,
    ctx: update_runtime.CompiledStepContext,
    coeffs: UpdateCoefficients,
    program,
    update_kernel: update_runtime.StepUpdateKernel,
    known_fields=None,
    observation_time=None,
    return_e_increment: Literal[False] = False,
) -> SimulationState: ...


@overload
def forward_step(
    carry,
    *,
    ctx: update_runtime.CompiledStepContext,
    coeffs: UpdateCoefficients,
    program,
    update_kernel: update_runtime.StepUpdateKernel,
    known_fields=None,
    observation_time=None,
    return_e_increment: Literal[True],
) -> tuple[SimulationState, tuple]: ...


def forward_step(
    carry,
    *,
    ctx: update_runtime.CompiledStepContext,
    coeffs: UpdateCoefficients,
    program,
    update_kernel: update_runtime.StepUpdateKernel,
    known_fields=None,
    observation_time=None,
    return_e_increment: bool = False,
):
    """Advance one compiled timestep."""
    from . import dispersion as media

    cfg = ctx.config

    def inject(state, timing):
        return apply_source_phase(
            state,
            state.current_step,
            ctx.source_batches,
            timing,
            dense_single_slab=cfg.source_single_slab_dense,
            sharding_plan=program.sharding,
            local_single_owner=cfg.backend == "cuda_streamed",
        )

    # Pre-E sources precede the magnetic half-step on the leapfrog grid.
    state = inject(carry, "pre_e")
    if ctx.boundary.periodic_axes:
        state = constrain_phase(
            state, ctx.boundary, "pre_e", sharding_plan=ctx.sharding_plan
        )
    dispersion = program.dispersion
    anisotropic = getattr(dispersion, "anisotropic", None)
    if anisotropic is not None:
        from beamz.simulation import anisotropic as tensor

        native_tensor = cfg.backend == "cuda_streamed" and not cfg.sharding.enabled
        old_h_boxes = tensor.snapshot_magnetic(state, anisotropic)
    state = update_kernel.update_h(state, ctx, coeffs)
    if anisotropic is not None:
        # Map the vacuum increment through mu^-1 before H sources inject.
        state = media.update_anisotropic_magnetic(
            old_h_boxes, state, dispersion, native_tensor
        )

    # 2. H-phase sources may overwrite constrained cells, so reapply the compiled masks
    # before E consumes the half-step magnetic fields.
    state = inject(state, "h")
    kernel_owns_pec = (
        cfg.backend in {"cuda_streamed", "cuda_mstep"}
        and not cfg.sharding.enabled
        and not program.sources
    )
    if (
        update_kernel.kind in {"cuda_streamed_sharded", "jax_local_cpml"}
        and ctx.boundary.cpml.enabled
        and not ctx.boundary.periodic_axes
        and not coeffs.e_inverse_offdiagonal.size
    ):
        # These kernels already constrain their output. Interior source patches
        # cannot undo that, so avoid six redundant full-volume mask passes.
        kernel_owns_pec = distributed_sources.sources_are_interior(
            state, ctx.source_batches, program.sharding
        )

    finish = partial(
        constrain_phase,
        boundary=ctx.boundary,
        kernel_owns_pec=kernel_owns_pec,
        sharding_plan=ctx.sharding_plan,
        known_fields=known_fields,
    )
    state = finish(state, timing="h")

    # 3. Advance E, inject its sources, and restore its masks before observation.
    old_e_state = state
    if anisotropic is not None:
        old_e_boxes = tensor.snapshot_electric(state, anisotropic)
    state = update_kernel.update_e(state, ctx, coeffs)
    if anisotropic is not None:
        # Map the vacuum increment through the full static tensors before E
        # sources inject, mirroring the permeability mapping above.
        state = tensor.update_static_electric(
            old_e_boxes, state, anisotropic, native_tensor
        )
    # Periodic projections mix the two seam faces. The increment form of the
    # time adjoint uses the material update before sources and projection.
    increment = None
    if return_e_increment:
        increment = tuple(
            getattr(state, name) - getattr(old_e_state, name)
            for name in ("ex", "ey", "ez")
        )
    state = inject(state, "e")
    if dispersion is not None:
        state = media.update_dispersion(old_e_state, state, dispersion)
    if anisotropic is not None:
        state = media.update_anisotropic_electric(
            old_e_boxes, state, dispersion, native_tensor
        )
    state = finish(state, timing="e")

    # 4. Observe only fully constrained end-of-step fields, then advance both clocks.
    # Derive the default from the absolute source index, retaining explicit
    # observation times for streamed schedules.
    next_step = state.current_step + jnp.array(1, dtype=jnp.int32)
    t_phys = observation_time
    if t_phys is None:
        t_phys = (
            jnp.asarray(cfg.t0, jnp.float32)
            + next_step.astype(jnp.float32) * ctx.dt_scalar
        )
    state = monitor_runtime.update_monitors(
        program, state, state.current_step, t_phys, ctx.dt_scalar, *state[:6]
    )
    if cfg.backend == "jax" and cfg.is_3d and not cfg.sharding.enabled:
        # Keep a common field layout across scan iterations. Recent JAX can
        # otherwise choose conflicting stencil/monitor layouts and insert copies.
        # JAX < 0.7 names the device-local type DeviceLocalLayout; its Layout
        # pairs a device-local layout with sharding instead.
        try:
            from jax.experimental import layout
            from jax.experimental.layout import with_layout_constraint
        except ImportError:
            pass
        else:
            layout_type = getattr(layout, "DeviceLocalLayout", layout.Layout)
            constraint = layout_type((0, 1, 2))
            fields = (with_layout_constraint(v, constraint) for v in state[:6])
            state = state._replace(
                **dict(zip(SimulationState._fields[:6], fields, strict=True))
            )
    state = state._replace(t=t_phys, current_step=next_step)
    return state if increment is None else (state, increment)


class _BoundedCompileScan:
    """Apply compiler options only when this scan owns the compilation.

    JAX rejects per-jit options inside jit/grad/vmap. Under a transformation,
    trace the scan body normally and let the enclosing executable own its policy.
    """

    def __init__(self, body, compiled):
        self.body = body
        self.compiled = compiled

    def __call__(self, *arguments):
        if any(isinstance(value, Tracer) for value in jax.tree.leaves(arguments)):
            return self.body(*arguments)
        return self.compiled(*arguments)

    def __getattr__(self, name):
        return getattr(self.compiled, name)


def scan_compiler_options(program) -> dict:
    """Per-executable XLA options for a compiled scan."""
    # Empirical fusion autotuning allocates full-sized trial inputs/outputs during
    # compilation, outside executable.memory_analysis(). Use default emitters for
    # both FDTD backends so an otherwise fitting run can compile near capacity.
    options: dict[str, int | str] = {"xla_gpu_autotune_level": 0}
    if program.dispersion is not None and program.dispersion.anisotropic is not None:
        # XLA (jax 0.9) segfaults on the host executing CUDA graphs of some
        # tensor-media scans, depending on region sizes and on both backends.
        # Plain kernel launches cost about 10% on JAX and nothing measurable on
        # the per-step CUDA path.
        options["xla_gpu_enable_command_buffer"] = ""
    return options


def build_step_context(
    program,
    *,
    donate_state: bool = False,
    low_memory: bool | str = "",
    host_sources: bool = False,
):
    """Bind the shared source, boundary, and memory plan for one timestep."""
    return _step_context(
        program,
        program.config,
        donate_state=donate_state,
        low_memory=low_memory,
        host_sources=host_sources,
    )


def _step_context(
    program: CompiledProgram,
    cfg: RunConfig,
    *,
    donate_state: bool = False,
    low_memory: bool | str = "",
    differentiable: bool = False,
    host_sources: bool = False,
) -> update_runtime.CompiledStepContext:
    # Single-device AD binds dynamic sources and uses the logical boundary and
    # storage layout. Sharded AD retains the distributed capacity and mask plan.
    logical = differentiable and not program.sharding.layout.enabled
    boundary = program.boundary
    if not logical and (cfg.backend == "jax" or cfg.sharding.enabled):
        boundary = compact_boundary_masks(boundary)
    if isinstance(low_memory, str):
        low_memory = not logical and cuda_capacity_schedule(
            program, donate_state=donate_state
        )
    return update_runtime.CompiledStepContext(
        config=cfg,
        boundary=boundary,
        source_batches=None
        if differentiable
        else compiled_source_batches(program.sources, host=host_sources),
        metrics=program.metrics,
        resolution=float(cfg.resolution),
        dt=float(cfg.dt),
        dt_scalar=jax.device_put(np.float32(cfg.dt)),
        is_3d=cfg.is_3d,
        differentiable=differentiable,
        sharding_plan=None if logical else program.sharding,
        low_memory=low_memory,
    )


def _scan_layout(
    state: SimulationState,
    program: CompiledProgram,
    *,
    cpml: bool,
    dft: bool,
    assemble: bool = False,
) -> SimulationState:
    """Convert the two independent recorder and absorber banks at scan boundaries."""
    if cpml:
        from beamz.simulation.distributed import scan_local_cpml

        state = scan_local_cpml(state, program, assemble=assemble)
    if dft:
        from beamz.simulation.distributed_monitors import scan_local_dft

        state = scan_local_dft(state, program, assemble=assemble)
    return state


def _scan_steps(
    step: Callable, state: SimulationState, cfg, interval: int | None
) -> SimulationState:
    """Run a timestep transition, rematerializing both loop levels for reverse AD."""
    n = cfg.num_steps
    if interval is None:
        if cfg.loop_kind == "scan":
            return jax.lax.scan(step, state, jnp.arange(n, dtype=jnp.int32))[0]
        return jax.lax.fori_loop(0, n, lambda i, s: step(s, i)[0], state)
    remat = jax.checkpoint(step)

    def chunk(carry, count, start):
        indices = start + jnp.arange(count, dtype=jnp.int32)
        return jax.lax.scan(remat, carry, indices)[0]

    return _bounded_steps(
        state, n, interval, jax.checkpoint(chunk, static_argnums=(1,))
    )


def _scan_schedule(program, context, donate_state):
    """Bind graph dispatch and storage rotation once, outside the traced loop."""
    cfg = context.config
    batches = context.source_batches.values()
    native = (
        cfg.backend != "jax"
        and not cfg.sharding.enabled
        and getattr(program.dispersion, "anisotropic", None) is None
        and all(not rest for _, rest in batches)
        and (
            not program.monitors
            or (
                not jax.config.read("jax_enable_x64")
                and all(map(vector_dft_only, program.monitors))
            )
        )
    )
    monitors = None
    if native and program.monitors:
        from beamz.simulation.cuda import pack_dft_monitors

        monitors = pack_dft_monitors(program.monitors)
    groups = tuple(group for group, _ in batches) if native else ()
    from beamz.simulation.cuda.mstep.schedule import choose_execution_schedule

    plan, decision = choose_execution_schedule(
        program,
        groups,
        monitors,
        native_supported=native,
        donate_state=donate_state,
        low_memory=context.low_memory,
    )
    if decision.get("capacity_schedule") and not context.low_memory:
        context = replace(context, low_memory=True)
    axes = cfg.cuda_storage_axes
    rotate = axes != (0, 1, 2)
    rotate_graph = rotate and not cfg.sharding.enabled and not context.low_memory
    if rotate_graph and not (
        native and cfg.is_3d and cfg.metric_kind == "isotropic_uniform"
    ):
        raise ValueError(
            "CUDA storage-axis permutations require a 3D uniform-grid "
            "native graph with supported slab sources and DFT monitors"
        )
    if not native:
        return context, None, plan, decision

    from .cuda import run_program_steps, run_source_group_steps, run_steps
    from .cuda.mstep import run_mstep
    from .cuda.runtime import run_native_steps
    from .cuda.storage import wrap_native_calls, wrap_program_call

    if plan is not None:

        def temporal(state, ctx, coeffs, sources, dft, steps, **clock):
            return run_mstep(state, ctx, coeffs, sources, dft, plan, steps, **clock)

        advance_cuda = wrap_program_call(temporal, axes) if rotate else temporal
    else:
        calls = None
        if rotate_graph:
            calls = wrap_native_calls(
                run_steps, run_program_steps, run_source_group_steps, axes
            )
        advance_cuda = partial(run_native_steps, native_calls=calls)

    def run(state, coeffs, origin, offset, buffers):
        options = {} if plan is None else {"plan_buffers": buffers}

        def advance(current, count, start):
            step = offset + start
            current = current._replace(
                t=origin + context.dt_scalar * step.astype(jnp.float32)
            )
            out = advance_cuda(
                current,
                context,
                coeffs,
                groups,
                monitors,
                count,
                observation_origin=origin,
                observation_step_offset=step,
                **options,
            )
            return out._replace(
                t=origin + context.dt_scalar * (step + count).astype(jnp.float32),
                current_step=state.current_step + start + count,
            )

        return _bounded_steps(state, cfg.num_steps, CUDA_GRAPH_MAX_STEPS, advance)

    return context, run, plan, decision


def _bounded_steps(state, steps, stride, advance):
    """Trace one full block and, only when needed, an unpadded tail."""
    if steps <= stride:
        return advance(state, steps, jnp.int32(0))
    count, tail = divmod(steps, stride)

    def block(index, carry):
        return advance(carry, stride, jnp.int32(index * stride))

    state = jax.lax.fori_loop(0, count, block, state)
    return advance(state, tail, jnp.int32(count * stride)) if tail else state


def _runtime_program(program, poles, anisotropic):
    """Bind traced coefficients without replacing static support descriptions."""
    if poles is None and anisotropic is None:
        return program
    dispersion = program.dispersion
    if poles is not None:
        pairs = zip(dispersion.coefficients, poles, strict=True)
        coefficients = tuple((record[0], *values) for record, values in pairs)
        dispersion = replace(dispersion, coefficients=coefficients)
    if anisotropic is not None:
        dispersion = replace(dispersion, anisotropic=anisotropic)
    return replace(program, dispersion=dispersion)


def _material_scales(context, coeffs):
    """Precompute the source scales used by the JAX CPML update."""
    cfg = context.config
    # The local halo kernel consumes precomputed scales on every mesh.
    if (
        cfg.backend == "jax"
        and cfg.is_3d
        and context.boundary.cpml.enabled
        and (cfg.sharding.enabled or cfg.metric_kind == "isotropic_uniform")
        and not coeffs.e_inverse_offdiagonal.size
    ):
        from .material_blocks import MaterialBlocks, material_values

        dt_mu, dt_eps = context.dt_scalar / MU_0, context.dt_scalar / EPS_0
        scales = {}
        for axis in "xyz":
            if not getattr(coeffs, f"h_source_{axis}").size:
                loss = getattr(coeffs, f"h_sigma_m_{axis}")
                scales[f"h_source_{axis}"] = dt_mu / (1 + 0.5 * dt_mu * loss)
            sigma = getattr(coeffs, f"e_conductivity_{axis}")
            epsilon = getattr(coeffs, f"e_permittivity_{axis}")
            compact = isinstance(epsilon, MaterialBlocks) and sigma.ndim == 0
            values = epsilon.values if compact else material_values(epsilon)
            scale = dt_eps / (values + 0.5 * dt_eps * sigma)
            scales[f"e_source_{axis}"] = (
                replace(epsilon, values=scale) if compact else scale
            )
        coeffs = coeffs._replace(**scales)

    return coeffs


def _observation_clock(state, context):
    """Keep absolute grid time across chunks unless a state overrides the origin."""
    origin = jnp.float32(context.config.t0)
    grid_time = origin + context.dt_scalar * state.current_step.astype(jnp.float32)
    precision = jnp.finfo(jnp.float32)
    tolerance = precision.eps * jnp.maximum(jnp.abs(grid_time), precision.tiny)
    on_grid = jnp.abs(state.t - grid_time) <= tolerance
    return jnp.where(on_grid, origin, state.t), jnp.where(
        on_grid, state.current_step, 0
    )


def _step_kernel(program, context, *, differentiable=False):
    from beamz.simulation import jax_sharding

    if jax_sharding.supported(program, differentiable=differentiable):
        return jax_sharding.select_kernel(), True
    return update_runtime.select_update_kernel(context), False


def build_scan(program, *, donate_state: bool = False, checkpoint_interval=None) -> Any:
    """Build the compiled scan, optionally rematerializing chunks for reverse AD.

    Checkpointed JAX execution uses the ordinary timestep, source, boundary,
    dispersion, and absolute observation-clock transition.
    """
    hybrid = program.config.backend == "metal"
    if hybrid:
        from .metal.hybrid import requires_hybrid

        if not requires_hybrid(program) or checkpoint_interval is not None:
            raise ValueError(
                "Metal programs use native execution and cannot build a JAX scan"
            )
        metal_config = program.config
        program = replace(program, config=replace(metal_config, backend="jax"))
    if checkpoint_interval is not None:
        if (
            isinstance(checkpoint_interval, bool)
            or int(checkpoint_interval) != checkpoint_interval
            or checkpoint_interval < 1
        ):
            raise ValueError("checkpoint_interval must be a positive integer.")
        if program.config.backend != "jax":
            raise ValueError("Checkpointed differentiation requires backend='jax'.")
        checkpoint_interval = int(checkpoint_interval)

    cfg = program.config
    context = build_step_context(program, donate_state=donate_state)
    from beamz.simulation import distributed_monitors

    update_kernel, sharded = _step_kernel(program, context)
    if hybrid:
        update_kernel = update_runtime.select_update_kernel(
            replace(context, config=metal_config)
        )
    layout = partial(
        _scan_layout,
        program=program,
        dft=distributed_monitors.supported(program),
        cpml=sharded
        or (cfg.backend == "cuda_streamed" and program.sharding.layout.enabled),
    )
    context, native, mstep_plan, schedule_decision = _scan_schedule(
        program, context, donate_state
    )

    def run_scan(
        state: SimulationState,
        coeffs: UpdateCoefficients,
        dispersion_coefficients=None,
        mstep_buffers=None,
        anisotropic_plan=None,
    ):
        origin, offset = _observation_clock(state, context)
        state = layout(state)
        if native is not None:
            return layout(
                native(state, coeffs, origin, offset, mstep_buffers), assemble=True
            )
        runtime = _runtime_program(program, dispersion_coefficients, anisotropic_plan)
        coeffs = _material_scales(context, coeffs)

        def step(carry, step_index):
            time = origin + context.dt_scalar * (offset + step_index + 1).astype(
                jnp.float32
            )
            return forward_step(
                carry,
                ctx=context,
                coeffs=coeffs,
                program=runtime,
                update_kernel=update_kernel,
                observation_time=time,
            ), None

        return layout(_scan_steps(step, state, cfg, checkpoint_interval), assemble=True)

    # Donation transfers ownership. Older JAX versions lack per-executable
    # options and must not change process-wide flags to emulate them.
    options = {}
    if "compiler_options" in inspect.signature(jax.jit).parameters:
        options["compiler_options"] = scan_compiler_options(program)
    scan: Any = jax.jit(
        run_scan, donate_argnums=(0,) if donate_state else (), **options
    )
    if options:
        scan = _BoundedCompileScan(run_scan, scan)
    if mstep_plan is not None:
        from beamz.simulation.cuda.mstep import bind_plan_buffers

        scan = bind_plan_buffers(scan, mstep_plan)
    scan.cuda_schedule_decision = schedule_decision
    return scan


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
    executables: dict[bool, Any] = field(default_factory=dict)

    def scan(self, donate_state: bool) -> Any:
        return self.compiled_scan_donating if donate_state else self.compiled_scan


@lru_cache(maxsize=8)
def execution_cache(program: CompiledProgram) -> _ExecutionCache:
    """CompiledProgram has identity equality; both ownership variants share its LRU entry."""
    return _ExecutionCache()


def clear_execution_cache() -> None:
    from beamz.simulation.cuda.engine._runtime import _clear

    from .metal.driver import compile_pipeline

    _clear()
    execution_cache.cache_clear()
    compile_pipeline.cache_clear()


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
    from . import dispersion as media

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
    if program.config.backend == "metal":
        from .metal import make_stepper

        stepper = make_stepper(program, state)
        stepper._advance(program.config.num_steps, snapshot=False)
        return stepper.collect()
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
    scan = cache.executables.get(donate_state)
    if scan is None:
        scan = cache.scan(donate_state) or build_program_scan(
            program, donate_state=donate_state
        )
        if eager:
            scan = cache.executables[donate_state] = scan.lower(*arguments).compile()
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
    """Detach packed monitor rows into the user-visible named mapping."""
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
    steps,
    runtime_s,
    completed_steps,
    store_full_materials,
    termination=None,
    effective_gcups=False,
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
        unit = "Effective GCUPS" if effective_gcups else "GCUPS"
        print(f"{unit}: {stats.gcups:.3f}")
    return results if termination is None else replace(results, termination=termination)


_PROGRESS_CHUNK_COUNT = 20


def _chunk_lengths(
    total_steps: int, progress=True, callback=None, *, alignment: int = 1
) -> tuple[int, ...]:
    """Run once unless observers need updates; never split schedule blocks."""
    if not progress and callback is None:
        return (total_steps,)
    blocks = _PROGRESS_CHUNK_COUNT * alignment
    stride = max(1, (total_steps + blocks - 1) // blocks) * alignment
    return tuple(_segments(total_steps, stride))


def _segments(steps, stride):
    for offset in range(0, steps, stride):
        yield min(stride, steps - offset)


@contextmanager
def _compiling(enabled):
    if enabled:
        _print_inline_status("Compiling simulation...")
    try:
        yield
    finally:
        if enabled:
            _finish_inline_progress()


def _run_chunks(
    stepper,
    lengths,
    *,
    initial_step=0,
    progress=False,
    progress_callback=None,
    wall_start=None,
    snapshot=True,
):
    """Advance whole schedule blocks; callbacks only need clocks, not snapshots."""
    if wall_start is None:
        wall_start = perf_counter() if progress_callback is not None else 0.0
    if isinstance(lengths, _AdaptiveSchedule):
        adaptive = lengths
        if adaptive.native is not None:
            initial_step = int(stepper.initial.current_step)
        snapshot = not adaptive.device_checks
        total = adaptive.total - initial_step
        lengths = adaptive.segments(stepper, total, wall_start)
    else:
        adaptive = None
        total = sum(lengths)
    completed, elapsed, state = 0, 0.0, None
    if progress:
        _print_inline_progress(0, total, label="Running simulation")
    try:
        for length in lengths:
            completed += length
            observe = adaptive is not None or completed == total
            state, duration = stepper._advance(length, snapshot=snapshot and observe)
            elapsed += duration
            if progress:
                _print_inline_progress(completed, total, label="Running simulation")
            if adaptive is not None:
                if adaptive.device_checks:
                    state = stepper._clock_state()
                adaptive.update(state, stepper.program)
            if progress_callback is not None:
                clock = stepper._clock_state() if state is None else state
                progress_callback(
                    RunProgress(
                        int(clock.current_step),
                        initial_step + total,
                        float(clock.t),
                        perf_counter() - wall_start,
                        **({} if adaptive is None else adaptive.measurements),
                    )
                )
    finally:
        if progress:
            _finish_inline_progress()
    return state, elapsed


def _prefer_metal(simulation, steps, sharding):
    # Automatic dispatch is limited to the native FP32 path on Apple Silicon.
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or sharding is not None
        or steps < 64
        or os.getenv("BEAMZ_METAL_AUTO") == "0"
        or jax.config.read("jax_enable_x64")
        or jax.default_backend() != "cpu"
        or simulation.grid.shape[2] == 1
        or np.prod(simulation.grid.shape) < 175_000
    ):
        return False
    from .metal.driver import driver
    from .metal.hybrid import requires_hybrid

    try:
        if not driver().bz_working_set():
            return False
        program = simulation.compile(backend="metal", num_steps=steps)
        return not requires_hybrid(program) and all(
            m.dft_packed_components is None for m in program.monitors
        )
    except (OSError, RuntimeError, ValueError):
        return False


@overload
def execute_simulation(
    simulation: Any, mode: Literal["step"], **kwargs: Any
) -> SimulationState: ...


@overload
def execute_simulation(
    simulation: Any, mode: Literal["advance"], **kwargs: Any
) -> SimulationRun: ...


@overload
def execute_simulation(
    simulation: Any, mode: Literal["run"], **kwargs: Any
) -> SimulationResults: ...


def execute_simulation(
    simulation: Any,
    mode: Literal["step", "advance", "run"],
    *,
    state: SimulationState | None = None,
    num_steps: int | None = None,
    donate_state: bool = False,
    sharding: Any = None,
    termination: AutoTermination | None = None,
    expected_runs: int = 1,
    **options: Any,
) -> SimulationState | SimulationRun | SimulationResults | None:
    """Dispatch once, keeping full runs distinct from checkpoint-producing segments."""
    from beamz.simulation.backend import normalize_execution_request
    from beamz.simulation.cuda.engine._runtime import _clear, _dispatch

    wall_start = (
        perf_counter()
        if termination is not None or options.get("progress_callback") is not None
        else None
    )
    initial = 0 if state is None else int(state.current_step)
    if mode == "step" and initial >= simulation.num_steps:
        return state
    contract = _StateContract(
        simulation.num_steps,
        initial,
        simulation.num_steps - initial if num_steps is None else int(num_steps),
        "private" if state is None else "donated" if donate_state else "preserved",
    )
    options["backend"], options["schedule"], expected_runs = (
        normalize_execution_request(
            options["backend"], options["schedule"], expected_runs
        )
    )
    if (
        options["backend"] == "auto"
        and options["schedule"] == "auto"
        and _prefer_metal(simulation, contract.steps, sharding)
    ):
        options["backend"] = "metal"
    if options["backend"] != "metal":
        result, plan = _dispatch(
            simulation,
            **options,
            sharding=sharding,
            segment=None if mode == "run" else contract,
            state=state,
            termination=termination,
            state_only=mode == "step",
            wall_start=wall_start,
        )
        if result is not None:
            return result
        assert plan is not None
        if plan.binding == "jax" and options["schedule"] == "auto":
            options["backend"] = "jax"
        options["dispatch_reason"] = plan.reason
    _clear(simulation)
    options.update(sharding=sharding, expected_runs=expected_runs)
    if termination is not None:
        return run_until_terminated(
            simulation, termination, _wall_start=wall_start, **options
        )
    return _advance_interop(
        simulation,
        contract=contract,
        state=state,
        donate_state=mode == "run" or bool(donate_state),
        mode=mode,
        wall_start=wall_start,
        **options,
    )


def _advance_interop(
    simulation: Any,
    *,
    contract: _StateContract,
    state: SimulationState | None = None,
    progress: bool = False,
    store_full_materials: bool = False,
    sharding: Any = None,
    donate_state: bool = False,
    backend: str = "auto",
    schedule: str | None = None,
    expected_runs: int = 1,
    performance: bool = True,
    dispatch_reason: str = "",
    progress_callback: Callable[[RunProgress], None] | None = None,
    wall_start: float | None = None,
    mode: Literal["step", "advance", "run"] = "advance",
) -> SimulationState | SimulationRun | SimulationResults | None:
    """Run one fixed segment, with progress and collection shared by all steppers."""
    lengths = _chunk_lengths(contract.steps, progress, progress_callback)
    metal = backend == "metal"
    # Metal retains one session across progress boundaries. JAX and CUDA
    # FFI compile one scan for each distinct chunk length.
    horizons = (contract.steps,) if metal else lengths
    with _compiling(progress and not metal):
        programs = {
            length: simulation.compile(
                num_steps=length,
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs * uses,
                progress=False,
            )
            for length, uses in Counter(horizons).items()
        }
        remaining = contract.total_steps - contract.initial_step
        if mode == "step":
            program = programs[1]
            state = runtime_inputs(program, state, monitor_steps=remaining)
            return sharding_runtime.crop_state(
                program, step_program(program, state, donate_state=donate_state)
            )
        collect = None
        if metal:
            from .metal import make_stepper

            program = programs[contract.steps]
            inputs = runtime_inputs(program, state, monitor_steps=remaining)
            stepper = make_stepper(program, inputs)
            collect = partial(stepper.collect, fields=mode != "run")
        else:
            stepper = _ProgramStepper(
                programs,
                state,
                monitor_steps=remaining,
                donate_state=donate_state,
                timed=performance,
                precompile=progress or progress_callback is not None,
            )
    return _run_schedule(
        simulation,
        stepper,
        lengths,
        contract=contract,
        checkpoint=mode == "advance",
        collect=collect,
        dispatch_reason=dispatch_reason,
        progress=progress,
        progress_callback=progress_callback,
        wall_start=wall_start,
        performance=performance,
        store_full_materials=store_full_materials,
    )


class _AdaptiveSchedule:
    """Plan chunks lazily, preserving the last valid residuals on failure."""

    def __init__(self, policy, total, compile_segment, native, progress):
        self.stride = min(policy.chunk_steps, total)
        self.total = total
        self.compile = compile_segment
        self.program = program = (
            native.program
            if native is not None
            else compile_segment(num_steps=self.stride, progress=progress)
        )
        if program.grid.material_grid.dispersion:
            raise ValueError(
                "Automatic energy termination does not yet include dispersive material energy. Use a fixed run_time and check spectral convergence with advance()."
            )
        self.policy = policy
        self.monitors = _selected_monitors(program, policy)
        self.tolerance = policy.monitor_change if self.monitors else None
        if not policy.field_decay and self.tolerance is None:
            raise ValueError(
                "Automatic termination has no applicable field or monitor criterion."
            )
        self.native = native
        self.device_checks = False
        if native is not None and hasattr(native, "_configure_monitor_checks"):
            native._monitor_check_bytes = native._configure_monitor_checks(
                tuple(self.monitors)
            )
            self.device_checks = native._monitor_check_bytes >= 0
        self.activity = _remaining_source_activity(program, total)
        self.terms = self.previous_monitor = None
        self.peak = self.maximum = self.energy = 0.0
        self.successes = self.growth = 0
        self.field_decay = self.change = None
        self.source_decay = _source_residual(self.activity, 0)
        self.reason = "time_limit"

    def segments(self, stepper, steps, wall_start):
        limit = self.policy.max_wall_time
        for index, length in enumerate(_segments(steps, self.stride)):
            if self.reason != "time_limit":
                break
            if index and limit is not None and perf_counter() - wall_start >= limit:
                self.reason = "wall_time_limit"
                break
            if self.native is None and length != self.stride:
                stepper.programs[length] = self.compile(
                    num_steps=length, progress=False
                )
            yield length

    def _monitor_check(self, state, config):
        if self.native is not None and self.device_checks:
            return self.native._monitor_check()
        current = _monitor_vectors(self.monitors, state, config)
        finite = all(np.isfinite(value).all() for value in current.values())
        change = _relative_monitor_change(current, self.previous_monitor)
        if self.tolerance is not None:
            self.previous_monitor = current
        return change, finite

    def update(self, state, program):
        previous = self.energy
        if self.native is None or program.config.backend == "metal":
            if self.terms is None:
                self.terms = _energy_terms(program, state)
            diagnostics = _field_diagnostics(state, self.terms)
        else:
            diagnostics = self.native._field_diagnostics()
        self.energy, self.maximum, fields_finite = diagnostics
        change, monitors_finite = self._monitor_check(state, program.config)
        if not fields_finite or not np.isfinite(self.energy) or not monitors_finite:
            self.reason = "nonfinite"
            return

        step, policy, tiny = int(state.current_step), self.policy, np.finfo(float).tiny
        self.peak = max(self.peak, self.energy)
        self.field_decay = self.energy / self.peak if self.peak > tiny else 0.0
        self.source_decay = _source_residual(self.activity, step)
        self.change = change if self.tolerance is not None else None
        source_off = self.source_decay <= policy.source_decay
        growing = previous > tiny and self.energy > policy.growth_factor * previous
        self.growth = self.growth + 1 if source_off and growing else 0
        if self.growth >= policy.growth_checks:
            self.reason = "diverged"
            return
        stable = (
            source_off
            and step >= policy.min_steps
            and (not policy.field_decay or self.field_decay <= policy.field_decay)
            and (
                self.tolerance is None
                or (change is not None and change <= self.tolerance)
            )
        )
        self.successes = self.successes + 1 if stable else 0
        if self.successes >= policy.consecutive_checks:
            self.reason = "converged"

    @property
    def measurements(self) -> dict[str, Any]:
        return dict(
            field_decay=self.field_decay,
            monitor_change=self.change,
            source_decay=self.source_decay,
            energy=self.energy,
            consecutive_checks=self.successes,
        )

    def finalize(self, simulation, state):
        if state is None or not int(state.current_step):
            raise RuntimeError("Automatic termination executed no simulation steps.")
        recorded = any(spec.recorder_index >= 0 for spec in self.program.monitors)
        if self.native is not None and (self.device_checks or recorded):
            state = self.native._final_observations()
        report = RunTermination(
            reason=self.reason,
            steps=int(state.current_step),
            time=float(state.t),
            converged=self.reason == "converged",
            peak_energy=self.peak,
            max_field=self.maximum,
            **self.measurements,
        )
        if report.converged and state.dft_weight_sum.size:
            weights = np.array(state.dft_weight_sum, dtype=np.float64, copy=True)
            for spec in self.program.monitors:
                if spec.dft_enabled and spec.freq_count > 0:
                    weights[spec.dft_weight_slice] = _configured_dft_weight_sum(
                        simulation, spec
                    )
            state = state._replace(dft_weight_sum=weights)
        return state, report


def _run_schedule(
    simulation,
    stepper,
    lengths,
    *,
    contract=None,
    checkpoint=False,
    collect=None,
    state_only=False,
    dispatch_reason="",
    store_full_materials=False,
    performance=True,
    **progress_options,
):
    """Advance, collect once after callbacks, then detach results for every backend."""
    state, elapsed = _run_chunks(
        stepper,
        lengths,
        initial_step=0 if contract is None else contract.initial_step,
        snapshot=collect is None,
        **progress_options,
    )
    if collect is not None:
        state = collect()
    if state_only:
        return state
    program = stepper.program
    if isinstance(lengths, _AdaptiveSchedule):
        state, termination = lengths.finalize(simulation, state)
        steps = termination.steps
        completed = steps if termination.reason == "wall_time_limit" else None
    else:
        steps, termination = sum(lengths), None
        completed = stepper._completed if contract is None else contract._stop
    options = {}
    if isinstance(stepper, _ProgramStepper):
        del stepper.state, stepper.inputs
    else:
        options = stepper._recording_result_options(checkpoint=checkpoint)
    results = _run_results(
        simulation,
        program,
        state,
        steps=steps,
        runtime_s=elapsed if performance else None,
        effective_gcups=getattr(stepper, "_rolling_source_support", False),
        completed_steps=completed,
        store_full_materials=store_full_materials,
        termination=termination,
        **options,
    )
    if isinstance(stepper, _ProgramStepper):
        plan = _execution_report(
            program,
            donate_state=stepper.donate_state,
            reason=dispatch_reason,
            contract=contract,
        )
        object.__setattr__(results, "_cuda_plan", plan)
    elif hasattr(stepper, "_execution_report"):
        # Native CUDA attaches its own report after the schedule returns.
        object.__setattr__(
            results, "_cuda_plan", MappingProxyType(stepper._execution_report())
        )
    if not checkpoint:
        return results
    assert state is not None
    return SimulationRun(results=results, state=state)


def run_until_terminated(
    simulation,
    policy: AutoTermination,
    *,
    progress: bool,
    store_full_materials: bool,
    sharding,
    backend: str,
    performance: bool,
    schedule: str | None = None,
    expected_runs: int = 1,
    progress_callback: Callable[[RunProgress], None] | None = None,
    _native=None,
    dispatch_reason="",
    _wall_start: float | None = None,
) -> SimulationResults:
    """Run reusable chunks until convergence, failure, or the configured time limit."""
    if not isinstance(policy, AutoTermination):
        raise TypeError("termination must be an AutoTermination instance or None.")
    wall_start = perf_counter() if _wall_start is None else _wall_start
    total = int(simulation.num_steps)
    compile_segment = partial(
        simulation.compile,
        sharding=sharding,
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
    )
    if backend == "metal":
        from .metal import make_stepper

        program = compile_segment(num_steps=total, progress=progress)
        _native = make_stepper(
            program, runtime_inputs(program, None, monitor_steps=total)
        )
    checks = _AdaptiveSchedule(policy, total, compile_segment, _native, progress)
    first, stepper = checks.program, _native
    if stepper is None:
        initial = SimulationState.initial(first.grid, t=float(simulation.time[0]))
        compiling = progress and not program_is_compiled(first, donate_state=True)
        with _compiling(compiling):
            stepper = _ProgramStepper(
                {checks.stride: first},
                initial,
                monitor_steps=total,
                donate_state=True,
                timed=performance,
                precompile=compiling,
            )
    result = _run_schedule(
        simulation,
        stepper,
        checks,
        dispatch_reason=dispatch_reason,
        progress=progress,
        progress_callback=progress_callback,
        wall_start=wall_start,
        performance=performance,
        store_full_materials=store_full_materials,
    )
    assert isinstance(result, SimulationResults)
    return result


_init_persistent_cache()
