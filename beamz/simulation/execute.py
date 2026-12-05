"""Scan execution, caching, continuation, and runtime placement."""

from __future__ import annotations

import inspect
import os
import pathlib
import platform
import sys
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from time import perf_counter
from types import MappingProxyType
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz._helpers import (
    _finish_inline_progress,
    _print_inline_progress,
    _print_inline_status,
)
from beamz.const import EPS_0, MU_0
from beamz.devices.sources.compiler import (
    BatchedSlabGroup,
    CompiledSourceSpec,
    batch_slab_specs,
)
from beamz.simulation.boundary_masks import compact_boundary_masks
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    SimulationState,
    UpdateCoefficients,
    _copy_initial_field,
)
from beamz.simulation.preparation_trace import trace_preparation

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
)

SOURCE_PHASE_COMPONENTS = {
    "pre_e": ("Ex", "Ey", "Ez"),
    "h": ("Hx", "Hy", "Hz"),
    "e": ("Ex", "Ey", "Ez"),
}

# Partition sources by leapfrog phase: magnetic and electric injections must sit next to
# the update whose temporal staggering was used when their amplitudes were normalized.
SourceBatchMap = dict[
    tuple[str, str],
    tuple[BatchedSlabGroup | None, tuple[CompiledSourceSpec, ...]],
]

# Native CUDA calls capture one graph node sequence per step. Keep captures small
# enough to instantiate predictably, then replay the same executable from an XLA loop.
# The even bound also keeps the temporal ping-pong kernel on its fast return layout.
CUDA_GRAPH_MAX_STEPS = 256


_COMPONENT_OFFSETS_2D = {
    "Ex": (0.0, 0.5),
    "Ey": (0.5, 0.0),
    "Ez": (0.0, 0.0),
    "Hx": (0.5, 0.0),
    "Hy": (0.0, 0.5),
    "Hz": (0.5, 0.5),
}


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
    out = np.empty(count, dtype=np.float64)
    out[0] = 0.5 * widths[0]
    out[-1] = 0.5 * widths[-1]
    if count > 2:
        out[1:-1] = 0.5 * (widths[:-1] + widths[1:])
    return out


def _component_integration_weights(
    program: CompiledProgram, component: str, target=None
):
    """Return physical integration weights on one native Yee support.

    With a ``target`` sharding, each device receives only its own slice.
    """
    shape = tuple(int(value) for value in getattr(program.grid, component).shape)
    geometry = program.grid.geometry
    if program.config.is_3d:
        from beamz.lattice import component_axis_offsets_3d

        offsets = component_axis_offsets_3d(component)
        z = _axis_integration_weights(geometry.z_edges, offsets["z"], shape[0])
        y = _axis_integration_weights(geometry.y_edges, offsets["y"], shape[1])
        x = _axis_integration_weights(geometry.x_edges, offsets["x"], shape[2])
        weights = z[:, None, None] * y[None, :, None] * x[None, None, :]
    else:
        y_offset, x_offset = _COMPONENT_OFFSETS_2D[component]
        y = _axis_integration_weights(geometry.y_edges, y_offset, shape[0])
        x = _axis_integration_weights(geometry.x_edges, x_offset, shape[1])
        weights = y[:, None] * x[None, :]
    if target is None:
        return jnp.asarray(weights)
    # Cast on the host exactly as jnp.asarray would, then send each slice.
    weights = weights.astype(jax.dtypes.canonicalize_dtype(weights.dtype))
    return sharding_runtime._place_array(weights, target)


def _diagnostic_target(state, field_name: str):
    """Return the sharding of a field split across devices, otherwise None."""
    if state is None:
        return None
    sharding = getattr(getattr(state, field_name), "sharding", None)
    if sharding is None or len(sharding.device_set) < 2:
        return None
    return sharding


def _diagnostic_material(material, field_shape, target):
    """Place a full-grid material like its field; leave broadcast values alone."""
    if target is None or tuple(getattr(material, "shape", ())) != tuple(field_shape):
        return material
    return sharding_runtime._place_array(material, target)


def _node_integration_weights(program: CompiledProgram, shape: tuple[int, ...]):
    """Return physical integration weights on the shared Yee-node support."""
    geometry = program.grid.geometry
    if program.config.is_3d:
        z = _axis_integration_weights(geometry.z_edges, 0.0, shape[0])
        y = _axis_integration_weights(geometry.y_edges, 0.0, shape[1])
        x = _axis_integration_weights(geometry.x_edges, 0.0, shape[2])
        return jnp.asarray(z[:, None, None] * y[None, :, None] * x[None, None, :])
    y = _axis_integration_weights(geometry.y_edges, 0.0, shape[0])
    x = _axis_integration_weights(geometry.x_edges, 0.0, shape[1])
    return jnp.asarray(y[:, None] * x[None, :])


def _energy_terms(program: CompiledProgram, state: SimulationState | None = None):
    """Precompute field, material, and measure names for energy diagnostics.

    With ``state``, each full-grid material and measure takes the sharding of its
    field. A sharded run then integrates energy where the fields live instead of
    building whole-grid arrays on the default device.
    """
    active = (
        {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"}
        if program.config.is_3d
        else (
            {"Ez", "Hx", "Hy"}
            if program.config.polarization_2d == "tm"
            else {"Ex", "Ey", "Hz"}
        )
    )
    extent = program.grid.geometry.extent
    domain_measure = float(
        extent[0] * extent[1] * (extent[2] if program.config.is_3d else 1.0)
    )
    targets = {
        component: _diagnostic_target(state, component.lower()) for component in active
    }
    terms = tuple(
        (
            component.lower(),
            _diagnostic_material(
                getattr(program.grid, material),
                getattr(program.grid, component).shape,
                targets[component],
            ),
            _component_integration_weights(program, component, targets[component])
            / domain_measure,
            constant,
        )
        for component, material, constant in (
            ("Ex", "eps_ex", EPS_0),
            ("Ey", "eps_ey", EPS_0),
            ("Ez", "eps_ez", EPS_0),
            ("Hx", "mu_hx", MU_0),
            ("Hy", "mu_hy", MU_0),
            ("Hz", "mu_hz", MU_0),
        )
        if component in active
    )
    cross_terms = ()
    material_grid = program.grid.material_grid
    if material_grid.uses_full_permittivity:
        node_tensor = np.asarray(material_grid.yee_tensors["eps_node"])
        node_shape = tuple(int(value) for value in node_tensor.shape[1:])
        node_measure = _node_integration_weights(program, node_shape) / domain_measure
        cross_terms = tuple(
            (
                left.lower(),
                left,
                right.lower(),
                right,
                jnp.asarray(node_tensor[tensor_index]),
                node_measure,
            )
            for left, right, tensor_index in (
                ("Ex", "Ey", 3),
                ("Ex", "Ez", 4),
                ("Ey", "Ez", 5),
            )
            if left in active and right in active
        )
    widths = tuple(
        jnp.asarray(program.grid.geometry.cell_widths(a)) for a in ("x", "y", "z")
    )
    return terms, cross_terms, domain_measure, widths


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
    for (
        left_name,
        left_component,
        right_name,
        right_component,
        material,
        measure,
    ) in cross_terms:
        node_shape = tuple(int(value) for value in material.shape)
        for field_name, component in (
            (left_name, left_component),
            (right_name, right_component),
        ):
            if component not in centered:
                centered[component] = update_runtime.collocate_yee_component(
                    getattr(state, field_name),
                    component,
                    "Node",
                    node_shape,
                    cell_widths=widths,
                )
        energy_density = energy_density + float(EPS_0) * jnp.sum(
            material
            * jnp.real(centered[left_component] * jnp.conj(centered[right_component]))
            * jnp.asarray(measure)
        )
    return float(energy_density) * domain_measure, float(max_field), bool(finite)


def _remaining_source_activity(
    program: CompiledProgram, total_steps: int
) -> np.ndarray:
    """Return the maximum future source amplitude relative to each term's peak."""
    total_steps = int(total_steps)
    activity = np.zeros(total_steps, dtype=np.float64)
    seen = set()
    for source in program.sources:
        waveform_key = id(source.waveform)
        if waveform_key in seen:
            continue
        seen.add(waveform_key)
        waveform = np.abs(np.asarray(source.waveform).reshape(-1))
        if waveform.size == 0:
            continue
        peak = float(np.max(waveform, initial=0.0))
        if peak > 0.0:
            copied = min(total_steps, waveform.size)
            np.maximum(
                activity[:copied],
                waveform[:copied].astype(np.float64) / peak,
                out=activity[:copied],
            )
            if copied < total_steps:
                np.maximum(
                    activity[copied:], float(waveform[-1]) / peak, out=activity[copied:]
                )
    np.maximum.accumulate(activity[::-1], out=activity[::-1])
    return activity


def _source_residual(remaining_activity: np.ndarray, current_step: int) -> float:
    """Return the largest normalized source drive at or after ``current_step``."""
    index = int(current_step)
    if index < 0:
        raise ValueError("current_step must be non-negative.")
    return float(remaining_activity[index]) if index < remaining_activity.size else 0.0


def _selected_monitor_names(program: CompiledProgram, policy: AutoTermination):
    available = {
        spec.name
        for spec in program.monitors
        if spec.dft_enabled
        and spec.freq_count > 0
        and spec.dft_point_count > 0
        and np.any(np.asarray(spec.dft_component_mask) > 0.0)
    }
    if policy.monitor_names:
        missing = set(policy.monitor_names) - available
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(
                "Automatic termination monitors must be applicable "
                f"frequency-domain monitors: {names}."
            )
        return policy.monitor_names
    return tuple(spec.name for spec in program.monitors if spec.name in available)


def _monitor_vectors(
    monitors: dict[str, MonitorResults], names: tuple[str, ...]
) -> dict[tuple[str, str, int], np.ndarray]:
    """Return one raw DFT convergence vector per monitor, component, and frequency."""
    values = {}
    for name in names:
        monitor = monitors[name]
        fields = monitor._raw_dft_fields or monitor.dft_fields
        for component in sorted(fields):
            field = np.asarray(fields[component], dtype=np.complex128)
            for frequency, vector in enumerate(field.reshape(field.shape[0], -1)):
                values[(name, component, frequency)] = vector
    if names and not values:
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
    for key, current_value in current.items():
        previous_value = previous[key]
        if current_value.shape != previous_value.shape:
            raise ValueError("Automatic termination monitor values changed shape.")
        numerator = float(np.linalg.norm(current_value - previous_value))
        denominator = max(
            float(np.linalg.norm(current_value)),
            float(np.linalg.norm(previous_value)),
        )
        changes.append(
            0.0
            if denominator <= np.finfo(float).tiny and numerator <= np.finfo(float).tiny
            else numerator / denominator
        )
    return max(changes, default=0.0)


def _configured_dft_weight_sum(simulation, spec) -> float:
    """Return a monitor's DFT window weight through the configured time limit."""
    steps = np.arange(int(simulation.num_steps), dtype=np.int64)
    times = float(simulation.time[0]) + (steps.astype(np.float64) + 1.0) * float(
        simulation.dt
    )
    selected = (
        (steps % max(1, int(spec.dft_record_interval)) == 0)
        & (times >= float(spec.dft_t_start))
        & (times <= float(spec.dft_t_end))
    )
    if not np.any(selected):
        return 0.0
    if int(spec.dft_window_code) != 1 or not np.isfinite(spec.dft_t_end):
        return float(np.count_nonzero(selected))
    span = max(float(spec.dft_t_end) - float(spec.dft_t_start), 1e-30)
    tau = np.clip((times[selected] - float(spec.dft_t_start)) / span, 0.0, 1.0)
    return float(np.sum(0.5 * (1.0 - np.cos(2.0 * np.pi * tau))))


def _complete_converged_dft_weights(
    monitors: dict[str, MonitorResults], simulation, program: CompiledProgram
) -> dict[str, MonitorResults]:
    """Complete raw DFT weights before the final source normalization."""
    monitors = dict(monitors)
    for spec in program.monitors:
        if not spec.dft_enabled or spec.freq_count <= 0:
            continue
        monitor = simulation.monitors[int(spec.monitor_index)]
        name = str(getattr(monitor, "name", None) or f"monitor_{spec.monitor_index}")
        result = monitors[name]
        total_weight = _configured_dft_weight_sum(simulation, spec)
        weights = np.full(result.dft_weight_sum.shape, total_weight, dtype=np.float64)
        monitors[name] = replace(result, dft_weight_sum=weights)
    return monitors


def compiled_source_batches(
    source_specs: tuple[CompiledSourceSpec, ...],
) -> SourceBatchMap:
    # Apply sources in their scheduled leapfrog phase so amplitude normalization
    # matches field time.
    return {
        (timing, component): batch_slab_specs(
            tuple(
                spec
                for spec in source_specs
                if spec.timing == timing and spec.component == component
            )
        )
        for timing, components in SOURCE_PHASE_COMPONENTS.items()
        for component in components
    }


def _apply_specs(
    arr: jnp.ndarray,
    abs_step: jnp.ndarray,
    specs: tuple[CompiledSourceSpec, ...],
) -> jnp.ndarray:
    # Apply irregular specs in declaration order because overlapping injections add.
    out = arr
    for spec in specs:
        safe_idx = jnp.clip(abs_step, 0, spec.waveform.shape[0] - 1)
        amp = spec.waveform[safe_idx]
        patch = (spec.coeff * amp).astype(out.dtype)
        if (
            spec.is_slab
            and spec.slab_starts is not None
            and spec.slab_sizes is not None
        ):
            out = _add_source_slab(out, spec.slab_starts, patch)
        else:
            out = out.at[spec.index].add(patch)
    return out


def _add_source_slab(arr, starts, patch):
    # Scatter-add expresses the exact identity derivative with respect to the
    # incoming field. Slice/read/update has the same forward value but its VJP
    # unnecessarily slices, zeroes and rebuilds whole field grids each step.
    ndim = arr.ndim
    # Match dynamic_slice's negative-index normalization and origin clamping
    # before promising an in-bounds scatter, including clipped source slabs.
    starts = tuple(
        jnp.clip(jnp.where(start < 0, start + size, start), 0, size - patch.shape[axis])
        for axis, (start, size) in enumerate(zip(starts, arr.shape, strict=True))
    )
    return jax.lax.scatter_add(
        arr,
        jnp.asarray(starts, dtype=jnp.int32),
        patch,
        dimension_numbers=jax.lax.ScatterDimensionNumbers(
            update_window_dims=tuple(range(ndim)),
            inserted_window_dims=(),
            scatter_dims_to_operand_dims=tuple(range(ndim)),
        ),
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
    ndim = len(group.max_sizes)

    if group.n == 1:
        amp = group.waveforms[0, safe_idx]
        starts_0 = group.starts_tuple[0]
        if dense_single_slab:
            pad_width = tuple(
                (
                    starts_0[d],
                    int(arr.shape[d]) - starts_0[d] - group.max_sizes[d],
                )
                for d in range(ndim)
            )
            dense_coeff = jnp.pad(group.coeffs[0], pad_width)
            return arr + (dense_coeff * amp).astype(arr.dtype)
    if group.n <= 2:
        # Static scatter-add keeps a small source plane local to its field shard.
        # A dynamic read/modify/write can gather the entire distributed field.
        out = arr
        for index, starts in enumerate(group.starts_tuple):
            clamped_starts = tuple(
                min(
                    max(start if start >= 0 else start + int(arr.shape[axis]), 0),
                    int(arr.shape[axis]) - group.max_sizes[axis],
                )
                for axis, start in enumerate(starts)
            )
            region = tuple(
                slice(start, start + size)
                for start, size in zip(clamped_starts, group.max_sizes, strict=True)
            )
            patch = (group.coeffs[index] * group.waveforms[index, safe_idx]).astype(
                out.dtype
            )
            out = out.at[region].add(patch)
        return out

    def body(i, out):
        # Carry prior additions so overlapping slabs accumulate rather than overwrite.
        amp = group.waveforms[i, safe_idx]
        patch = (group.coeffs[i] * amp).astype(out.dtype)
        starts_i = [group.starts[i, d] for d in range(ndim)]
        return _add_source_slab(out, starts_i, patch)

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
    # Apply sources in their scheduled leapfrog phase so amplitude normalization
    # matches field time.
    updates = {}
    for component in SOURCE_PHASE_COMPONENTS[timing]:
        field_name = component.lower()
        value = getattr(eng, field_name)
        batch, rest = batches[(timing, component)]
        if batch is not None:
            use_local = sharding_plan is not None and sharding_plan.layout.enabled
            if use_local:
                from beamz.simulation.distributed_sources import (
                    apply_batched_slabs,
                    requires_local_injection,
                )

                use_local = local_single_owner or requires_local_injection(
                    value, batch, sharding_plan
                )
            if use_local:
                value = apply_batched_slabs(value, abs_step, batch, sharding_plan)
            else:
                value = _apply_batched_slabs(
                    value,
                    abs_step,
                    batch,
                    dense_single_slab=dense_single_slab,
                )
        if rest:
            value = _apply_specs(value, abs_step, rest)
        updates[field_name] = value.astype(getattr(eng, field_name).dtype)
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


def forward_step(
    carry,
    *,
    ctx: update_runtime.CompiledStepContext,
    coeffs: UpdateCoefficients,
    program,
    update_kernel: update_runtime.StepUpdateKernel,
    known_fields=None,
    observation_time=None,
):
    """Advance one compiled timestep."""
    cfg = ctx.config
    metallic = ctx.boundary.metallic

    # 1. Pre-E sources precede H because their waveform is normalized at this leapfrog
    # phase; the selected kernel then advances the canonical magnetic fields.
    state = apply_source_phase(
        carry,
        carry.current_step,
        ctx.source_batches,
        "pre_e",
        dense_single_slab=cfg.source_single_slab_dense,
        sharding_plan=program.sharding,
        local_single_owner=cfg.backend == "cuda_streamed",
    )
    if ctx.boundary.periodic_axes:
        ex, ey, ez = update_runtime.apply_post_source_boundaries(
            (state.ex, state.ey, state.ez),
            (metallic.ex_mask, metallic.ey_mask, metallic.ez_mask),
            components=("Ex", "Ey", "Ez"),
            periodic_axes=ctx.boundary.periodic_axes,
            periodic_phases=ctx.boundary.periodic_phases,
            material_shape=ctx.boundary.material_shape,
            logical_shapes=ctx.boundary.logical_component_shapes,
        )
        state = state._replace(ex=ex, ey=ey, ez=ez)
    dispersion = program.dispersion
    anisotropic = dispersion.anisotropic if dispersion is not None else None
    if anisotropic is not None:
        from beamz.simulation.anisotropic import snapshot_electric, snapshot_magnetic
        from beamz.simulation.dispersion import (
            update_anisotropic_electric,
            update_anisotropic_magnetic,
        )

        # Streamed CUDA runs the corrections as native kernels.
        native_tensor = cfg.backend == "cuda_streamed" and not cfg.sharding.enabled
        old_h_boxes = snapshot_magnetic(state, anisotropic)
    state = update_kernel.update_h(state, ctx, coeffs)
    if anisotropic is not None:
        # Map the vacuum increment through mu^-1 before H sources inject.
        state = update_anisotropic_magnetic(
            old_h_boxes, state, dispersion, native_tensor
        )

    # 2. H-phase sources may overwrite constrained cells, so reapply the compiled masks
    # before E consumes the half-step magnetic fields.
    state = apply_source_phase(
        state,
        state.current_step,
        ctx.source_batches,
        "h",
        dense_single_slab=cfg.source_single_slab_dense,
        sharding_plan=program.sharding,
        local_single_owner=cfg.backend == "cuda_streamed",
    )
    kernel_owns_pec = (
        cfg.backend in {"cuda_streamed", "cuda_mstep"}
        and not cfg.sharding.enabled
        and not program.sources
    )
    if (
        update_kernel.kind in {"cuda_streamed_sharded", "jax_local_cpml"}
        and ctx.boundary.cpml.enabled
        and not coeffs.e_inverse_offdiagonal.size
    ):
        from beamz.simulation.distributed_sources import sources_are_interior

        # These kernels already constrain their output. Interior source patches
        # cannot undo that, so avoid six redundant full-volume mask passes.
        kernel_owns_pec = sources_are_interior(
            state, ctx.source_batches, program.sharding
        )
    if not kernel_owns_pec:
        hx, hy, hz = update_runtime.apply_post_source_boundaries(
            (state.hx, state.hy, state.hz),
            (metallic.hx_mask, metallic.hy_mask, metallic.hz_mask),
            components=("Hx", "Hy", "Hz"),
            periodic_axes=ctx.boundary.periodic_axes,
            periodic_phases=ctx.boundary.periodic_phases,
            material_shape=ctx.boundary.material_shape,
            logical_shapes=ctx.boundary.logical_component_shapes,
        )
        state = state._replace(hx=hx, hy=hy, hz=hz)
    if known_fields is not None:
        state = state._replace(
            **{
                name: _known_primal(getattr(state, name), getattr(known_fields, name))
                for name in ("hx", "hy", "hz")
            }
        )

    # 3. Advance E, inject its sources, and restore its masks before observation.
    old_e_state = state
    if anisotropic is not None:
        old_e_boxes = snapshot_electric(state, anisotropic)
    state = update_kernel.update_e(state, ctx, coeffs)
    if anisotropic is not None:
        from beamz.simulation.anisotropic import update_static_electric

        # Map the vacuum increment through the full static tensors before E
        # sources inject, mirroring the permeability mapping above.
        state = update_static_electric(old_e_boxes, state, anisotropic, native_tensor)
    state = apply_source_phase(
        state,
        state.current_step,
        ctx.source_batches,
        "e",
        dense_single_slab=cfg.source_single_slab_dense,
        sharding_plan=program.sharding,
        local_single_owner=cfg.backend == "cuda_streamed",
    )
    from beamz.simulation.dispersion import update_dispersion

    if dispersion is not None:
        state = update_dispersion(old_e_state, state, dispersion)
    if anisotropic is not None:
        state = update_anisotropic_electric(
            old_e_boxes, state, dispersion, native_tensor
        )
    if not kernel_owns_pec:
        ex, ey, ez = update_runtime.apply_post_source_boundaries(
            (state.ex, state.ey, state.ez),
            (metallic.ex_mask, metallic.ey_mask, metallic.ez_mask),
            components=("Ex", "Ey", "Ez"),
            periodic_axes=ctx.boundary.periodic_axes,
            periodic_phases=ctx.boundary.periodic_phases,
            material_shape=ctx.boundary.material_shape,
            logical_shapes=ctx.boundary.logical_component_shapes,
        )
        state = state._replace(ex=ex, ey=ey, ez=ez)
    if known_fields is not None:
        state = state._replace(
            **{
                name: _known_primal(getattr(state, name), getattr(known_fields, name))
                for name in ("ex", "ey", "ez")
            }
        )

    # 4. Observe only fully constrained end-of-step fields, then advance both clocks.
    # Derive the default from the absolute source index, retaining explicit
    # observation times for streamed schedules.
    t_phys = (
        jnp.asarray(cfg.t0, dtype=jnp.float32)
        + (state.current_step + 1).astype(jnp.float32) * ctx.dt_scalar
        if observation_time is None
        else observation_time
    )
    state = monitor_runtime.update_monitors(
        program,
        state,
        state.current_step,
        t_phys,
        ctx.dt_scalar,
        state.ex,
        state.ey,
        state.ez,
        state.hx,
        state.hy,
        state.hz,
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
            state = state._replace(
                **{
                    name: with_layout_constraint(
                        getattr(state, name), layout_type((0, 1, 2))
                    )
                    for name in ("ex", "ey", "ez", "hx", "hy", "hz")
                }
            )
    return state._replace(
        t=t_phys,
        current_step=state.current_step + jnp.array(1, dtype=jnp.int32),
    )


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
    program, *, donate_state: bool = False, low_memory: bool | str = ""
):
    """Bind the shared source, boundary, and memory plan for one timestep."""
    cfg = program.config
    boundary = program.boundary
    if cfg.backend == "jax" or cfg.sharding.enabled:
        boundary = compact_boundary_masks(boundary)
    return update_runtime.CompiledStepContext(
        config=cfg,
        boundary=boundary,
        source_batches=compiled_source_batches(program.sources),
        metrics=program.metrics,
        resolution=float(cfg.resolution),
        dt=float(cfg.dt),
        dt_scalar=jnp.asarray(cfg.dt, dtype=jnp.float32),
        is_3d=cfg.is_3d,
        sharding_plan=program.sharding,
        low_memory=cuda_capacity_schedule(program, donate_state=donate_state)
        if isinstance(low_memory, str)
        else low_memory,
    )


def build_scan(program, *, donate_state: bool = False, checkpoint_interval=None) -> Any:
    """Build the compiled scan, optionally rematerializing chunks for reverse AD.

    Checkpointed JAX execution uses the ordinary timestep, source, boundary,
    dispersion, and absolute observation-clock transition.
    """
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

    # 1. Pull immutable configuration out of the program before tracing. These values
    # select shapes and kernels, so they should remain static for executable reuse.
    # Material coefficients remain dynamic inputs across optimization steps.
    cfg = program.config
    step_context = build_step_context(program, donate_state=donate_state)
    boundary = step_context.boundary
    dt_scalar = step_context.dt_scalar
    source_batches = step_context.source_batches

    update_kernel = update_runtime.select_update_kernel(step_context)
    from beamz.simulation import distributed_monitors, jax_sharding

    local_jax_cpml = jax_sharding.supported(program)
    local_dft = distributed_monitors.supported(program)
    if local_jax_cpml:
        update_kernel = jax_sharding.select_kernel()
    graph_source_groups = tuple(
        source_batches[(timing, component)][0]
        for timing, components in SOURCE_PHASE_COMPONENTS.items()
        for component in components
    )
    source_groups_supported = bool(program.sources) and all(
        not rest for _group, rest in source_batches.values()
    )
    graph_monitors_supported = bool(program.monitors) and all(
        monitor.recorder_index < 0
        and not monitor.accumulate_power
        and not monitor.accumulate_frequency
        and monitor.dft_enabled
        and monitor.freq_count > 0
        and monitor.dft_point_count > 0
        for monitor in program.monitors
    )
    packed_graph_monitors = None
    if (
        cfg.backend in {"cuda_streamed", "cuda_mstep"}
        and not cfg.sharding.enabled
        and graph_monitors_supported
        and not bool(jax.config.read("jax_enable_x64"))
    ):
        from beamz.simulation.cuda import pack_dft_monitors

        packed_graph_monitors = pack_dft_monitors(program.monitors)
    cuda_multi_step = (
        cfg.backend in {"cuda_streamed", "cuda_mstep"}
        and not cfg.sharding.enabled
        # Tensor-media corrections run in JAX between per-step CUDA phases.
        and (program.dispersion is None or program.dispersion.anisotropic is None)
        and (not program.monitors or packed_graph_monitors is not None)
        and (not program.sources or source_groups_supported)
    )
    from beamz.simulation.cuda.mstep.schedule import choose_execution_schedule

    mstep_plan, schedule_decision = choose_execution_schedule(
        program,
        graph_source_groups,
        packed_graph_monitors,
        native_supported=cuda_multi_step,
        donate_state=donate_state,
    )
    if mstep_plan is not None:
        from beamz.simulation.cuda.mstep.mstep_config import (
            ALLOWED_FLAGS,
            variant_summary,
        )
        from beamz.simulation.cuda.runtime.capabilities import mstep_allocation_contract

        target, scratch_cells = mstep_allocation_contract(mstep_plan.scratch_cells)
        schedule_decision["mstep_ffi_target"] = target
        schedule_decision["allocated_scratch_bytes"] = 6 * scratch_cells * 4

        step_context = replace(
            step_context,
            config=replace(
                cfg,
                cuda_flags=schedule_decision.get("mstep_cuda_flags", cfg.cuda_flags)
                & ALLOWED_FLAGS,
            ),
        )
        schedule_decision.update(variant_summary(step_context.config.cuda_flags))
    elif cfg.backend == "cuda_mstep" or cfg.cuda_schedule == "mstep":
        step_context = replace(step_context, low_memory=True)
    if cfg.backend in {"cuda_streamed", "cuda_mstep"} and mstep_plan is None:
        from beamz.simulation.memory import cuda_workspace_estimate

        schedule_decision["workspace_bytes"] = cuda_workspace_estimate(
            program,
            donate_state=donate_state,
            low_memory=step_context.low_memory,
        )
        schedule_decision["capacity_schedule"] = step_context.low_memory
    native_graph_calls = None
    if (
        cfg.cuda_storage_axes != (0, 1, 2)
        and not cfg.sharding.enabled
        and not step_context.low_memory
    ):
        if not (
            cuda_multi_step and cfg.is_3d and cfg.metric_kind == "isotropic_uniform"
        ):
            raise ValueError(
                "CUDA storage-axis permutations require a 3D uniform-grid "
                "native graph with supported slab sources and DFT monitors"
            )
        from beamz.simulation.cuda import (
            run_program_steps,
            run_source_group_steps,
            run_steps,
        )
        from beamz.simulation.cuda.storage import wrap_native_calls

        native_graph_calls = wrap_native_calls(
            run_steps, run_program_steps, run_source_group_steps, cfg.cuda_storage_axes
        )

    def run_scan(
        state: SimulationState,
        coeffs: UpdateCoefficients,
        dispersion_coefficients=None,
        mstep_buffers=None,
        anisotropic_plan=None,
    ):
        runtime_program = program
        if anisotropic_plan is not None:
            # Design-dependent tensor media (topology optimization) rebuild the
            # plan from traced parameters; it is a pytree with static boxes.
            runtime_program = replace(
                runtime_program,
                dispersion=replace(program.dispersion, anisotropic=anisotropic_plan),
            )
        if dispersion_coefficients is not None:
            runtime_program = replace(
                runtime_program,
                dispersion=replace(
                    runtime_program.dispersion,
                    coefficients=tuple(
                        (record[0], *values)
                        for record, values in zip(
                            program.dispersion.coefficients,
                            dispersion_coefficients,
                            strict=True,
                        )
                    ),
                ),
            )
        # Normal continuations keep one absolute integer clock. Explicit states
        # may intentionally supply a different time origin; preserve that API
        # contract without accumulating rounding at ordinary chunk boundaries.
        t0 = jnp.asarray(cfg.t0, dtype=jnp.float32)
        grid_time = t0 + dt_scalar * state.current_step.astype(jnp.float32)
        clock_tolerance = jnp.finfo(jnp.float32).eps * jnp.maximum(
            jnp.abs(grid_time), jnp.finfo(jnp.float32).tiny
        )
        on_grid = jnp.abs(state.t - grid_time) <= clock_tolerance
        observation_origin = cast(jax.Array, jnp.where(on_grid, t0, state.t))
        observation_offset = cast(jax.Array, jnp.where(on_grid, state.current_step, 0))
        if local_dft:
            state = distributed_monitors.scan_local_dft(state, program)
        local_cuda_cpml = (
            cfg.backend == "cuda_streamed" and program.sharding.layout.enabled
        )
        if local_cuda_cpml or local_jax_cpml:
            from beamz.simulation.distributed import scan_local_cpml

            state = scan_local_cpml(state, program)
        # Compute differentiable material scales once per invocation. Expressing
        # the lossy update as an increment avoids a field-sized division each step.
        if (
            cfg.backend == "jax"
            and cfg.is_3d
            and boundary.cpml.enabled
            and cfg.metric_kind == "isotropic_uniform"
            and not coeffs.e_inverse_offdiagonal.size
        ):
            from .material_blocks import MaterialBlocks, material_values

            dt_mu, dt_eps = dt_scalar / MU_0, dt_scalar / EPS_0
            scales = {}
            for component in "xyz":
                sigma_h = getattr(coeffs, f"h_sigma_m_{component}")
                sigma_e = getattr(coeffs, f"e_conductivity_{component}")
                epsilon = getattr(coeffs, f"e_permittivity_{component}")
                existing_h = getattr(coeffs, f"h_source_{component}")
                scales[f"h_source_{component}"] = (
                    existing_h
                    if existing_h.size
                    else dt_mu / (1 + 0.5 * dt_mu * sigma_h)
                )
                if isinstance(epsilon, MaterialBlocks) and sigma_e.ndim == 0:
                    scales[f"e_source_{component}"] = replace(
                        epsilon,
                        values=dt_eps / (epsilon.values + 0.5 * dt_eps * sigma_e),
                    )
                else:
                    scales[f"e_source_{component}"] = dt_eps / (
                        material_values(epsilon) + 0.5 * dt_eps * sigma_e
                    )
            coeffs = coeffs._replace(**scales)
        # 4. Run the same transition through scan or fori_loop. The choice changes the
        # lowering strategy, not timestep semantics.
        if cuda_multi_step:
            from beamz.simulation.cuda.mstep import run_mstep
            from beamz.simulation.cuda.runtime import run_native_steps

            def invoke_mstep(
                chunk_state, ctx, coefficients, groups, monitors, steps, **clock
            ):
                return run_mstep(
                    chunk_state,
                    ctx,
                    coefficients,
                    groups,
                    monitors,
                    mstep_plan,
                    steps,
                    plan_buffers=mstep_buffers,
                    **clock,
                )

            mstep_call: Callable = invoke_mstep
            if mstep_plan is not None and cfg.cuda_storage_axes != (0, 1, 2):
                from beamz.simulation.cuda.storage import wrap_program_call

                mstep_call = wrap_program_call(mstep_call, cfg.cuda_storage_axes)

            def advance_native_chunk(chunk_state, chunk_steps: int, elapsed_steps):
                elapsed_steps = jnp.asarray(elapsed_steps, dtype=jnp.int32)
                chunk_state = chunk_state._replace(
                    # Derive clocks from the simulation origin, including across
                    # separate advance() calls and automatic-termination chunks.
                    t=observation_origin
                    + dt_scalar
                    * (observation_offset + elapsed_steps).astype(jnp.float32),
                    current_step=state.current_step + elapsed_steps,
                )
                chunk_out = (
                    mstep_call(
                        chunk_state,
                        step_context,
                        coeffs,
                        graph_source_groups,
                        packed_graph_monitors,
                        chunk_steps,
                        observation_origin=observation_origin,
                        observation_step_offset=observation_offset + elapsed_steps,
                    )
                    if mstep_plan is not None
                    else run_native_steps(
                        chunk_state,
                        step_context,
                        coeffs,
                        graph_source_groups,
                        packed_graph_monitors,
                        chunk_steps,
                        observation_origin=observation_origin,
                        observation_step_offset=observation_offset + elapsed_steps,
                        native_calls=native_graph_calls,
                    )
                )
                completed_steps = elapsed_steps + jnp.asarray(
                    chunk_steps, dtype=jnp.int32
                )
                return chunk_out._replace(
                    t=observation_origin
                    + dt_scalar
                    * (observation_offset + completed_steps).astype(jnp.float32),
                    current_step=state.current_step + completed_steps,
                )

            if cfg.num_steps <= CUDA_GRAPH_MAX_STEPS:
                scan_out = advance_native_chunk(state, cfg.num_steps, 0)
            else:
                full_chunks, tail_steps = divmod(cfg.num_steps, CUDA_GRAPH_MAX_STEPS)
                # The loop body has one fixed native call signature. XLA therefore
                # reuses its buffers and the CUDA layer hits one bounded graph-cache
                # entry instead of capturing a graph proportional to the entire run.
                scan_out = jax.lax.fori_loop(
                    0,
                    full_chunks,
                    lambda _i, chunk_state: advance_native_chunk(
                        chunk_state,
                        CUDA_GRAPH_MAX_STEPS,
                        _i * CUDA_GRAPH_MAX_STEPS,
                    ),
                    state,
                )
                if tail_steps:
                    scan_out = advance_native_chunk(
                        scan_out,
                        tail_steps,
                        full_chunks * CUDA_GRAPH_MAX_STEPS,
                    )
        elif checkpoint_interval is not None:

            def step(carry, step_index):
                return forward_step(
                    carry,
                    ctx=step_context,
                    coeffs=coeffs,
                    program=runtime_program,
                    update_kernel=update_kernel,
                    observation_time=observation_origin
                    + dt_scalar
                    * (observation_offset + step_index + 1).astype(jnp.float32),
                ), None

            def chunk(carry, chunk_index):
                indices = chunk_index * checkpoint_interval + jnp.arange(
                    checkpoint_interval, dtype=jnp.int32
                )
                return jax.lax.scan(jax.checkpoint(step), carry, indices)[0], None

            chunks, tail = divmod(cfg.num_steps, checkpoint_interval)
            scan_out, _ = jax.lax.scan(
                jax.checkpoint(chunk), state, jnp.arange(chunks, dtype=jnp.int32)
            )
            if tail:
                scan_out, _ = jax.lax.scan(
                    jax.checkpoint(step),
                    scan_out,
                    jnp.arange(
                        chunks * checkpoint_interval, cfg.num_steps, dtype=jnp.int32
                    ),
                )
        # Every observation uses the simulation origin and absolute integer
        # step, including continuation calls, as native CUDA does.
        elif cfg.loop_kind == "scan":

            def _scan_body(carry, step_index):
                # Emit no per-step output because final state and explicit buffers hold results.
                return (
                    forward_step(
                        carry,
                        ctx=step_context,
                        coeffs=coeffs,
                        program=runtime_program,
                        update_kernel=update_kernel,
                        observation_time=observation_origin
                        + dt_scalar
                        * (observation_offset + step_index + 1).astype(jnp.float32),
                    ),
                    None,
                )

            scan_out, _ = jax.lax.scan(
                _scan_body,
                state,
                xs=jnp.arange(cfg.num_steps, dtype=jnp.int32),
            )
        else:
            scan_out = jax.lax.fori_loop(
                0,
                cfg.num_steps,
                lambda _i, c: forward_step(
                    c,
                    ctx=step_context,
                    coeffs=coeffs,
                    program=runtime_program,
                    update_kernel=update_kernel,
                    observation_time=observation_origin
                    + dt_scalar * (observation_offset + _i + 1).astype(jnp.float32),
                ),
                state,
            )
        if local_cuda_cpml or local_jax_cpml:
            scan_out = scan_local_cpml(scan_out, program, assemble=True)
        if local_dft:
            scan_out = distributed_monitors.scan_local_dft(
                scan_out, program, assemble=True
            )
        return scan_out

    # 8. Buffer donation is an explicit ownership transfer. The default executable
    # preserves its input state; callers may opt into the lower-memory variant when
    # they no longer need that continuation value.
    donate_argnums = (0,) if donate_state else ()
    # JAX and the plan adapters expose a dynamic callable/lowering interface.
    scan: Any
    if "compiler_options" in inspect.signature(jax.jit).parameters:
        scan = _BoundedCompileScan(
            run_scan,
            jax.jit(
                run_scan,
                donate_argnums=donate_argnums,
                compiler_options=scan_compiler_options(program),
            ),
        )
    # Older supported JAX releases lack per-executable options. Preserve their
    # existing behavior without changing process-wide XLA_FLAGS after startup.
    else:
        scan = jax.jit(run_scan, donate_argnums=donate_argnums)
    if mstep_plan is not None:
        from beamz.simulation.cuda.mstep import bind_plan_buffers

        scan = bind_plan_buffers(scan, mstep_plan)
    scan.cuda_schedule_decision = schedule_decision
    return scan


# Runtime owns executable caching and device placement; immutable plans own numerical
# meaning. Separating those lifetimes makes continuation and cache reuse safe.


def _init_persistent_cache():
    # 1. Honor explicit opt-in and opt-out environment controls before changing JAX's
    # process-wide compilation-cache configuration.
    if os.environ.get("BEAMZ_ENABLE_JAX_PERSISTENT_CACHE", "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return

    if os.environ.get("BEAMZ_DISABLE_JAX_PERSISTENT_CACHE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return

    # 2. Derive a cache namespace from JAX version, backend, architecture, and Python ABI
    # so incompatible executables are never reused.
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    backend = jax.default_backend()
    arch = platform.machine() or "unknown"
    cache_dir = os.environ.get(
        "BEAMZ_JAX_CACHE_DIR",
        str(
            pathlib.Path.home()
            / ".cache"
            / "beamz"
            / "jax_cache"
            / f"jax-{jax.__version__}"
            / backend
            / arch
            / py_tag
        ),
    )
    # 3. Preserve a user-provided JAX cache directory; otherwise configure the derived
    # Beamz location through the newest available JAX API with a compatibility fallback.
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        return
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
    executable_ready: bool = False
    executable_donating_ready: bool = False
    cuda_schedule_decision: dict | None = None
    cuda_schedule_decision_donating: dict | None = None


_MAX_EXECUTION_CACHES = 8
_EXECUTION_CACHES: OrderedDict[int, tuple[object, _ExecutionCache]] = OrderedDict()


def execution_cache(program) -> _ExecutionCache:
    """Return bounded private executable state for an immutable plan."""
    # Key cached work by semantic execution inputs so equivalent states reuse
    # compilation safely.
    key = id(program)
    entry = _EXECUTION_CACHES.get(key)
    if entry is not None and entry[0] is program:
        _EXECUTION_CACHES.move_to_end(key)
        return entry[1]
    cache = _ExecutionCache()
    _EXECUTION_CACHES[key] = (program, cache)
    if len(_EXECUTION_CACHES) > _MAX_EXECUTION_CACHES:
        _EXECUTION_CACHES.popitem(last=False)
    return cache


def clear_execution_cache() -> None:
    # Key cached work by semantic execution inputs so equivalent states reuse
    # compilation safely.
    from beamz.simulation.cuda.engine._runtime import _clear

    _clear()
    _EXECUTION_CACHES.clear()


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
    cpml, layout = program.boundary.cpml, program.sharding.layout

    def field(name):
        if continuation is None and layout.enabled:
            value = getattr(program.grid, name)
            if isinstance(value, np.ndarray) and all(
                stride == 0 for stride in value.strides
            ):
                shape = layout.padded_shapes[name]
                target = sharding_runtime._array_sharding(
                    program,
                    jax.ShapeDtypeStruct(shape, value.dtype),
                    program.sharding.mesh,
                )
                return jax.jit(
                    lambda: jnp.zeros(shape, dtype=value.dtype), out_shardings=target
                )()
        # Fresh runs use the compiled lattice; continuations supply evolved canonical
        # arrays without reconstructing a mutable field container.
        if continuation is None:
            return _copy_initial_field(getattr(program.grid, name))
        value = getattr(continuation, name.lower())
        dtype = field_dtype(name)
        return value if value.dtype == dtype else value.astype(dtype)

    def field_dtype(name):
        # Query metadata without copying two additional full fields just to
        # choose the CPML dtype during fresh-state construction.
        dtype = getattr(program.grid, name).dtype
        if continuation is not None:
            dtype = jnp.result_type(dtype, getattr(continuation, name.lower()).dtype)
        return dtype

    def zeros(shape, dtype):
        shape = tuple(int(value) for value in shape)
        return (
            np.broadcast_to(np.zeros((), dtype=np.dtype(dtype)), shape)
            if layout.enabled
            else jnp.zeros(shape, dtype=dtype)
        )

    # Continue compatible packed CPML memories; a changed boundary plan starts clean.
    def restore_psi(old, terms, dtype):
        shapes = tuple(term.slab.shape for term in terms)
        if len(old) == len(shapes) and all(
            tuple(value.shape)
            in (shape, sharding_runtime.logical_cpml_shape(layout, term))
            for value, shape, term in zip(old, shapes, terms, strict=True)
        ):
            return tuple(
                sharding_runtime._pad_high_to_shape(
                    # Host-created setup slabs stay on the host, but evolved
                    # device slabs must not round-trip through NumPy at every
                    # continuation boundary.
                    (np.asarray if isinstance(value, np.ndarray) else jnp.asarray)(
                        value, dtype=dtype
                    ),
                    shape,
                    pad_value=0.0,
                )
                for value, shape in zip(old, shapes, strict=True)
            )
        return tuple(zeros(shape, dtype) for shape in shapes)

    old_h = () if continuation is None else continuation.cpml_psi_h_terms
    old_e = () if continuation is None else continuation.cpml_psi_e_terms
    recorder_shapes = tuple(
        shape
        for spec in program.monitors
        if spec.recorder_index >= 0
        for shape in spec.field_shapes
    )
    # Check metadata before allocating: compatible histories can be much larger
    # than the fields, and must not need a second bank just to restore a state.
    if (
        program.monitors
        and continuation is not None
        and continuation.counts.shape == (len(program.monitors),)
        and tuple(value.shape[1:] for value in continuation.recorded_fields)
        == recorder_shapes
    ):
        monitor_values = {
            name: getattr(continuation, name) for name in monitor_runtime.MONITOR_FIELDS
        }
    else:
        monitor_values = monitor_runtime.empty_monitor_values(
            program,
            num_steps=max(
                1,
                int(
                    program.config.num_steps if monitor_steps is None else monitor_steps
                ),
            ),
        )
    # A continuation can promote the fields (for example, Periodic -> Bloch).
    # Promote recorder storage too, retaining all previous samples and metadata.
    recorded_fields = list(monitor_values["recorded_fields"])
    for spec in program.monitors:
        if spec.recorder_index < 0:
            continue
        for component, index in zip(
            spec.canonical_components, spec.field_buffer_indices, strict=True
        ):
            value = recorded_fields[index]
            dtype = jnp.result_type(value.dtype, field_dtype(component))
            if value.dtype != dtype:
                recorded_fields[index] = value.astype(dtype)
    monitor_values["recorded_fields"] = tuple(recorded_fields)
    from beamz.simulation.dispersion import initial_polarization

    return SimulationState(
        polarization=initial_polarization(program.dispersion, continuation)
        if program.dispersion is not None
        else (),
        ex=field("Ex"),
        ey=field("Ey"),
        ez=field("Ez"),
        hx=field("Hx"),
        hy=field("Hy"),
        hz=field("Hz"),
        cpml_psi_h_terms=restore_psi(old_h, cpml.h_terms, field_dtype("Hx")),
        cpml_psi_e_terms=restore_psi(old_e, cpml.e_terms, field_dtype("Ez")),
        **monitor_values,
        t=jnp.asarray(t, dtype=jnp.float32),
        current_step=jnp.asarray(current_step, dtype=jnp.int32),
    )


def build_program_scan(program: CompiledProgram, *, donate_state: bool = False):
    """Build and cache the JIT scan only when execution first needs it."""
    cache = execution_cache(program)
    scan = build_scan(program, donate_state=bool(donate_state))
    if donate_state:
        cache.compiled_scan_donating = scan
        cache.cuda_schedule_decision_donating = scan.cuda_schedule_decision
        cache.executable_donating_ready = False
    else:
        cache.compiled_scan = scan
        cache.cuda_schedule_decision = scan.cuda_schedule_decision
        cache.executable_ready = False
    return scan


def program_is_compiled(
    program: CompiledProgram, *, donate_state: bool = False
) -> bool:
    """Return whether the requested ownership variant is already cached."""
    cache = execution_cache(program)
    return (
        cache.compiled_scan_donating if donate_state else cache.compiled_scan
    ) is not None


def run_program(
    program: CompiledProgram,
    state: SimulationState,
    *,
    donate_state: bool = False,
) -> SimulationState:
    """Place state and coefficients, then execute the program's cached scan."""
    _cuda_working_set(program, donate_state=donate_state, enforce=True)
    state = sharding_runtime.prepare_state(
        program,
        state,
        replicated_fields=(*monitor_runtime.MONITOR_FIELDS, "t", "current_step"),
    )
    coeffs = sharding_runtime.place_tree(program, program.coefficients)
    cache = execution_cache(program)
    compiled_scan = (
        cache.compiled_scan_donating if donate_state else cache.compiled_scan
    ) or build_program_scan(program, donate_state=donate_state)
    return compiled_scan(*_execution_arguments(program, state, coeffs))


def _execution_arguments(program, state, coeffs):
    """Keep grid-sized ADE arrays out of the compiled loop's constant payload."""
    if program.dispersion is not None and program.dispersion.coefficients:
        return (
            state,
            coeffs,
            tuple(record[1:] for record in program.dispersion.coefficients),
        )
    return state, coeffs


def cuda_schedule_report(program, *, donate_state=False):
    """Return the frozen schedule decision without executing a timing trial."""
    from copy import deepcopy

    cache = execution_cache(program)
    decision = (
        cache.cuda_schedule_decision_donating
        if donate_state
        else cache.cuda_schedule_decision
    )
    if decision is None:
        scan = build_program_scan(program, donate_state=donate_state)
        decision = scan.cuda_schedule_decision
    return deepcopy(decision)


def _execution_report(
    program: CompiledProgram | str = "", *, donate_state: bool = False
) -> Mapping[str, Any]:
    if isinstance(program, str):
        raise ValueError("A compiled program is required")
    decision = cuda_schedule_report(program, donate_state=donate_state)
    return MappingProxyType(
        {
            "backend": "jax" if program.config.backend == "jax" else "cuda",
            "binding": "jax" if program.config.backend == "jax" else "ffi",
            "schedule": decision.get("selected", "streamed"),
            "memory_budget_bytes": getattr(
                program.config, "_cuda_memory_budget_bytes", 0
            ),
            "memory_contract": "estimated per-run working set including reserve; allocator reservations excluded",
            "reason": decision.get("reason", ""),
        }
    )


def compile_program_execution(
    program: CompiledProgram,
    state: SimulationState,
    *,
    donate_state: bool = False,
) -> None:
    """Compile and cache a program executable without advancing its state."""
    _cuda_working_set(program, donate_state=donate_state, enforce=True)
    state = sharding_runtime.prepare_state(
        program,
        state,
        replicated_fields=(*monitor_runtime.MONITOR_FIELDS, "t", "current_step"),
    )
    coeffs = sharding_runtime.place_tree(program, program.coefficients)
    _compiled_program_execution(program, state, coeffs, donate_state=donate_state)


def _compiled_program_execution(
    program: CompiledProgram,
    state: SimulationState,
    coeffs,
    *,
    donate_state: bool,
):
    """Return an executable after compiling it outside the performance timer."""
    cache = execution_cache(program)
    ready = cache.executable_donating_ready if donate_state else cache.executable_ready
    compiled_scan = (
        cache.compiled_scan_donating if donate_state else cache.compiled_scan
    ) or build_program_scan(program, donate_state=donate_state)
    if ready:
        return compiled_scan
    compiled = compiled_scan.lower(
        *_execution_arguments(program, state, coeffs)
    ).compile()
    if donate_state:
        cache.compiled_scan_donating = compiled
        cache.executable_donating_ready = True
    else:
        cache.compiled_scan = compiled
        cache.executable_ready = True
    return compiled


def step_program(
    program: CompiledProgram,
    state: SimulationState,
    *,
    donate_state: bool = False,
) -> SimulationState:
    """Execute a program compiled for exactly one canonical timestep."""
    if program.config.num_steps != 1:
        raise ValueError("CompiledProgram.step() requires num_steps=1.")
    return run_program(program, state, donate_state=donate_state)


def _decode_monitor_results(
    sim,
    program,
    state,
    *,
    include_recorders: bool = True,
    owned_recordings: bool = False,
) -> dict[str, MonitorResults]:
    """Detach packed monitor rows into the user-visible named mapping."""
    return {
        str(
            getattr(monitor, "name", None) or f"monitor_{spec.monitor_index}"
        ): MonitorResults.from_compiled_state(
            monitor, spec, state, program.config, owned_recordings=owned_recordings
        )
        for spec in program.monitors
        if include_recorders or spec.recorder_index < 0
        for monitor in (sim.monitors[spec.monitor_index],)
    }


def _compiled_source_launch_powers(program, source_count: int):
    """Return a source power only when all of its compiled terms agree."""
    values: list[list[float]] = [[] for _ in range(int(source_count))]
    for spec in program.sources:
        source_index = int(getattr(spec, "source_index", -1))
        power = getattr(spec, "launched_power", None)
        if 0 <= source_index < len(values) and power is not None:
            values[source_index].append(float(power))
    return tuple(
        None
        if not powers
        or not all(
            abs(value - powers[0]) <= 1e-10 * max(1.0, abs(powers[0]))
            for value in powers
        )
        else powers[0]
        for powers in values
    )


def runtime_inputs(
    program: CompiledProgram,
    state: SimulationState,
    *,
    monitor_steps: int,
) -> SimulationState:
    """Restore continuation buffers required by an already compiled program."""
    return initial_program_state(
        program,
        t=state.t,
        current_step=state.current_step,
        continuation=state,
        monitor_steps=monitor_steps,
    )


def execute_step(
    program: CompiledProgram,
    state: SimulationState,
    *,
    monitor_steps: int,
    donate_state: bool = False,
) -> SimulationState:
    """Advance one explicit state through a one-step program."""
    return sharding_runtime.crop_state(
        program,
        step_program(
            program,
            runtime_inputs(program, state, monitor_steps=monitor_steps),
            donate_state=donate_state,
        ),
    )


def _run_program_state(
    program: CompiledProgram,
    state: SimulationState,
    *,
    monitor_steps: int,
    donate_state: bool,
) -> SimulationState:
    """Execute a program and return its cropped continuation state."""
    state = run_program(
        program,
        runtime_inputs(program, state, monitor_steps=monitor_steps),
        donate_state=donate_state,
    )
    state.ez.block_until_ready()
    return sharding_runtime.crop_state(program, state)


def _run_program_state_timed(
    program: CompiledProgram,
    state: SimulationState,
    *,
    monitor_steps: int,
    donate_state: bool,
) -> tuple[SimulationState, float]:
    """Run a ready executable and measure only its device-complete execution."""
    _cuda_working_set(program, donate_state=donate_state, enforce=True)
    state = runtime_inputs(program, state, monitor_steps=monitor_steps)
    state = sharding_runtime.prepare_state(
        program,
        state,
        replicated_fields=(*monitor_runtime.MONITOR_FIELDS, "t", "current_step"),
    )
    coeffs = sharding_runtime.place_tree(program, program.coefficients)
    executable = _compiled_program_execution(
        program, state, coeffs, donate_state=donate_state
    )
    started = perf_counter()
    state = executable(*_execution_arguments(program, state, coeffs))
    state.ez.block_until_ready()
    runtime_s = max(perf_counter() - started, np.finfo(float).tiny)
    return sharding_runtime.crop_state(program, state), runtime_s


def _performance_for(
    program: CompiledProgram, *, runtime_s: float, steps: int
) -> SimulationPerformance:
    return SimulationPerformance(
        runtime_s=runtime_s,
        cells=int(np.prod(program.grid.permittivity.shape)),
        steps=steps,
    )


def _print_performance(performance: SimulationPerformance) -> None:
    """Print the two execution-only statistics reported for a finished run."""
    print(f"Simulation runtime: {performance.runtime_s:.2f} s")
    print(f"GCUPS: {performance.gcups:.3f}")


def compiled_xla_memory_analysis(
    program: CompiledProgram,
    state: SimulationState,
    *,
    monitor_steps: int,
) -> dict:
    """Return backend memory data for the exact placed program and state."""
    _cuda_working_set(program, enforce=True)
    state = sharding_runtime.prepare_state(
        program,
        runtime_inputs(program, state, monitor_steps=monitor_steps),
        replicated_fields=(*monitor_runtime.MONITOR_FIELDS, "t", "current_step"),
    )
    coeffs = sharding_runtime.place_tree(program, program.coefficients)
    cache = execution_cache(program)
    compiled_scan = cache.compiled_scan or build_program_scan(program)
    compiled = compiled_scan.lower(
        *_execution_arguments(program, state, coeffs)
    ).compile()
    analysis = getattr(compiled, "memory_analysis", lambda: None)()
    if analysis is None:
        return {"available": False}
    return {
        "available": True,
        **{
            name: value
            for name in dir(analysis)
            if not name.startswith("_")
            and isinstance(
                (value := getattr(analysis, name)),
                (int, float, str, bool, type(None)),
            )
        },
    }


def run_simulation_program(
    simulation,
    program: CompiledProgram,
    state: SimulationState,
    *,
    progress: bool,
    store_full_materials: bool,
    monitor_steps: int,
    donate_state: bool,
    performance: bool,
    report_performance: bool,
) -> SimulationRun:
    """Execute one continuation and separate durable results from runtime state."""
    compiling = progress and not program_is_compiled(program, donate_state=donate_state)
    if compiling:
        _print_inline_status("Compiling simulation...")
    runtime_s = None
    if performance:
        state, runtime_s = _run_program_state_timed(
            program, state, monitor_steps=monitor_steps, donate_state=donate_state
        )
    else:
        state = _run_program_state(
            program, state, monitor_steps=monitor_steps, donate_state=donate_state
        )
    if progress:
        if compiling:
            _finish_inline_progress()
        _print_inline_progress(
            program.config.num_steps,
            program.config.num_steps,
            label="Running simulation",
        )
        _finish_inline_progress()
    stats = (
        _performance_for(
            program, runtime_s=runtime_s, steps=int(program.config.num_steps)
        )
        if runtime_s is not None
        else None
    )
    results = SimulationResults.from_run(
        simulation,
        runtime_fields=program.grid,
        monitor_results=_decode_monitor_results(simulation, program, state),
        completed_steps=int(state.current_step),
        store_full_materials=store_full_materials,
        source_launch_powers=_compiled_source_launch_powers(
            program, len(simulation.sources)
        ),
        performance=stats,
    )
    object.__setattr__(
        results, "_cuda_plan", _execution_report(program, donate_state=donate_state)
    )
    if stats is not None and report_performance:
        _print_performance(stats)
    return SimulationRun(results=results, state=state)


_PROGRESS_CHUNK_COUNT = 20


def _progress_chunk_lengths(total_steps: int, *, alignment: int = 1) -> tuple[int, ...]:
    """Split a run into progress updates without splitting schedule blocks."""
    chunk_steps = max(1, int(np.ceil(total_steps / _PROGRESS_CHUNK_COUNT)))
    chunk_steps = ((chunk_steps + alignment - 1) // alignment) * alignment
    full_chunks, remainder = divmod(total_steps, chunk_steps)
    return (chunk_steps,) * full_chunks + ((remainder,) if remainder else ())


def run_simulation_with_progress(
    simulation,
    state: SimulationState | None,
    *,
    num_steps: int,
    sharding,
    store_full_materials: bool,
    monitor_steps: int,
    donate_state: bool,
    backend: str,
    performance: bool,
    report_performance: bool,
    schedule: str | None = None,
    expected_runs: int = 1,
    show_progress: bool = True,
    progress_callback: Callable[[RunProgress], None] | None = None,
    _wall_start: float | None = None,
) -> SimulationRun:
    """Run a segment in compiled chunks and report actual completed timesteps."""
    from beamz.simulation.cuda.mstep.schedule import normalize_expected_runs

    wall_start = perf_counter() if _wall_start is None else _wall_start

    expected_runs = normalize_expected_runs(expected_runs)
    chunk_lengths = _progress_chunk_lengths(num_steps)
    # This API already knows how often each executable will run. Account for
    # that work even when visible progress divides a long run into short calls.
    chunk_reuse = Counter(chunk_lengths)
    if show_progress:
        _print_inline_status("Compiling simulation...")
    try:
        programs = {
            length: simulation.compile(
                num_steps=length,
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs * chunk_reuse[length],
                progress=False,
            )
            for length in set(chunk_lengths)
        }
        if state is None:
            state = SimulationState.initial(
                programs[chunk_lengths[0]].grid, t=float(simulation.time[0])
            )
        for program in programs.values():
            compile_program_execution(
                program,
                runtime_inputs(program, state, monitor_steps=monitor_steps),
                donate_state=donate_state,
            )
    finally:
        if show_progress:
            _finish_inline_progress()

    completed = 0
    first_step = int(state.current_step)
    runtime_s = 0.0
    program = programs[chunk_lengths[-1]]
    if show_progress:
        _print_inline_progress(0, num_steps, label="Running simulation")
    try:
        for length in chunk_lengths:
            program = programs[length]
            if performance:
                state, elapsed = _run_program_state_timed(
                    program,
                    state,
                    monitor_steps=monitor_steps,
                    donate_state=donate_state,
                )
                runtime_s += elapsed
            else:
                state = _run_program_state(
                    program,
                    state,
                    monitor_steps=monitor_steps,
                    donate_state=donate_state,
                )
            completed += length
            if show_progress:
                _print_inline_progress(completed, num_steps, label="Running simulation")
            if progress_callback is not None:
                progress_callback(
                    RunProgress(
                        step=int(state.current_step),
                        total_steps=first_step + num_steps,
                        time=float(state.t),
                        elapsed=perf_counter() - wall_start,
                    )
                )
    finally:
        if show_progress:
            _finish_inline_progress()

    stats = (
        _performance_for(program, runtime_s=runtime_s, steps=num_steps)
        if performance
        else None
    )
    results = SimulationResults.from_run(
        simulation,
        runtime_fields=program.grid,
        monitor_results=_decode_monitor_results(simulation, program, state),
        completed_steps=int(state.current_step),
        store_full_materials=store_full_materials,
        source_launch_powers=_compiled_source_launch_powers(
            program, len(simulation.sources)
        ),
        performance=stats,
    )
    object.__setattr__(
        results, "_cuda_plan", _execution_report(program, donate_state=donate_state)
    )
    if stats is not None and report_performance:
        _print_performance(stats)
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
    _wall_start: float | None = None,
) -> SimulationResults:
    """Run reusable chunks until convergence, failure, or the configured time limit."""
    if not isinstance(policy, AutoTermination):
        raise TypeError("termination must be an AutoTermination instance or None.")
    wall_start = perf_counter() if _wall_start is None else _wall_start
    chunk_steps = min(int(policy.chunk_steps), int(simulation.num_steps))
    first_program = (
        _native.program
        if _native is not None
        else simulation.compile(
            num_steps=chunk_steps,
            sharding=sharding,
            backend=backend,
            schedule=schedule,
            expected_runs=expected_runs,
            progress=progress,
        )
    )
    if first_program.grid.material_grid.dispersion:
        raise ValueError(
            "Automatic energy termination does not yet include dispersive material energy. Use a fixed run_time and check spectral convergence with advance()."
        )
    monitor_names = _selected_monitor_names(first_program, policy)
    monitor_tolerance = (
        None if policy.monitor_change is None else float(policy.monitor_change)
    )
    use_monitor = monitor_tolerance is not None and bool(monitor_names)
    if policy.field_decay == 0.0 and not use_monitor:
        raise ValueError(
            "Automatic termination has no applicable field or monitor criterion."
        )

    monitor_session = None
    if _native is not None and hasattr(_native, "_configure_monitor_checks"):
        _native._monitor_check_bytes = _native._configure_monitor_checks(monitor_names)
        if _native._monitor_check_bytes >= 0:
            monitor_session = _native

    source_activity = _remaining_source_activity(first_program, simulation.num_steps)
    # Built after the first chunk, when the fields carry their run placement.
    terms = None
    state = (
        _native.initial
        if _native is not None
        else SimulationState.initial(first_program.grid, t=float(simulation.time[0]))
    )
    previous_energy: float | None = None
    previous_monitor: dict[tuple[str, str, int], np.ndarray] | None = None
    energy = peak_energy = max_field = 0.0
    field_decay = monitor_change = None
    source_decay = _source_residual(source_activity, 0)
    successful_checks = growth_checks = 0
    reason = "time_limit"
    monitor_results: dict[str, MonitorResults] | None = None
    defer_recorders = _native is not None and any(
        spec.recorder_index >= 0 for spec in first_program.monitors
    )
    program = first_program
    runtime_s = 0.0
    compiling = (
        progress
        and _native is None
        and not program_is_compiled(first_program, donate_state=True)
    )
    if compiling:
        _print_inline_status("Compiling simulation...")
    elif progress:
        _print_inline_progress(0, int(simulation.num_steps), label="Running simulation")

    try:
        while int(state.current_step) < int(simulation.num_steps):
            if (
                int(state.current_step) > 0
                and policy.max_wall_time is not None
                and perf_counter() - wall_start >= policy.max_wall_time
            ):
                reason = "wall_time_limit"
                break
            current_step = int(state.current_step)
            remaining = int(simulation.num_steps) - current_step
            steps = min(chunk_steps, remaining)
            program = (
                first_program
                if _native is not None
                else (
                    first_program
                    if steps == chunk_steps
                    else simulation.compile(
                        num_steps=steps,
                        sharding=sharding,
                        backend=backend,
                        schedule=schedule,
                        expected_runs=expected_runs,
                        progress=False,
                    )
                )
            )
            if _native is not None:
                state, elapsed = _native._advance(
                    steps, snapshot=monitor_session is None
                )
                if monitor_session is not None:
                    state = _native._clock_state()
                runtime_s += elapsed
            elif performance:
                state, elapsed = _run_program_state_timed(
                    program, state, monitor_steps=remaining, donate_state=True
                )
                runtime_s += elapsed
            else:
                state = _run_program_state(
                    program, state, monitor_steps=remaining, donate_state=True
                )
            current_step = int(state.current_step)
            if progress:
                if compiling:
                    _finish_inline_progress()
                    compiling = False
                    _print_inline_progress(
                        0, int(simulation.num_steps), label="Running simulation"
                    )
                _print_inline_progress(
                    current_step,
                    int(simulation.num_steps),
                    label="Running simulation",
                )

            if _native is None and terms is None:
                terms = _energy_terms(first_program, state)
            energy, max_field, fields_finite = (
                _native._field_diagnostics()
                if _native is not None
                else _field_diagnostics(state, terms)
            )
            if monitor_session is not None:
                current_monitor = None
                change, monitors_finite = monitor_session._monitor_check()
            else:
                # Convergence reads raw acquisitions without normalizing or copying
                # a complete result at every chunk boundary.
                monitor_results = _decode_monitor_results(
                    simulation, program, state, include_recorders=not defer_recorders
                )
                current_monitor = _monitor_vectors(monitor_results, monitor_names)
                monitors_finite = all(
                    np.isfinite(value).all() for value in current_monitor.values()
                )
                change = _relative_monitor_change(current_monitor, previous_monitor)
            if not fields_finite or not np.isfinite(energy) or not monitors_finite:
                reason = "nonfinite"
            else:
                peak_energy = max(peak_energy, energy)
                field_decay = (
                    energy / peak_energy if peak_energy > np.finfo(float).tiny else 0.0
                )
                source_decay = _source_residual(source_activity, current_step)
                source_off = source_decay <= policy.source_decay
                monitor_change = change
                if (
                    source_off
                    and previous_energy is not None
                    and previous_energy > np.finfo(float).tiny
                    and energy > policy.growth_factor * previous_energy
                ):
                    growth_checks += 1
                else:
                    growth_checks = 0
                if growth_checks >= policy.growth_checks:
                    reason = "diverged"
                else:
                    eligible = source_off and current_step >= policy.min_steps
                    energy_stable = (
                        policy.field_decay == 0.0 or field_decay <= policy.field_decay
                    )
                    monitor_stable = not use_monitor or (
                        monitor_change is not None
                        and monitor_tolerance is not None
                        and monitor_change <= monitor_tolerance
                    )
                    successful_checks = (
                        successful_checks + 1
                        if eligible and energy_stable and monitor_stable
                        else 0
                    )
                    if successful_checks >= policy.consecutive_checks:
                        reason = "converged"

            if progress_callback is not None:
                progress_callback(
                    RunProgress(
                        step=current_step,
                        total_steps=int(simulation.num_steps),
                        time=float(state.t),
                        elapsed=perf_counter() - wall_start,
                        field_decay=field_decay,
                        monitor_change=monitor_change if use_monitor else None,
                        source_decay=source_decay,
                        energy=energy,
                        consecutive_checks=successful_checks,
                    )
                )

            if reason != "time_limit":
                break

            previous_energy = energy
            previous_monitor = current_monitor
    finally:
        if progress:
            _finish_inline_progress()

    if monitor_session is not None and int(state.current_step) > 0:
        state = monitor_session._final_observations()
        options = (
            _native._recording_result_options()
            if defer_recorders and _native is not None
            else {}
        )
        monitor_results = _decode_monitor_results(simulation, program, state, **options)
    if monitor_results is None:
        raise RuntimeError("Automatic termination executed no simulation steps.")
    if _native is not None and defer_recorders and monitor_session is None:
        state = _native._final_observations()
        monitor_results = _decode_monitor_results(
            simulation, program, state, **_native._recording_result_options()
        )
    report = RunTermination(
        reason=reason,
        steps=int(state.current_step),
        time=float(state.t),
        converged=reason == "converged",
        field_decay=field_decay,
        monitor_change=monitor_change if use_monitor else None,
        source_decay=source_decay,
        energy=energy,
        peak_energy=peak_energy,
        max_field=max_field,
        consecutive_checks=successful_checks,
    )
    if reason == "converged":
        monitor_results = _complete_converged_dft_weights(
            monitor_results, simulation, first_program
        )
    results = SimulationResults.from_run(
        simulation,
        runtime_fields=program.grid,
        monitor_results=monitor_results,
        completed_steps=int(state.current_step)
        if reason == "wall_time_limit"
        else None,
        store_full_materials=store_full_materials,
        source_launch_powers=_compiled_source_launch_powers(
            program, len(simulation.sources)
        ),
    )
    stats = (
        _performance_for(
            first_program, runtime_s=runtime_s, steps=int(state.current_step)
        )
        if performance
        else None
    )
    results = replace(results, termination=report, performance=stats)
    if _native is None:
        object.__setattr__(
            results, "_cuda_plan", _execution_report(program, donate_state=True)
        )
    if stats is not None:
        _print_performance(stats)
    return results


_init_persistent_cache()
