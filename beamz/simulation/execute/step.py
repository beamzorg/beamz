"""Inject sources and advance a single Yee timestep."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from beamz.devices.sources.compiler import (
    BatchedSlabGroup,
    CompiledSourceSpec,
    batch_slab_specs,
)
from beamz.lattice import _FIELD_COMPONENTS
from beamz.simulation.compile.physics import kernels as update_runtime
from beamz.simulation.execute.sharding import sources as distributed_sources
from beamz.simulation.model import SimulationState, UpdateCoefficients
from beamz.simulation.results import observe as monitor_runtime

# Magnetic and electric injections follow the phase used for normalization.
SOURCE_PHASE_COMPONENTS = {
    phase: _FIELD_COMPONENTS[3:] if phase == "h" else _FIELD_COMPONENTS[:3]
    for phase in ("pre_e", "h", "e")
}
SourceBatchMap = dict[
    tuple[str, str], tuple[BatchedSlabGroup | None, tuple[CompiledSourceSpec, ...]]
]


def compiled_source_batches(
    source_specs: tuple[CompiledSourceSpec, ...],
) -> SourceBatchMap:
    # Apply sources in their scheduled leapfrog phase so amplitude normalization
    # matches field time.
    groups = defaultdict(list)
    for spec in source_specs:
        groups[spec.timing, spec.component].append(spec)
    return {
        (phase, name): batch_slab_specs(tuple(groups[phase, name]))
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

    def patch(i: Any) -> jnp.ndarray:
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
    state, boundary, timing, *, kernel_owns_pec=False, known_fields=None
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
        )
    if known_fields is not None:
        values = tuple(
            _known_primal(value, getattr(known_fields, name))
            for name, value in zip(names, values, strict=True)
        )
    return state._replace(**dict(zip(names, values, strict=True)))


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
    from beamz.simulation.compile.physics import dispersion as media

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
        state = constrain_phase(state, ctx.boundary, "pre_e")
    dispersion = program.dispersion
    anisotropic = getattr(dispersion, "anisotropic", None)
    if anisotropic is not None:
        from beamz.simulation.compile.physics import anisotropic as tensor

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
    return state._replace(t=t_phys, current_step=next_step)
