"""Lower fused 3D Yee phases to the optional BeamZ CUDA typed FFI targets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import combinations
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from beamz.simulation import _cuda_abi as abi
from beamz.simulation.backend import CUDA_ABI_VERSION
from beamz.simulation.cuda.engine._contracts import (
    _DFT,
    _FIELDS,
    _fields,
    _graph_updates,
)
from beamz.simulation.kernels import phase_inputs as _phase_inputs
from beamz.simulation.kernels import phase_materials as _phase_materials
from beamz.simulation.kernels import replace_phase as _replace_phase
from beamz.simulation.model import SimulationState

_PHASE_H = 0
_PHASE_E = 1
_COMPONENT_CODE = {name: index for index, name in enumerate(("Hx", "Hy", "Hz"))}
_COMPONENT_CODE.update({name: index for index, name in enumerate(("Ex", "Ey", "Ez"))})
_EMPTY = np.empty((0,), dtype=np.float32)
_EMPTY_SOURCE_GROUP = (
    np.zeros((0, 1, 1, 1), dtype=np.float32),
    np.zeros((0, 1), dtype=np.float32),
    np.zeros((0, 3), dtype=np.int32),
)
_METRIC_KIND_CODE = {
    "isotropic_uniform": 0,
    "axis_uniform": 1,
    "rectilinear": 2,
}

_FIELD_COUNT = abi.FIELD_COUNT
_CPML_TERM_COUNT = abi.CPML_TERM_COUNT
_SOURCE_GROUP_COUNT = abi.SOURCE_GROUP_COUNT


@dataclass(frozen=True, slots=True)
class NativeSchedulePlan:
    """Validated compilation-time choices consumed by the native program ABI.

    The native launcher revalidates these capability bits against decoded buffer
    shapes before capture.  Keeping the decision here prevents Python, FFI
    decoding, program scheduling, and leaf kernels from independently guessing
    which specialization is sound.
    """

    layout: int
    flags: int
    monitor_count: int = 0
    coincident_source_group_mask: int = 0
    disjoint_source_group_mask: int = 0
    logical_shape: tuple[int, int, int] = (0, 0, 0)
    temporal_steps: int = 1

    @property
    def uses_temporal_fields(self) -> bool:
        return bool(self.flags & abi.NATIVE_SCHEDULE_TEMPORAL)


def _metallic_edge_mask(edges: frozenset[str]) -> int:
    order = ("front", "back", "bottom", "top", "left", "right")
    return sum(1 << index for index, name in enumerate(order) if name in edges)


def _slab_thickness(terms) -> int:
    """Only a shared symmetric thickness can bypass per-term slab descriptors."""
    width = int(terms[0].slab.low) if terms else 0
    if width > 0 and all(
        int(term.slab.low) == width == int(term.slab.high) for term in terms
    ):
        return width
    return 0


def _boundary_code(edges: frozenset[str], terms=()) -> int:
    return _metallic_edge_mask(edges) | (_slab_thickness(terms) << 8)


def _uniform_cpml_thickness(ctx) -> int:
    cpml = ctx.boundary.cpml
    return _slab_thickness((*cpml.h_terms, *cpml.e_terms))


def _term_metadata(terms) -> jnp.ndarray:
    return jnp.asarray(
        [
            (
                _COMPONENT_CODE[term.component],
                int(term.axis),
                int(term.slab.low),
                int(term.slab.high),
                1 if float(term.sign) > 0.0 else -1,
            )
            for term in terms
        ],
        dtype=jnp.int32,
    ).reshape((len(terms), 5))


def _cpml_parameters(terms):
    return (
        _term_metadata(terms),
        *(value for term in terms for value in (term.a, term.b, term.inv_kappa)),
    )


def _shape(value):
    return jax.ShapeDtypeStruct(value.shape, value.dtype)


def _ffi_call(target, result_values, aliases):
    return jax.ffi.ffi_call(
        target,
        tuple(_shape(value) for value in result_values),
        input_output_aliases=aliases,
        vmap_method="sequential",
    )


def _program_target(ctx):
    """Allow an explicitly registered compiler component on one immutable plan."""
    return getattr(ctx.config, "cuda_program_target", None) or abi.CUDA_PROGRAM_TARGET


@jax.tree_util.register_static
@dataclass(frozen=True)
class _GradientMask:
    bits: int


def _phase_with_vjp(arguments, result_values, attributes):
    """Keep primal buffers immutable and transpose the native phase on CUDA."""
    for index, value in enumerate(arguments):
        if index != 12 and value.dtype != jnp.float32:
            raise ValueError(
                "CUDA autodiff requires dense float32 fields, coefficients, and CPML state"
            )
    forward = _ffi_call(abi.CUDA_STREAMED_TARGET, result_values, {})

    @jax.custom_vjp
    def phase_call(*inputs):
        return tuple(forward(*inputs, **attributes))

    def phase_forward(*inputs):
        values = tuple(primal.value for primal in inputs)
        mask = sum(
            1 << i for i, primal in enumerate(inputs) if i != 12 and primal.perturbed
        )
        # Field/psi cotangents depend on the coefficients and output cotangents,
        # not on old fields. Save primal arrays only for coefficient derivatives
        # that actually need them. Empty slots let the adjoint decoder recover
        # unused Yee/psi shapes from cotangents without full-sized zero arrays.
        nterms = int(attributes["nterms"])
        needed = [True] * len(values)

        def active(index):
            return bool(mask & (1 << index))

        for component in range(3):
            needed[component] = active(6 + component)
            needed[3 + component] = False
        for term, (source, axis) in enumerate(
            zip((2, 1, 0, 2, 1, 0), (1, 0, 0, 2, 2, 1), strict=True)
        ):
            component, base = term // 2, 13 + 3 * term
            raw_needed = active(9 + component) or (
                int(attributes["metric_kind"]) != 0 and active(13 + 4 * nterms + axis)
            )
            if nterms:
                raw_needed |= active(base) or active(base + 2)
                needed[13 + 3 * nterms + term] = active(9 + component) or active(
                    base + 1
                )
            needed[3 + source] |= raw_needed
        residuals = tuple(
            value if save else _EMPTY
            for value, save in zip(values, needed, strict=True)
        )
        return tuple(forward(*values, **attributes)), (residuals, _GradientMask(mask))

    def phase_backward(residuals, cotangents):
        inputs, mask = residuals
        # Keep the diagonal target-field transpose visible to XLA. In lossless
        # media this becomes an identity, allowing scan to reuse the cotangent
        # instead of allocating/copying three new native output grids per phase.
        native_mask = mask.bits & ~7
        # Fixed coefficients have zero Jacobian columns. Do not allocate or
        # compute their often highly contended broadcast reductions on CUDA.
        gradient_values = tuple(
            value if native_mask & (1 << i) else _EMPTY
            for i, value in enumerate(arguments)
            if i != 12
        )
        backward = _ffi_call(abi.CUDA_ADJOINT_TARGET, gradient_values, {})
        cotangents = tuple(
            jnp.zeros(value.shape, value.dtype)
            if isinstance(g, jax.custom_derivatives.SymbolicZero)
            else g
            for g, value in zip(cotangents, result_values, strict=True)
        )
        gradients = iter(
            backward(
                *inputs, *cotangents, gradient_mask=np.int64(native_mask), **attributes
            )
        )
        result = []
        for i in range(len(inputs)):
            if i == 12:
                result.append(None)
            elif i < 3:
                _discard(gradients)
                result.append(
                    _target_cotangent(cotangents[i], inputs[6 + i], i, attributes)
                    if mask.bits & (1 << i)
                    else None
                )
            else:
                result.append(
                    next(gradients) if native_mask & (1 << i) else _discard(gradients)
                )
        return tuple(result)

    phase_call.defvjp(phase_forward, phase_backward, symbolic_zeros=True)
    return phase_call(*arguments)


def _dft_phase_steps(packed_monitors, steps):
    # Limit the three workspaces to 3 MiB in total and fit CUDA grid.z.
    monitors, frequencies = packed_monitors[2].shape
    return steps if steps <= 65535 and steps * monitors * frequencies <= 262144 else 1


def reverse_material_step(
    cotangent,
    known_h,
    old_psi_e,
    ctx,
    coeffs,
    gradients,
    axes,
    psi_banks,
    iteration,
    *,
    packed_monitors=None,
    observation_origin=None,
    observation_step_offset=None,
    batch_dft_phases=False,
    saved_curl=False,
    old_e=(),
):
    """Transpose one step or an entire taped checkpoint through the same kernels.

    Source profiles, clocks, CPML coefficients, and metrics are fixed on this
    specialization. The generic VJP remains available for those trainable leaves.
    """
    h_terms, e_terms = ctx.boundary.cpml.h_terms, ctx.boundary.cpml.e_terms
    nterms = len(h_terms)
    if len(e_terms) != nterms or nterms not in (0, 6):
        raise ValueError(
            "The native material transpose requires matching H/E CPML plans"
        )
    fields = tuple(
        getattr(cotangent, name) for name in ("ex", "ey", "ez", "hx", "hy", "hz")
    )
    sources = tuple(getattr(coeffs, f"e_source_{axis}") for axis in "xyz")
    arguments = (
        *_phase_materials(coeffs, _PHASE_H),
        *_phase_materials(coeffs, _PHASE_E),
        *_cpml_parameters(h_terms),
        *_cpml_parameters(e_terms),
        *_phase_metrics(ctx, _PHASE_H),
        *_phase_metrics(ctx, _PHASE_E),
        *known_h,
        *old_psi_e,
        *fields,
        *psi_banks,
        *gradients[:3],
        iteration,
    )
    cotangent_start = 23 + 7 * nterms
    material_start = 6 + 2 * nterms
    accumulated_start = cotangent_start + 6 + 2 * nterms
    results = (
        *fields,
        *psi_banks,
        *(
            source if active else _EMPTY
            for source, active in zip(sources, axes, strict=True)
        ),
        *fields[3:],
    )
    aliases = {cotangent_start + index: index for index in range(6 + 2 * nterms)}
    aliases.update(
        {
            accumulated_start + index: material_start + index
            for index, active in enumerate(axes)
            if active
        }
    )
    if old_e:
        decay_gradients = gradients[3:]
        decay_out = len(results)
        aliases.update({len(arguments) + 3 + c: decay_out + c for c in range(3)})
        arguments += (*old_e, *decay_gradients)
        results += decay_gradients
    if packed_monitors is not None:
        arguments += (
            *packed_monitors,
            cotangent.dft_vec_re,
            cotangent.dft_vec_im,
            cotangent.dft_weight_sum,
            observation_origin,
            cotangent.current_step,
            observation_step_offset,
        )
        monitors, frequencies = packed_monitors[2].shape
        steps = (
            _dft_phase_steps(packed_monitors, iteration.size) if batch_dft_phases else 1
        )
        phase = jax.ShapeDtypeStruct((monitors * steps, frequencies), jnp.float32)
        results += (phase,) * 3
    call = _ffi_call(abi.CUDA_MATERIAL_ADJOINT_TARGET, results, aliases)
    outputs = call(
        *arguments,
        abi_version=np.int32(CUDA_ABI_VERSION),
        cuda_flags=np.int32(ctx.config.cuda_flags),
        nterms=np.int32(nterms),
        dt=np.float32(ctx.dt),
        resolution=np.float32(ctx.resolution),
        boundary_code_h=np.int32(
            _boundary_code(ctx.boundary.cpml.metallic_edges, h_terms)
        ),
        boundary_code_e=np.int32(
            _boundary_code(ctx.boundary.cpml.metallic_edges, e_terms)
        ),
        metric_kind=_metric_kind_code(ctx),
        e_gradient_mask=np.int32(
            sum(1 << index for index, active in enumerate(axes) if active)
            | (8 if saved_curl else 0)
            | (16 if old_e else 0)
        ),
    )
    state = cotangent._replace(
        **dict(zip(("ex", "ey", "ez", "hx", "hy", "hz"), outputs[:6], strict=True)),
        cpml_psi_h_terms=cotangent.cpml_psi_h_terms,
        cpml_psi_e_terms=cotangent.cpml_psi_e_terms,
    )
    material = tuple(outputs[material_start : material_start + 3])
    if old_e:
        material += tuple(outputs[decay_out : decay_out + 3])
    result = (state, material, tuple(outputs[6 : 6 + 2 * nterms]))
    return result


def _discard(values):
    next(values)
    return None


def _target_cotangent(cotangent, decay, component, attributes):
    phase, edges = int(attributes["phase"]), int(attributes["boundary_code"]) & 63
    normal = 2 - component
    for axis, size in enumerate(cotangent.shape):
        if (phase == _PHASE_H) != (axis == normal):
            continue
        low, high = edges & (1 << (2 * axis)), edges & (1 << (2 * axis + 1))
        if low or high:
            coordinate = jnp.arange(size).reshape(
                tuple(size if a == axis else 1 for a in range(3))
            )
            mask = ((coordinate == 0) & bool(low)) | (
                (coordinate == size - 1) & bool(high)
            )
            cotangent = jnp.where(mask, jnp.float32(0), cotangent)
    return decay * cotangent


def _phase_metrics(ctx, phase: int):
    """Return CUDA-axis-ordered derivative metrics for one Yee phase."""
    metrics = ctx.metrics
    if phase == _PHASE_H:
        return (metrics.e_to_h_z, metrics.e_to_h_y, metrics.e_to_h_x)
    return (metrics.h_to_e_z, metrics.h_to_e_y, metrics.h_to_e_x)


def _metric_kind_code(ctx) -> np.int32:
    try:
        return np.int32(_METRIC_KIND_CODE[ctx.config.metric_kind])
    except KeyError as exc:
        raise ValueError(
            f"Unsupported CUDA derivative metric kind: {ctx.config.metric_kind!r}"
        ) from exc


def _program_attributes(ctx, nsteps: int, plan: NativeSchedulePlan):
    return {
        "abi_version": np.int32(CUDA_ABI_VERSION),
        "cuda_flags": np.int32(ctx.config.cuda_flags),
        "graph_cache_capacity": np.int32(ctx.config.cuda_graph_cache_capacity),
        "nsteps": np.int32(nsteps),
        "dt": np.float32(ctx.dt),
        "resolution": np.float32(ctx.resolution),
        "boundary_code": np.int32(
            _boundary_code(
                ctx.boundary.cpml.metallic_edges,
                (*ctx.boundary.cpml.h_terms, *ctx.boundary.cpml.e_terms),
            )
        ),
        "metric_kind": _metric_kind_code(ctx),
        "program_layout": np.int32(plan.layout),
        "cpml_enabled": np.int32(ctx.boundary.cpml.enabled),
        "monitor_count": np.int32(plan.monitor_count),
        "coincident_source_group_mask": np.int32(plan.coincident_source_group_mask),
        "disjoint_source_group_mask": np.int32(plan.disjoint_source_group_mask),
        "schedule_flags": np.int32(plan.flags),
        "logical_z": np.int32(plan.logical_shape[0]),
        "logical_y": np.int32(plan.logical_shape[1]),
        "logical_x": np.int32(plan.logical_shape[2]),
        "temporal_steps": np.int32(plan.temporal_steps),
    }


def _ffi_phase(
    target: str,
    phase: int,
    targets,
    sources,
    materials,
    terms,
    psi_terms,
    metrics,
    *,
    metric_kind,
    dt,
    resolution,
    cuda_flags,
    metallic_edges,
    differentiable=False,
    shard_geometry=None,
    shard_halos=(),
    tensor_payload=None,
):
    if len(terms) != len(psi_terms):
        raise ValueError(
            "CUDA CPML terms and recurrence buffers must have equal length"
        )
    if terms and len(terms) != 6:
        raise ValueError("3D CUDA CPML requires exactly six derivative terms per phase")
    arguments = (
        *targets,
        *sources,
        *materials,
        *_cpml_parameters(terms),
        *psi_terms,
        *metrics,
        *((shard_geometry,) if shard_geometry is not None else ()),
        *shard_halos,
    )
    psi_start = 13 + 3 * len(terms)
    aliases = {0: 0, 1: 1, 2: 2}
    aliases.update({psi_start + index: 3 + index for index in range(len(psi_terms))})
    attributes = dict(
        abi_version=np.int32(CUDA_ABI_VERSION),
        cuda_flags=np.int32(cuda_flags),
        phase=np.int32(phase),
        nterms=np.int32(len(terms)),
        dt=np.float32(dt),
        resolution=np.float32(resolution),
        boundary_code=np.int32(_boundary_code(metallic_edges, terms)),
        metric_kind=np.int32(metric_kind),
    )
    if differentiable:
        return _phase_with_vjp(arguments, (*targets, *psi_terms), attributes)
    results = (*targets, *psi_terms)
    if tensor_payload is not None:
        from beamz.simulation.cuda.storage.tensor import append_io

        arguments, results, aliases = append_io(
            arguments, results, aliases, tensor_payload
        )
    call = _ffi_call(target, results, aliases)
    outputs = call(*arguments, **attributes)
    return tuple(outputs[: 3 + len(terms)])


def _update_phase(state, ctx, coeffs, phase):
    tensor_payload = None
    if phase == _PHASE_E and coeffs.e_inverse_offdiagonal.size:
        from beamz.simulation.cuda.storage.tensor import coefficients, payload

        tensor_payload = payload(ctx, coeffs)
        coeffs = coefficients(ctx, coeffs)
    outputs = _ffi_phase(
        abi.CUDA_STREAMED_TARGET,
        phase,
        *_phase_inputs(state, ctx, coeffs, phase),
        _phase_metrics(ctx, phase),
        metric_kind=_metric_kind_code(ctx),
        dt=ctx.dt,
        resolution=ctx.resolution,
        cuda_flags=ctx.config.cuda_flags,
        metallic_edges=ctx.boundary.cpml.metallic_edges,
        differentiable=ctx.differentiable,
        tensor_payload=tensor_payload,
    )
    return _replace_phase(state, phase, outputs[:3], outputs[3:])


def update_h(state, ctx, coeffs) -> SimulationState:
    """Advance the three magnetic fields and optional CPML memory on CUDA."""
    return _update_phase(state, ctx, coeffs, _PHASE_H)


def update_e(state, ctx, coeffs) -> SimulationState:
    """Advance the three electric fields and optional CPML memory on CUDA."""
    return _update_phase(state, ctx, coeffs, _PHASE_E)


def _graph_io(state, ctx, coeffs, plan: NativeSchedulePlan | None = None):
    """Pack Yee inputs and derive result shapes and aliases from their bank order."""
    cpml = ctx.boundary.cpml
    temporal_steps = plan.temporal_steps if plan and plan.uses_temporal_fields else 0
    fields = _fields(state)
    if temporal_steps and cpml.enabled:
        py, px = _field_padding(ctx)
        if px > 1:
            fields = tuple(
                jnp.pad(
                    value,
                    ((0, 0), (0, -value.shape[1] % py), (0, -value.shape[2] % px)),
                )
                for value in fields
            )
    arguments: list[jax.Array | np.ndarray] = list(fields)
    banks = list(range(_FIELD_COUNT))

    def workspace(values):
        banks.extend(range(len(arguments), len(arguments) + len(values)))
        arguments.extend(jnp.empty_like(value) for value in values)

    if temporal_steps and not cpml.enabled:
        workspace(fields)
    arguments.extend(_phase_materials(coeffs, _PHASE_H))
    if cpml.enabled:
        arguments.extend(_cpml_parameters(cpml.h_terms))
        arguments.extend(state.cpml_psi_h_terms)
    arguments.extend(_phase_materials(coeffs, _PHASE_E))
    if cpml.enabled:
        arguments.extend(_cpml_parameters(cpml.e_terms))
        arguments.extend(state.cpml_psi_e_terms)
    arguments.extend(_phase_metrics(ctx, _PHASE_H))
    arguments.extend(_phase_metrics(ctx, _PHASE_E))
    if cpml.enabled:
        if temporal_steps:
            workspace(fields)
        for start in (abi.CPML_H_PSI_INPUT_OFFSET, abi.CPML_E_PSI_INPUT_OFFSET):
            banks.extend(range(start, start + _CPML_TERM_COUNT))
        if temporal_steps:
            workspace((*state.cpml_psi_h_terms, *state.cpml_psi_e_terms))
            if temporal_steps == 2:
                workspace(fields)
    values = tuple(arguments[index] for index in banks)
    aliases = {source: output for output, source in enumerate(banks)}
    return tuple(arguments), values, aliases


def _field_padding(ctx):
    flags = ctx.config.cuda_flags
    x = (
        64
        if flags & abi.CUDA_FIELD_PAD64
        else 32
        if flags & abi.CUDA_FIELD_PAD32
        else 1
    )
    y = 8 if x > 1 and flags & abi.CUDA_FIELD_PAD_Y8 else 1
    return y, x


def _replace_temporal_cpml_outputs(
    state, outputs, nsteps, temporal_steps=1, cpml_pair=False
):
    field_start = 0 if nsteps % 2 == 0 else _FIELD_COUNT
    if temporal_steps == 2 and nsteps % 4 == 2:
        field_start = 2 * _FIELD_COUNT + 4 * _CPML_TERM_COUNT
    psi_start = 2 * _FIELD_COUNT
    psi_swaps = (
        nsteps // 2 + nsteps % 2 if cpml_pair and temporal_steps == 2 else nsteps
    )
    if psi_swaps % 2:
        psi_start += 2 * _CPML_TERM_COUNT
    fields = tuple(
        value[tuple(slice(0, n) for n in original.shape)]
        for value, original in zip(
            outputs[field_start : field_start + _FIELD_COUNT],
            _fields(state),
            strict=True,
        )
    )
    psi = outputs[psi_start : psi_start + 2 * _CPML_TERM_COUNT]
    return state._replace(**_graph_updates((*fields, *psi)))


def _source_group_arguments(groups, *, clamp_source_tails=False):
    if len(groups) != _SOURCE_GROUP_COUNT:
        raise ValueError("CUDA source graph requires nine phase/component groups")
    arguments = []
    for group in groups:
        if group is None:
            arguments.extend(_EMPTY_SOURCE_GROUP)
            continue
        samples = group.waveforms
        if clamp_source_tails and samples.size and samples.dtype == np.float32:
            samples = np.ascontiguousarray(samples)
            bits = samples.view(np.uint32)
            changes = np.flatnonzero(np.any(bits != bits[:, -1:], axis=0))
            length = int(changes[-1]) + 2 if changes.size else 1
            samples = np.ascontiguousarray(samples[:, :length])
        arguments.extend((group.coeffs, samples, group.starts))
    return tuple(arguments)


def _slab_masks(boxes) -> tuple[int, int]:
    """Prove coincident or pairwise disjoint writes using actual launch extents."""
    coincident = disjoint = 0
    for index, starts, shape in boxes:
        if all(start == starts[0] for start in starts[1:]):
            coincident |= 1 << index
        elif (
            len(shape) == 3
            and all(len(start) == 3 for start in starts)
            and all(
                any(abs(left[axis] - right[axis]) >= shape[axis] for axis in range(3))
                for left, right in combinations(starts, 2)
            )
        ):
            disjoint |= 1 << index
    return coincident, disjoint


def _source_group_masks(groups) -> tuple[int, int]:
    """Only compiler-owned origins can replace atomic writes in a traced graph."""
    return _slab_masks(
        (index, group.starts_tuple, group.coeffs.shape[1:])
        for index, group in enumerate(groups)
        if getattr(group, "starts_tuple", ())
    )


def _packed_ids(value) -> bool:
    return value.ndim in (1, 2) and value.dtype == jnp.int32


def _packed_e_material(coeffs) -> bool:
    pools = (coeffs.e_decay_x, coeffs.e_decay_y, coeffs.e_decay_z)
    return all(pool.ndim == 1 for pool in pools) and all(
        _packed_ids(value)
        for value in (coeffs.e_source_x, coeffs.e_source_y, coeffs.e_source_z)
    )


def _regular_cpml(ctx, coeffs, thickness: int) -> bool:
    """Both the combined queue and alternate bank require scalar H materials."""
    return (
        ctx.boundary.cpml.enabled
        and thickness > 0
        and ctx.config.metric_kind == "isotropic_uniform"
        and all(value.ndim == 0 for value in _phase_materials(coeffs, _PHASE_H))
    )


def _temporal_cpml_fields_supported(
    ctx, coeffs, nsteps: int, state=None, *, regular=None
) -> bool:
    """Prove that a second field bank can preserve the CPML timestep order."""
    if getattr(ctx, "low_memory", False) or nsteps < 2:
        return False
    if regular is None:
        regular = _regular_cpml(ctx, coeffs, _uniform_cpml_thickness(ctx))
    if not regular or not all(
        value.size > 0 and (value.ndim in (0, 3) or _packed_ids(value))
        for value in (coeffs.e_source_x, coeffs.e_source_y, coeffs.e_source_z)
    ):
        return False
    config = ctx.config
    if (
        state is None
        or config.cuda_memory_policy != "auto"
        or config.cuda_storage_axes != (0, 1, 2)
        or config.cuda_flags & abi.CUDA_TEMPORAL_PAIR
        or _field_padding(ctx)[1] > 1
    ):
        return True
    forced = os.environ.get("BEAMZ_CUDA_CPML_CORE_FUSION")
    if forced in ("0", "1"):
        return forced == "1"
    shape = tuple(map(min, state.ex.shape, state.ey.shape, state.ez.shape))
    return (
        shape[2] >= abi.CPML_FUSION_MIN_WIDTH
        and prod(shape) >= abi.CPML_FUSION_MIN_CELLS
    )


def _temporal_yee_supported(ctx, coeffs, nsteps: int) -> bool:
    """Prove that the frozen-field Yee kernel supports this material layout."""
    if (
        getattr(ctx, "low_memory", False)
        or nsteps < 4
        or _metallic_edge_mask(ctx.boundary.cpml.metallic_edges) != 63
    ):
        return False
    # The frozen-field layout supports scalar damping only; dense damping uses
    # the general schedule so conductive media retain correct field updates.
    return all(
        getattr(coeffs, f"{phase}_{kind}_{axis}").ndim
        in ((0,) if kind == "decay" else (0, 3))
        for phase in "he"
        for kind in ("decay", "source")
        for axis in "xyz"
    )


def _native_schedule_flags(
    ctx,
    coeffs,
    *,
    sources=False,
    monitors=0,
    temporal=False,
    combined=False,
    thickness=None,
):
    if thickness is None:
        thickness = _uniform_cpml_thickness(ctx)
    flags = 0
    if ctx.boundary.cpml.enabled:
        flags |= abi.NATIVE_SCHEDULE_CPML
    if temporal:
        flags |= abi.NATIVE_SCHEDULE_TEMPORAL
    if thickness > 0:
        flags |= abi.NATIVE_SCHEDULE_UNIFORM_CPML
    if _packed_e_material(coeffs):
        flags |= abi.NATIVE_SCHEDULE_PACKED_MATERIAL
    if combined:
        flags |= abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE
    if sources:
        flags |= abi.NATIVE_SCHEDULE_SOURCES
    if monitors:
        flags |= abi.NATIVE_SCHEDULE_MONITORS
    if ctx.config.cuda_flags & abi.CUDA_GRAPH_CACHE:
        flags |= abi.NATIVE_SCHEDULE_GRAPH_CACHE
    return flags


def _mstep_attributes(
    ctx, coeffs, steps, count, masks, *, ownership=True, packed_material=False
):
    """Use the same ownership packet for native sessions and traced mstep calls."""
    flags = 0
    if ownership:
        flags = _native_schedule_flags(ctx, coeffs, sources=True, monitors=count)
        if packed_material:
            flags |= abi.NATIVE_SCHEDULE_PACKED_MATERIAL
    coincident, disjoint = masks
    plan = NativeSchedulePlan(
        layout=abi.PROGRAM_LAYOUT_YEE_IN_PLACE,
        flags=flags,
        monitor_count=count,
        coincident_source_group_mask=coincident,
        disjoint_source_group_mask=disjoint,
        temporal_steps=2 if ownership else 1,
    )
    return _program_attributes(ctx, steps, plan)


def _native_schedule_plan(
    state,
    ctx,
    coeffs,
    nsteps: int,
    *,
    kind: str,
    groups=(),
    monitor_count: int = 0,
) -> NativeSchedulePlan:
    """Choose every native fast path once and serialize that proof through FFI."""
    thickness = _uniform_cpml_thickness(ctx)
    regular = kind != "tensor" and _regular_cpml(ctx, coeffs, thickness)
    combined = (
        regular
        and min(*state.hx.shape, *state.hy.shape, *state.hz.shape) > 2 * thickness
    )
    temporal_cpml = _temporal_cpml_fields_supported(
        ctx, coeffs, nsteps, state, regular=regular
    )
    if kind == "steps" and not temporal_cpml:
        if ctx.boundary.cpml.enabled:
            layout = abi.PROGRAM_LAYOUT_CPML_IN_PLACE
        elif _temporal_yee_supported(ctx, coeffs, nsteps):
            layout = abi.PROGRAM_LAYOUT_YEE_TEMPORAL
        else:
            layout = abi.PROGRAM_LAYOUT_YEE_IN_PLACE
    elif kind in {"steps", "source"}:
        layout = (
            abi.PROGRAM_LAYOUT_SOURCE_TEMPORAL_CPML
            if temporal_cpml
            else abi.PROGRAM_LAYOUT_SOURCE_IN_PLACE
        )
    elif kind in {"monitor", "tensor"}:
        layout = (
            abi.PROGRAM_LAYOUT_MONITOR_TEMPORAL_CPML
            if temporal_cpml
            else abi.PROGRAM_LAYOUT_MONITOR_IN_PLACE
        )
    else:
        raise ValueError(f"unknown native schedule family: {kind!r}")

    flags = _native_schedule_flags(
        ctx,
        coeffs,
        sources=kind != "steps" or temporal_cpml,
        monitors=monitor_count,
        temporal=temporal_cpml or layout == abi.PROGRAM_LAYOUT_YEE_TEMPORAL,
        combined=combined,
        thickness=thickness,
    )
    coincident, disjoint = _source_group_masks(groups)
    logical_shape = (0, 0, 0)
    paired = False
    if temporal_cpml:
        shape = (state.hx.shape[0], state.hx.shape[1], state.hy.shape[2])
        if _field_padding(ctx)[1] > 1:
            logical_shape = shape
        paired = (
            combined
            and ctx.config.cuda_flags & abi.CUDA_TEMPORAL_PAIR
            and all(group is None for group in groups[:3])
            and min(shape) > 2 * (thickness + 2)
        )
    return NativeSchedulePlan(
        layout=layout,
        flags=flags,
        monitor_count=monitor_count,
        coincident_source_group_mask=coincident,
        disjoint_source_group_mask=disjoint,
        logical_shape=logical_shape,
        temporal_steps=2 if paired else 1,
    )


def run_steps(state, ctx, coeffs, nsteps: int) -> SimulationState:
    """Advance a source-free, monitor-free Yee run through one CUDA FFI call."""
    return run_program_steps(state, ctx, coeffs, None, None, nsteps)


def run_source_group_steps(state, ctx, coeffs, groups, nsteps: int) -> SimulationState:
    """Advance packed slab-source groups in every leapfrog phase on CUDA."""
    return run_program_steps(state, ctx, coeffs, groups, None, nsteps)


def replay_source_group_steps(
    state, ctx, coeffs, groups, nsteps, *, record_curl=False, record_decay=False
):
    """Write the material-adjoint tape directly from the shared CUDA step."""
    arguments, state_results, state_aliases = _graph_io(state, ctx, coeffs)
    inputs = (*arguments, *_source_group_arguments(groups), state.current_step)
    # A taped checkpoint replays the ordinary one-step transition; the time
    # dimension of the tape does not change the physical field-bank layout.
    plan = _native_schedule_plan(state, ctx, coeffs, 1, kind="source", groups=groups)
    if record_curl:
        tape = tuple(
            jax.ShapeDtypeStruct((nsteps, *value.shape), value.dtype)
            for value in (state.ex, state.ey, state.ez)
        )
        outputs = _ffi_call(
            _program_target(ctx),
            (*state_results, *(tape * (2 if record_decay else 1))),
            state_aliases,
        )(*inputs, **_program_attributes(ctx, nsteps, plan))
        start = len(state_results)
        return (
            outputs[start : start + 3],
            (_EMPTY,) * len(state.cpml_psi_e_terms),
            outputs[start + 3 :],
        )
    # In the replay packet, only E fields and magnetic CPML are writable
    # scratch. H fields and electric CPML write directly into their tapes.
    scratch_positions = {
        3: 0,
        4: 1,
        5: 2,
        **{6 + term: 3 + term for term in range(len(state.cpml_psi_h_terms))},
    }
    aliases = {
        src: scratch_positions[dst]
        for src, dst in state_aliases.items()
        if dst in scratch_positions
    }
    scratch = (
        state.ex,
        state.ey,
        state.ez,
        *state.cpml_psi_h_terms,
    )
    saved = (state.hx, state.hy, state.hz, *state.cpml_psi_e_terms)
    tape = tuple(
        jax.ShapeDtypeStruct((nsteps, *value.shape), value.dtype) for value in saved
    )
    outputs = _ffi_call(_program_target(ctx), (*scratch, *tape), aliases)(
        *inputs,
        **_program_attributes(ctx, nsteps, plan),
    )
    first = len(scratch)
    return outputs[first : first + 3], outputs[first + 3 :], ()


def _host_monitor_gathers(monitors, max_points, neighbors, *, ragged):
    """Pack static gather rows directly into their final host upload buffers."""
    dense_rows = len(monitors) * 6 * max_points
    header_rows = (len(monitors) * 6 + neighbors - 1) // neighbors
    active = tuple(np.asarray(m.dft_component_mask) > 0 for m in monitors)
    rows = header_rows + sum(
        int(np.count_nonzero(mask)) * monitor.dft_point_count
        for monitor, mask in zip(monitors, active, strict=True)
    )
    ragged = ragged and rows * 4 < dense_rows * 3
    shape = (rows, neighbors) if ragged else (len(monitors), 6, max_points, neighbors)
    indices = np.full(shape, -1, dtype=np.int32)
    weights = np.zeros(shape, dtype=np.float32)
    if ragged:
        offsets = indices.ravel()[: len(monitors) * 6].reshape(-1, 6)
        offsets.fill(-1)
    start = header_rows
    for m, monitor in enumerate(monitors):
        for c, (source, weight) in enumerate(
            zip(monitor.dft_flat_idx, monitor.dft_weights, strict=True)
        ):
            if ragged:
                if not active[m][c] or not monitor.dft_point_count:
                    continue
                if source.shape[0] != monitor.dft_point_count:
                    raise ValueError(
                        "Ragged DFT gather does not cover its monitor points"
                    )
                offsets[m, c] = start
                target = slice(start, start + source.shape[0])
                index_rows, weight_rows = indices[target], weights[target]
                start = target.stop
            else:
                index_rows, weight_rows = indices[m, c], weights[m, c]
            index_rows[: source.shape[0], : source.shape[1]] = source
            weight_rows[: weight.shape[0], : weight.shape[1]] = weight
    return indices, weights


def pack_dft_monitors(monitors, *, host=False, ragged=False):
    """Pack DFT gather plans with offsets into ragged accumulator arenas."""
    if not monitors:
        raise ValueError("CUDA DFT graph requires at least one monitor")
    if any(
        np.any(np.asarray(indices) > np.iinfo(np.int32).max)
        for monitor in monitors
        for indices in monitor.dft_flat_idx
    ):
        raise ValueError("Native DFT graph indices exceed int32; use a sharded run")
    max_points = max(int(monitor.dft_point_count) for monitor in monitors)
    max_frequencies = max(int(monitor.freq_count) for monitor in monitors)
    max_neighbors = max(
        int(indices.shape[1])
        for monitor in monitors
        for indices in monitor.dft_flat_idx
    )

    xp = np if host else jnp

    if host:
        indices, weights = _host_monitor_gathers(
            monitors, max_points, max_neighbors, ragged=ragged
        )
    else:

        def gather_rows(attribute, dtype):
            return jnp.stack(
                tuple(
                    jnp.stack(
                        tuple(
                            jnp.pad(
                                value,
                                (
                                    (0, max_points - value.shape[0]),
                                    (0, max_neighbors - value.shape[1]),
                                ),
                            )
                            for value in getattr(monitor, attribute)
                        )
                    )
                    for monitor in monitors
                )
            ).astype(dtype, copy=False)

        indices = gather_rows("dft_flat_idx", np.int32)
        weights = gather_rows("dft_weights", np.float32)
    frequencies = xp.stack(
        tuple(
            xp.pad(
                xp.asarray(monitor.freq_hz),
                (0, max_frequencies - monitor.freq_count),
            )
            for monitor in monitors
        )
    ).astype(np.float32, copy=False)

    # A complemented arena offset selects compact storage. Positive mask
    # entries then carry one-based slots while zero still means inactive.
    def component_mask(monitor):
        components = monitor.dft_packed_components
        if components is None:
            return xp.asarray(monitor.dft_component_mask, dtype=np.float32)
        mask = np.zeros(6, dtype=np.float32)
        mask[list(components)] = np.arange(1, len(components) + 1)
        return xp.asarray(mask)

    component_masks = xp.stack(tuple(component_mask(monitor) for monitor in monitors))
    counts = xp.asarray(
        tuple(
            (
                monitor.freq_count,
                monitor.dft_point_count,
                monitor.dft_record_interval,
                monitor.dft_value_offset
                if monitor.dft_packed_components is None
                else ~monitor.dft_value_offset,
                monitor.dft_weight_offset,
            )
            for monitor in monitors
        ),
        dtype=np.int32,
    )
    codes = xp.asarray(
        tuple(
            (monitor.dft_window_code, monitor.dft_normalization_code)
            for monitor in monitors
        ),
        dtype=np.int32,
    )
    windows = xp.asarray(
        tuple(
            (monitor.dft_t_start, monitor.dft_t_end, monitor.dft_length_unit)
            for monitor in monitors
        ),
        dtype=np.float32,
    )
    return (
        indices,
        weights,
        frequencies,
        component_masks,
        counts,
        codes,
        windows,
    )


def _pair_publication_mask(state, packed_monitors):
    """Conservative 16x8x1 map of intermediate fields read by any DFT gather.

    Includes every component and interpolation neighbor, independent of record
    interval/window. Static gather plans let XLA fold this once at compilation.
    Logical coordinates deliberately exclude storage padding.
    """
    fields = (state.ex, state.ey, state.ez, state.hx, state.hy, state.hz)
    nz, ny, nx = (max(field.shape[a] for field in fields) for a in range(3))
    mask = jnp.zeros((nz, (ny + 7) // 8, (nx + 15) // 16), dtype=jnp.int32)
    for component, field in enumerate(fields):
        indices = packed_monitors[0][:, component].reshape(-1)
        z = indices // (field.shape[1] * field.shape[2])
        y = (indices // field.shape[2]) % field.shape[1]
        x = indices % field.shape[2]
        valid = (indices >= 0) & (indices < field.size)
        # Invalid indices are dropped; duplicate updates all write the same 1.
        mask = mask.at[jnp.where(valid, z, nz), y // 8, x // 16].set(1, mode="drop")
    return mask


def _append_inout(arguments, values, aliases, buffers):
    """Append a contiguous bank that is written back in place."""
    aliases = dict(aliases)
    aliases.update(
        {len(arguments) + index: len(values) + index for index in range(len(buffers))}
    )
    return (*arguments, *buffers), (*values, *buffers), aliases


def _monitor_io(
    state,
    packed,
    arguments,
    values,
    aliases,
    *,
    observation_origin,
    observation_step_offset,
    phase_steps=1,
    host=False,
):
    """Lower the common DFT arena, phase workspace and absolute clocks."""
    xp = np if host else jnp
    if packed is None:
        packed = (
            xp.zeros((0, 6, 1, 1), np.int32),
            xp.zeros((0, 6, 1, 1), np.float32),
            xp.zeros((0, 1), np.float32),
            xp.zeros((0, 6), np.float32),
            xp.zeros((0, 5), np.int32),
            xp.zeros((0, 2), np.int32),
            xp.zeros((0, 3), np.float32),
        )
        dft = (xp.zeros((0,), np.float32),) * 3
    else:
        dft = (state.dft_vec_re, state.dft_vec_im, state.dft_weight_sum)
        if any(value.dtype != jnp.float32 for value in dft):
            raise ValueError("CUDA program graph requires float32 DFT accumulators")
    count, frequencies = packed[2].shape
    phase = tuple(
        xp.zeros((max(1, count) * phase_steps, frequencies), np.float32)
        for _ in range(3)
    )
    monitor_start = len(values)
    arguments, values, aliases = _append_inout(
        (*arguments, *packed), values, aliases, (*dft, *phase)
    )
    return (
        (
            *arguments,
            observation_origin,
            state.current_step,
            xp.asarray(observation_step_offset, np.int32),
        ),
        values,
        aliases,
        monitor_start,
        count,
    )


def _replace_dft(state, outputs, start):
    return state._replace(
        **dict(zip(_DFT, outputs[start : start + len(_DFT)], strict=True))
    )


def run_native_steps(
    state,
    ctx,
    coeffs,
    groups,
    packed_monitors,
    nsteps,
    *,
    observation_origin,
    observation_step_offset,
    native_calls=None,
):
    """Dispatch shared CUDA execution, including wrapped storage layouts."""
    if coeffs.e_inverse_offdiagonal.size:
        from beamz.simulation.cuda.storage.tensor import run_steps as program
    else:
        if native_calls is None:
            from beamz.simulation import cuda

            native_calls = (
                cuda.run_steps,
                cuda.run_program_steps,
                cuda.run_source_group_steps,
            )
        ordinary, program, sourced = native_calls
        if packed_monitors is None:
            if any(group is not None for group in groups):
                return sourced(state, ctx, coeffs, groups, nsteps)
            return ordinary(state, ctx, coeffs, nsteps)
    return program(
        state,
        ctx,
        coeffs,
        groups,
        packed_monitors,
        nsteps,
        observation_origin=observation_origin,
        observation_step_offset=observation_step_offset,
    )


def run_program_steps(
    state,
    ctx,
    coeffs,
    groups,
    packed_monitors,
    nsteps: int,
    *,
    observation_origin=None,
    observation_step_offset: int | jax.Array = 0,
    batch_dft_phases=False,
    tensor_payload=None,
) -> SimulationState:
    """Execute one CUDA graph with optional slab sources and vector DFTs."""
    if nsteps < 1:
        raise ValueError("CUDA step count must be positive")
    if tensor_payload is not None:
        kind = "tensor"
    elif packed_monitors is not None:
        kind = "monitor"
    else:
        kind = "source" if groups is not None else "steps"
    count = 0 if packed_monitors is None else int(packed_monitors[2].shape[0])
    plan = _native_schedule_plan(
        state,
        ctx,
        coeffs,
        nsteps,
        kind=kind,
        groups=() if groups is None else groups,
        monitor_count=count,
    )
    arguments, values, aliases = _graph_io(state, ctx, coeffs, plan)
    if plan.flags & abi.NATIVE_SCHEDULE_SOURCES:
        if groups is None:
            groups = (None,) * _SOURCE_GROUP_COUNT
        arguments += _source_group_arguments(groups)
        if kind in {"source", "steps"}:
            arguments += (state.current_step,)
    monitor_start = len(values)
    if kind in {"monitor", "tensor"}:
        phase_steps = plan.temporal_steps
        # The CPML12 traced launcher and the temporal launcher manage their own
        # monitor phase slots.
        if (
            batch_dft_phases
            and not plan.uses_temporal_fields
            and _uniform_cpml_thickness(ctx) != 12
        ):
            phase_steps = _dft_phase_steps(packed_monitors, nsteps)
        arguments, values, aliases, _, _ = _monitor_io(
            state,
            packed_monitors,
            arguments,
            values,
            aliases,
            observation_origin=state.t
            if observation_origin is None
            else observation_origin,
            observation_step_offset=observation_step_offset,
            phase_steps=phase_steps,
        )
        if plan.temporal_steps == 2 and packed_monitors is not None:
            points = int(packed_monitors[0].shape[2])
            values += (jnp.empty((count, 6, points, 2), jnp.float32),)
            arguments += (_pair_publication_mask(state, packed_monitors),)
    if tensor_payload is not None:
        from beamz.simulation.cuda.storage.tensor import append_io

        arguments, values, aliases = append_io(
            arguments, values, aliases, tensor_payload
        )
        target = abi.CUDA_PROGRAM_TARGET
    else:
        target = _program_target(ctx)
    outputs = _ffi_call(target, values, aliases)(
        *arguments, **_program_attributes(ctx, nsteps, plan)
    )
    cpml = ctx.boundary.cpml.enabled
    if cpml and plan.uses_temporal_fields:
        result = _replace_temporal_cpml_outputs(
            state,
            outputs,
            nsteps,
            plan.temporal_steps,
            bool(ctx.config.cuda_flags & abi.CUDA_CPML_PAIR),
        )
    else:
        result = state._replace(**_graph_updates(outputs, cpml=cpml))
    return _replace_dft(result, outputs, monitor_start) if count else result
