"""Lower fused 3D Yee phases to the optional BeamZ CUDA typed FFI targets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import chain, combinations
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from beamz.lattice import CURL_TERMS
from beamz.simulation import _cuda_abi as abi
from beamz.simulation.backend import CUDA_ABI_VERSION
from beamz.simulation.cuda.engine._contracts import (
    _DFT,
    _FIELDS,
    _METRICS,
    _fields,
    _graph_updates,
)
from beamz.simulation.kernels import CompiledStepContext
from beamz.simulation.kernels import phase_inputs as _phase_inputs
from beamz.simulation.kernels import phase_materials as _phase_materials
from beamz.simulation.kernels import replace_phase as _replace_phase
from beamz.simulation.model import SimulationState

_PHASE_H = 0
_PHASE_E = 1
_COMPONENT_CODE = {family + a: i for family in "HE" for i, a in enumerate("xyz")}
_EMPTY = np.empty((0,), dtype=np.float32)
_EMPTY_SOURCE_GROUP = (
    np.zeros((0, 1, 1, 1), dtype=np.float32),
    np.zeros((0, 1), dtype=np.float32),
    np.zeros((0, 3), dtype=np.int32),
)
_FIELD_COUNT = abi.FIELD_COUNT
_FIELD_ORDER = (*_FIELDS[3:], *_FIELDS[:3])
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


def _term_metadata(terms) -> np.ndarray:
    return np.asarray(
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
        dtype=np.int32,
    ).reshape((len(terms), 5))


def _cpml_parameters(terms):
    return (
        _term_metadata(terms),
        *(value for term in terms for value in (term.a, term.b, term.inv_kappa)),
    )


def _ffi_call(target, result_values, aliases):
    return jax.ffi.ffi_call(
        target,
        tuple(jax.ShapeDtypeStruct(v.shape, v.dtype) for v in result_values),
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
    columns = tuple(index for index in range(len(arguments)) if index != 12)
    if any(arguments[index].dtype != jnp.float32 for index in columns):
        raise ValueError(
            "CUDA autodiff requires dense float32 fields, coefficients, and CPML state"
        )
    forward = _ffi_call(abi.CUDA_STREAMED_TARGET, result_values, {})

    @jax.custom_vjp
    def phase_call(*inputs):
        return tuple(forward(*inputs, **attributes))

    def phase_forward(*inputs):
        values = tuple(primal.value for primal in inputs)
        mask = sum(1 << index for index in columns if inputs[index].perturbed)
        # Field/psi cotangents depend on the coefficients and output cotangents,
        # not on old fields. Save primal arrays only for coefficient derivatives
        # that actually need them. Empty slots let the adjoint decoder recover
        # unused Yee/psi shapes from cotangents without full-sized zero arrays.
        nterms = int(attributes["nterms"])

        def active(index):
            return bool(mask & (1 << index))

        needed = [True] * len(values)
        needed[:3] = map(active, range(6, 9))
        needed[3:6] = [False] * 3
        for term, (source, axis) in enumerate(chain.from_iterable(CURL_TERMS)):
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
            arguments[index] if native_mask & (1 << index) else _EMPTY
            for index in columns
        )
        backward = _ffi_call(abi.CUDA_ADJOINT_TARGET, gradient_values, {})
        cotangents = _materialize_cotangents(cotangents)
        outputs = backward(
            *inputs, *cotangents, gradient_mask=np.int64(native_mask), **attributes
        )
        # The integer metadata slot has no adjoint. Restore it before applying
        # the primal mask so indices agree across the Python and native ABIs.
        gradients: list[Any] = list(outputs)
        gradients.insert(12, None)
        for index in range(len(gradients)):
            if not mask.bits & (1 << index):
                gradients[index] = None
            elif index < 3:
                gradients[index] = _target_cotangent(
                    cotangents[index], inputs[6 + index], index, attributes
                )
        return tuple(gradients)

    phase_call.defvjp(phase_forward, phase_backward, symbolic_zeros=True)
    return phase_call(*arguments)


def _dft_phase_steps(packed_monitors, steps):
    # Limit the three workspaces to 3 MiB in total and fit CUDA grid.z.
    monitors, frequencies = packed_monitors[abi.MONITOR_FREQUENCIES_INPUT].shape[:2]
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
    curl_origin=None,
    inplace_h=False,
):
    """Transpose one step or an entire taped checkpoint through the same kernels.

    Source profiles, clocks, CPML coefficients, and metrics are fixed on this
    specialization. The generic VJP remains available for those trainable leaves.
    """
    cpml = ctx.boundary.cpml
    h_terms, e_terms = cpml.h_terms, cpml.e_terms
    nterms = len(h_terms)
    if len(e_terms) != nterms or nterms not in (0, 6):
        raise ValueError(
            "The native material transpose requires matching H/E CPML plans"
        )
    fields = tuple(getattr(cotangent, name) for name in _FIELD_ORDER)
    launch = _Launch(
        [
            *_phase_materials(coeffs, _PHASE_H),
            *_phase_materials(coeffs, _PHASE_E),
            *_cpml_parameters(h_terms),
            *_cpml_parameters(e_terms),
            *_phase_metrics(ctx, _PHASE_H),
            *_phase_metrics(ctx, _PHASE_E),
            *known_h,
            *old_psi_e,
        ],
        [],
    )
    launch.inout(fields)
    psi = launch.inout(psi_banks)
    source = launch.inout(gradients[:3], active=axes)
    launch.banks.extend((_EMPTY,) * 3 if inplace_h else fields[3:])
    launch.arguments.append(iteration)
    decay = slice(0, 0)
    if curl_origin is not None:
        launch.arguments.append(jnp.asarray(curl_origin, jnp.int32))
    if old_e:
        launch.arguments.extend(old_e)
        decay = launch.inout(gradients[3:])
    if packed_monitors is not None:
        _add_monitors(
            launch,
            cotangent,
            packed_monitors,
            observation_origin,
            observation_step_offset,
            phase_steps=_dft_phase_steps(packed_monitors, iteration.size)
            if batch_dft_phases
            else 1,
            adjoint=True,
        )
    edges = cpml.metallic_edges
    gradient_mask = sum(1 << i for i, enabled in enumerate(axes) if enabled)
    attributes = _launch_attributes(
        ctx,
        nterms=nterms,
        boundary_code_h=_boundary_code(edges, h_terms),
        boundary_code_e=_boundary_code(edges, e_terms),
        e_gradient_mask=gradient_mask
        | (8 if saved_curl else 0)
        | (16 if old_e else 0)
        | (32 if curl_origin is not None else 0)
        | (64 if inplace_h else 0),
    )
    outputs = launch.call(abi.CUDA_MATERIAL_ADJOINT_TARGET, attributes)
    state = cotangent._replace(**dict(zip(_FIELD_ORDER, outputs[:6], strict=True)))
    return state, (*outputs[source], *outputs[decay]), tuple(outputs[psi])


def _materialize_cotangents(cotangents: Any) -> Any:
    """Replace symbolic zeros only at the native transpose boundary."""

    def materialize(gradient):
        if isinstance(gradient, jax.custom_derivatives.SymbolicZero):
            aval: Any = gradient.aval
            return jnp.zeros(aval.shape, aval.dtype)
        return gradient

    return jax.tree.map(materialize, cotangents)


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


def _launch_attributes(ctx: CompiledStepContext, **integers: int) -> dict[str, Any]:
    # The physical scales are FP32. Every other scalar in these FFI signatures
    # is int32, including booleans and the metric enum.
    try:
        metric = _METRICS.index(ctx.config.metric_kind)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported CUDA derivative metric kind: {ctx.config.metric_kind!r}"
        ) from exc
    return dict(
        abi_version=np.int32(CUDA_ABI_VERSION),
        cuda_flags=np.int32(ctx.config.cuda_flags),
        dt=np.float32(ctx.dt),
        resolution=np.float32(ctx.resolution),
        metric_kind=np.int32(metric),
        **{key: np.int32(value) for key, value in integers.items()},
    )


def _program_attributes(ctx, nsteps: int, plan: NativeSchedulePlan):
    cpml = ctx.boundary.cpml
    nz, ny, nx = plan.logical_shape
    return _launch_attributes(
        ctx,
        graph_cache_capacity=ctx.config.cuda_graph_cache_capacity,
        nsteps=nsteps,
        boundary_code=_boundary_code(
            cpml.metallic_edges, (*cpml.h_terms, *cpml.e_terms)
        ),
        program_layout=plan.layout,
        cpml_enabled=cpml.enabled,
        monitor_count=plan.monitor_count,
        coincident_source_group_mask=plan.coincident_source_group_mask,
        disjoint_source_group_mask=plan.disjoint_source_group_mask,
        schedule_flags=plan.flags,
        logical_z=nz,
        logical_y=ny,
        logical_x=nx,
        temporal_steps=plan.temporal_steps,
    )


@dataclass(slots=True)
class _Launch:
    """ABI-ordered inputs and output banks: alias indices or fresh buffer prototypes."""

    arguments: list
    banks: list[int | jax.Array | np.ndarray | jax.ShapeDtypeStruct]

    def inout(self, buffers, *, active=None):
        start, output = len(self.arguments), len(self.banks)
        self.arguments.extend(buffers)
        indices = range(start, len(self.arguments))
        if active is None:
            self.banks.extend(indices)
        else:
            self.banks.extend(
                index if enabled else _EMPTY
                for index, enabled in zip(indices, active, strict=True)
            )
        return slice(output, len(self.banks))

    def call(self, target, attributes, *, tensor=None, extra=()):
        if tensor is not None:
            self.arguments.extend(tensor[:-3])
            self.inout(tensor[-3:])
        aliases = {}
        values = list(self.banks)
        for output, bank in enumerate(self.banks):
            if isinstance(bank, int):
                aliases[bank] = output
                values[output] = self.arguments[bank]
        return _ffi_call(target, (*values, *extra), aliases)(
            *self.arguments, **attributes
        )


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
    ctx,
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
    launch = _Launch([], [])
    launch.inout(targets)
    launch.arguments.extend((*sources, *materials, *_cpml_parameters(terms)))
    launch.inout(psi_terms)
    launch.arguments.extend(metrics)
    if shard_geometry is not None:
        launch.arguments.append(shard_geometry)
    launch.arguments.extend(shard_halos)
    attributes = _launch_attributes(
        ctx,
        phase=phase,
        nterms=len(terms),
        boundary_code=_boundary_code(metallic_edges, terms),
    )
    if differentiable:
        return _phase_with_vjp(
            tuple(launch.arguments), (*targets, *psi_terms), attributes
        )
    outputs = launch.call(target, attributes, tensor=tensor_payload)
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
        ctx=ctx,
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
    launch = _Launch(list(fields), list(range(_FIELD_COUNT)))
    arguments = launch.arguments

    def workspace(values):
        launch.inout(jnp.empty_like(value) for value in values)

    if temporal_steps and not cpml.enabled:
        workspace(fields)
    for phase, terms, psi in (
        (_PHASE_H, cpml.h_terms, state.cpml_psi_h_terms),
        (_PHASE_E, cpml.e_terms, state.cpml_psi_e_terms),
    ):
        arguments.extend(_phase_materials(coeffs, phase))
        if cpml.enabled:
            arguments.extend(_cpml_parameters(terms))
            arguments.extend(psi)
    for phase in (_PHASE_H, _PHASE_E):
        arguments.extend(_phase_metrics(ctx, phase))
    if cpml.enabled:
        if temporal_steps:
            workspace(fields)
        for start in (abi.CPML_H_PSI_INPUT_OFFSET, abi.CPML_E_PSI_INPUT_OFFSET):
            launch.banks.extend(range(start, start + _CPML_TERM_COUNT))
        if temporal_steps:
            workspace((*state.cpml_psi_h_terms, *state.cpml_psi_e_terms))
            if temporal_steps == 2:
                workspace(fields)
    return launch


def _field_padding(ctx):
    flags = ctx.config.cuda_flags
    if not flags & (abi.CUDA_FIELD_PAD64 | abi.CUDA_FIELD_PAD32):
        return 1, 1
    return (
        8 if flags & abi.CUDA_FIELD_PAD_Y8 else 1,
        64 if flags & abi.CUDA_FIELD_PAD64 else 32,
    )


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
    material = _phase_materials(coeffs, _PHASE_E)
    return all(pool.ndim == 1 for pool in material[:3]) and all(
        map(_packed_ids, material[3:])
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
    features = (
        (ctx.boundary.cpml.enabled, abi.NATIVE_SCHEDULE_CPML),
        (temporal, abi.NATIVE_SCHEDULE_TEMPORAL),
        (thickness > 0, abi.NATIVE_SCHEDULE_UNIFORM_CPML),
        (_packed_e_material(coeffs), abi.NATIVE_SCHEDULE_PACKED_MATERIAL),
        (combined, abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE),
        (sources, abi.NATIVE_SCHEDULE_SOURCES),
        (monitors, abi.NATIVE_SCHEDULE_MONITORS),
        (ctx.config.cuda_flags & abi.CUDA_GRAPH_CACHE, abi.NATIVE_SCHEDULE_GRAPH_CACHE),
    )
    return sum(bit for enabled, bit in features if enabled)


def _mstep_attributes(ctx, coeffs, steps, count, masks, *, ownership=True):
    """Use the same ownership packet for native sessions and traced mstep calls."""
    flags = 0
    if ownership:
        flags = _native_schedule_flags(ctx, coeffs, sources=True, monitors=count)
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
    if kind in {"monitor", "tensor"}:
        layout = (
            abi.PROGRAM_LAYOUT_MONITOR_TEMPORAL_CPML
            if temporal_cpml
            else abi.PROGRAM_LAYOUT_MONITOR_IN_PLACE
        )
    elif kind not in {"steps", "source"}:
        raise ValueError(f"unknown native schedule family: {kind!r}")
    elif temporal_cpml:
        layout = abi.PROGRAM_LAYOUT_SOURCE_TEMPORAL_CPML
    elif kind == "source":
        layout = abi.PROGRAM_LAYOUT_SOURCE_IN_PLACE
    elif ctx.boundary.cpml.enabled:
        layout = abi.PROGRAM_LAYOUT_CPML_IN_PLACE
    elif _temporal_yee_supported(ctx, coeffs, nsteps):
        layout = abi.PROGRAM_LAYOUT_YEE_TEMPORAL
    else:
        layout = abi.PROGRAM_LAYOUT_YEE_IN_PLACE

    flags = _native_schedule_flags(
        ctx,
        coeffs,
        sources=kind != "steps" or temporal_cpml,
        monitors=monitor_count,
        temporal=temporal_cpml or layout == abi.PROGRAM_LAYOUT_YEE_TEMPORAL,
        combined=combined,
        thickness=thickness,
    )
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
        layout,
        flags,
        monitor_count,
        *_source_group_masks(groups),
        logical_shape=logical_shape,
        temporal_steps=2 if paired else 1,
    )


def run_steps(state, ctx, coeffs, nsteps: int) -> SimulationState:
    """Advance a source-free, monitor-free Yee run through one CUDA FFI call."""
    return run_program_steps(state, ctx, coeffs, None, None, nsteps)


def run_source_group_steps(state, ctx, coeffs, groups, nsteps: int) -> SimulationState:
    """Advance packed slab-source groups in every leapfrog phase on CUDA."""
    return run_program_steps(state, ctx, coeffs, groups, None, nsteps)


def _program_io(state, ctx, coeffs, steps, kind, groups, count=0):
    """Use one schedule and source clock layout for both forward and taped steps."""
    plan = _native_schedule_plan(
        state, ctx, coeffs, steps, kind=kind, groups=groups, monitor_count=count
    )
    launch = _graph_io(state, ctx, coeffs, plan)
    if plan.flags & abi.NATIVE_SCHEDULE_SOURCES:
        launch.arguments.extend(_source_group_arguments(groups))
        if kind in {"steps", "source"}:
            launch.arguments.append(state.current_step)
    return plan, launch


def record_region_steps(state, ctx, coeffs, groups, monitors, nsteps, clock, region):
    """Advance the full state and retain corrected curls only on the active Yee sites."""
    count = (
        0 if monitors is None else int(monitors[abi.MONITOR_FREQUENCIES_INPUT].shape[0])
    )
    kind = "monitor" if count else "source"
    # Each tape frame uses one in-place Yee step, even for long chunks.
    plan, launch = _program_io(state, ctx, coeffs, 1, kind, groups, count)
    monitor_start = len(launch.banks)
    if count:
        _add_monitors(launch, state, monitors, *clock)
    origin, shapes = region
    launch.arguments.append(jnp.asarray(origin, jnp.int32))
    tape = tuple(
        jax.ShapeDtypeStruct((nsteps, *shape), jnp.float32) for shape in shapes
    )
    outputs = launch.call(
        _program_target(ctx), _program_attributes(ctx, nsteps, plan), extra=tape
    )
    result = _finish_graph(
        state, outputs, ctx.boundary.cpml.enabled, monitor_start if count else None
    )
    return result, tuple(outputs[-3:])


def replay_source_group_steps(
    state, ctx, coeffs, groups, nsteps, *, record_curl=False, record_decay=False
):
    """Write the material-adjoint tape directly from the shared CUDA step."""
    # A taped checkpoint replays the ordinary one-step transition; the time
    # dimension of the tape does not change the physical field-bank layout.
    plan, launch = _program_io(state, ctx, coeffs, 1, "source", groups)
    if record_curl:
        saved = (state.ex, state.ey, state.ez) * (2 if record_decay else 1)
    else:
        saved = (state.hx, state.hy, state.hz, *state.cpml_psi_e_terms)
        launch.banks = launch.banks[3 : 6 + len(state.cpml_psi_h_terms)]
    tape_start = len(launch.banks)
    launch.banks.extend(
        jax.ShapeDtypeStruct((nsteps, *value.shape), value.dtype) for value in saved
    )
    outputs = launch.call(_program_target(ctx), _program_attributes(ctx, nsteps, plan))
    frames = outputs[tape_start:]
    if record_curl:
        return frames[:3], (_EMPTY,) * len(state.cpml_psi_e_terms), frames[3:]
    return frames[:3], frames[3:], ()


def _host_monitor_gathers(monitors, max_points, neighbors, *, ragged):
    """Pack static gather rows directly into their final host upload buffers."""
    from beamz.simulation.gpu import dft_gathers

    components = len(monitors) * _FIELD_COUNT
    shape = (len(monitors), _FIELD_COUNT, max_points, neighbors)
    if ragged:
        active = np.asarray([spec.dft_component_mask for spec in monitors]) > 0
        start = (components + neighbors - 1) // neighbors
        rows = start + sum(
            int(mask.sum()) * spec.dft_point_count
            for mask, spec in zip(active, monitors, strict=True)
        )
        ragged = rows * 4 < components * max_points * 3
        if ragged:
            shape = (rows, neighbors)
    indices = np.full(shape, -1, dtype=np.int32)
    weights = np.zeros(shape, dtype=np.float32)
    if ragged:
        offsets = indices.ravel()[:components].reshape(-1, _FIELD_COUNT)
    for row, monitor in enumerate(monitors):
        for component, source, weight in dft_gathers(monitor, dense=not ragged):
            if ragged:
                offsets[row, component] = start
                target = slice(start, start + source.shape[0])
                start = target.stop
            else:
                target = row, component
            indices[target][: source.shape[0], : source.shape[1]] = source
            weights[target][: weight.shape[0], : weight.shape[1]] = weight
    return indices, weights


def pack_dft_monitors(monitors, *, host=False, ragged=False, phase_dt=None):
    """Pack DFT gather plans with offsets into ragged accumulator arenas."""
    if not monitors:
        raise ValueError("CUDA DFT graph requires at least one monitor")
    gathers = tuple(chain.from_iterable(spec.dft_flat_idx for spec in monitors))
    if any(np.any(np.asarray(index) > np.iinfo(np.int32).max) for index in gathers):
        raise ValueError("Native DFT graph indices exceed int32; use a sharded run")
    max_neighbors = max((index.shape[1] for index in gathers), default=0)
    max_points = max(int(m.dft_point_count) for m in monitors)
    max_frequencies = max(int(m.freq_count) for m in monitors)
    xp = np if host else jnp

    if host:
        indices, weights = _host_monitor_gathers(
            monitors, max_points, max_neighbors, ragged=ragged
        )
    else:

        def pad(value):
            rows, columns = value.shape
            padding = ((0, max_points - rows), (0, max_neighbors - columns))
            return jnp.pad(value, padding)

        indices = jnp.asarray(
            [list(map(pad, m.dft_flat_idx)) for m in monitors], np.int32
        )
        weights = jnp.asarray(
            [list(map(pad, m.dft_weights)) for m in monitors], np.float32
        )

    # Each row describes one monitor. A complemented arena
    # offset selects compact storage with one-based component slots.
    frequencies, masks, counts, codes, windows = [], [], [], [], []
    for m in monitors:
        freq = xp.asarray(m.freq_hz)
        frequencies.append(xp.pad(freq, (0, max_frequencies - m.freq_count)))
        components, mask = m.dft_packed_components, m.dft_component_mask
        offset = m.dft_value_offset
        if components is not None:
            mask = np.zeros(_FIELD_COUNT, dtype=np.float32)
            mask[list(components)] = np.arange(1, len(components) + 1)
            offset = ~offset
        masks.append(mask)
        timing = m.freq_count, m.dft_point_count, m.dft_record_interval
        counts.append((*timing, offset, m.dft_weight_offset))
        codes.append((m.dft_window_code, m.dft_normalization_code))
        windows.append((m.dft_t_start, m.dft_t_end, m.dft_length_unit))
    if host and phase_dt is not None:
        # Native packets carry FP32 buffers. Encode the original frequency
        # and cycles per tick as high/low pairs before rounding either input.
        hz = np.asarray(frequencies, np.float64)
        clock = np.stack((hz, hz * phase_dt), axis=-1)
        high = clock.astype(np.float32)
        frequencies = np.concatenate((high, clock - high), axis=-1)
    return (
        indices,
        weights,
        xp.asarray(frequencies, np.float32),
        xp.asarray(masks, np.float32),
        xp.asarray(counts, np.int32),
        xp.asarray(codes, np.int32),
        xp.asarray(windows, np.float32),
    )


def _pair_publication_mask(state, packed_monitors):
    """Conservative 16x8x1 map of intermediate fields read by any DFT gather.

    Includes every component and interpolation neighbor, independent of record
    interval/window. Static gather plans let XLA fold this once at compilation.
    Logical coordinates deliberately exclude storage padding.
    """
    fields = tuple(getattr(state, name) for name in _FIELD_ORDER)
    nz, ny, nx = map(max, *(field.shape for field in fields))
    mask = jnp.zeros((nz, (ny + 7) // 8, (nx + 15) // 16), dtype=jnp.int32)
    for component, field in enumerate(fields):
        indices = packed_monitors[abi.MONITOR_INDICES_INPUT][:, component].reshape(-1)
        z = indices // (field.shape[1] * field.shape[2])
        y = (indices // field.shape[2]) % field.shape[1]
        x = indices % field.shape[2]
        valid = (indices >= 0) & (indices < field.size)
        # Invalid indices are dropped; duplicate updates all write the same 1.
        mask = mask.at[jnp.where(valid, z, nz), y // 8, x // 16].set(1, mode="drop")
    return mask


def _add_monitors(
    launch, state, packed, origin, offset, *, phase_steps=1, host=False, adjoint=False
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
        dft = tuple(getattr(state, name) for name in _DFT)
        if not adjoint and any(value.dtype != jnp.float32 for value in dft):
            raise ValueError("CUDA program graph requires float32 DFT accumulators")
    count, frequencies = packed[abi.MONITOR_FREQUENCIES_INPUT].shape[:2]
    shape = ((count if adjoint else max(1, count)) * phase_steps, frequencies)
    launch.arguments.extend(packed)
    if adjoint:
        launch.arguments.extend(dft)
        launch.banks.extend((jax.ShapeDtypeStruct(shape, jnp.float32),) * 3)
    else:
        phase = tuple(xp.zeros(shape, np.float32) for _ in range(3))
        launch.inout((*dft, *phase))
        offset = xp.asarray(offset, np.int32)
    launch.arguments.extend((origin, state.current_step, offset))
    return count


def _finish_graph(state, outputs, cpml, monitor_start, *, field_start=0):
    """Publish field, CPML and optional DFT banks in one state update."""
    updates = _graph_updates(outputs, cpml=cpml, field_start=field_start)
    if monitor_start is not None:
        dft = outputs[monitor_start : monitor_start + len(_DFT)]
        updates.update(zip(_DFT, dft, strict=True))
    return state._replace(**updates)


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
    monitored = tensor_payload is not None or packed_monitors is not None
    if monitored:
        kind = "tensor" if tensor_payload is not None else "monitor"
    else:
        kind = "source" if groups is not None else "steps"
    if groups is None:
        groups = (None,) * _SOURCE_GROUP_COUNT
    count = (
        0
        if packed_monitors is None
        else int(packed_monitors[abi.MONITOR_FREQUENCIES_INPUT].shape[0])
    )
    plan, launch = _program_io(state, ctx, coeffs, nsteps, kind, groups, count)
    monitor_start = len(launch.banks)
    if monitored:
        phase_steps = plan.temporal_steps
        # The CPML12 traced launcher and the temporal launcher manage their own
        # monitor phase slots.
        if (
            batch_dft_phases
            and not plan.uses_temporal_fields
            and _uniform_cpml_thickness(ctx) != 12
        ):
            phase_steps = _dft_phase_steps(packed_monitors, nsteps)
        _add_monitors(
            launch,
            state,
            packed_monitors,
            state.t if observation_origin is None else observation_origin,
            observation_step_offset,
            phase_steps=phase_steps,
        )
        if plan.temporal_steps == 2 and packed_monitors is not None:
            points = int(packed_monitors[abi.MONITOR_INDICES_INPUT].shape[2])
            launch.banks.append(
                jax.ShapeDtypeStruct((count, 6, points, 2), jnp.float32)
            )
            launch.arguments.append(_pair_publication_mask(state, packed_monitors))
    target = (
        abi.CUDA_PROGRAM_TARGET if tensor_payload is not None else _program_target(ctx)
    )
    outputs = launch.call(
        target, _program_attributes(ctx, nsteps, plan), tensor=tensor_payload
    )
    cpml = ctx.boundary.cpml.enabled
    if cpml and plan.uses_temporal_fields:
        # Field banks alternate each step, paired CPML swaps every two.
        paired = plan.temporal_steps == 2
        field_start = _FIELD_COUNT * (nsteps % 2)
        if paired and nsteps % 4 == 2:
            field_start = abi.TEMPORAL_E_PSI_WORKSPACE_OFFSET + _CPML_TERM_COUNT
        swaps = nsteps
        if paired and ctx.config.cuda_flags & abi.CUDA_CPML_PAIR:
            swaps = (nsteps + 1) // 2
        psi_start = (
            abi.TEMPORAL_H_PSI_WORKSPACE_OFFSET
            if swaps % 2
            else abi.TEMPORAL_H_PSI_OUTPUT_OFFSET
        )
        fields = outputs[field_start : field_start + _FIELD_COUNT]
        cropped = (
            value[tuple(map(slice, original.shape))]
            for value, original in zip(fields, _fields(state), strict=True)
        )
        psi = outputs[psi_start : psi_start + 2 * _CPML_TERM_COUNT]
        outputs = (*cropped, *psi, *outputs[monitor_start:])
        monitor_start = abi.CPML_GRAPH_OUTPUT_COUNT
    return _finish_graph(state, outputs, cpml, monitor_start if count else None)
