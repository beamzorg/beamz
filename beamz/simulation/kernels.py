"""Canonical Yee update kernels and static kernel selection."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Callable, Literal

import jax.numpy as jnp
import numpy as np

from beamz._region_array import SeparableMask
from beamz.const import EPS_0, MU_0
from beamz.constitutive import advance_e_tensor_dense, periodic_seams
from beamz.constitutive import collocate_yee_component as collocate_yee_component
from beamz.constitutive import fit_array_to_shape as fit_array_to_shape
from beamz.lattice import (
    adjacent_difference as _adjacent_difference,
)
from beamz.lattice import (
    build_h_boundary_views_for_e_3d as build_h_boundary_views_for_e_3d,
)
from beamz.lattice import component_axis_offsets_3d, h_boundary_views, yee_curl_terms
from beamz.simulation.boundary_masks import AxisMask, compact_mask
from beamz.simulation.material_blocks import material_values, reciprocal_material
from beamz.simulation.model import (
    BoundaryPlan,
    CpmlPackedSlabSpec,
    CpmlTerm,
    RunConfig,
    SimulationState,
    UpdateCoefficients,
)
from beamz.simulation.tensor_regions import TensorRegion

# Logical shapes describe physics while storage shapes may contain device padding. Every
# phase must preserve this distinction so padded cells never reach results or monitors.


def advance_e_centered_tensor(
    fields,
    curls,
    inverse_diagonals,
    inverse_offdiagonal,
    components,
    dt,
    *,
    cell_widths=None,
    conductivities=None,
    seams=(),
):
    """Advance E with diagonal terms on E sites and cross terms on dual centers.

    With ``conductivities`` the inverse tensors must already include the
    semi-implicit ``sigma dt / (2 eps0)`` diagonal; the explicit half of the
    loss then enters as the current ``sigma E`` subtracted from each curl.
    """

    if conductivities is not None:
        curls = tuple(
            curl if np.size(sigma) == 0 else curl - material_values(sigma) * field
            for curl, sigma, field in zip(curls, conductivities, fields, strict=True)
        )
    inverse_diagonals = tuple(material_values(v) for v in inverse_diagonals)
    scale = jnp.asarray(dt, dtype=fields[0].dtype) / jnp.asarray(
        EPS_0, dtype=fields[0].dtype
    )
    if isinstance(inverse_offdiagonal, TensorRegion):
        region = inverse_offdiagonal
        axes = ("z", "y", "x")[-fields[0].ndim :]
        bounds = tuple(
            (max(0, start - 1), min(count, stop + 1))
            for (start, stop), count in zip(
                region.bounds, region.node_shape, strict=True
            )
        )
        values = jnp.pad(
            region.values,
            tuple(
                (start - outer_start, outer_stop - stop)
                for (start, stop), (outer_start, outer_stop) in zip(
                    region.bounds, bounds, strict=True
                )
            )
            + ((0, 0),),
        )
        slices = tuple(
            tuple(
                slice(
                    start, stop - int(component_axis_offsets_3d(component)[axis] == 0.5)
                )
                for axis, (start, stop) in zip(axes, bounds, strict=True)
            )
            for component in components
        )
        widths = cell_widths
        if widths is not None:
            widths = list(widths)
            for axis, (start, stop) in zip(axes, bounds, strict=True):
                index = "xyz".index(axis)
                if jnp.ndim(widths[index]) and jnp.size(widths[index]):
                    widths[index] = widths[index][start : stop - 1]
            widths = tuple(widths)
        local_curls = tuple(
            curl[part] for curl, part in zip(curls, slices, strict=True)
        )
        local = _tensor_cross_curls(local_curls, values, components, widths, seams)
        return tuple(
            field
            + scale
            * (
                diagonal * curl
                + jnp.pad(
                    value,
                    tuple(
                        (part.start, size - part.stop)
                        for part, size in zip(parts, field.shape, strict=True)
                    ),
                )
            )
            for field, diagonal, curl, parts, value in zip(
                fields, inverse_diagonals, curls, slices, local, strict=True
            )
        )
    return advance_e_tensor_dense(
        fields,
        curls,
        inverse_diagonals,
        inverse_offdiagonal,
        components,
        dt,
        cell_widths=cell_widths,
        seams=seams,
    )


def _tensor_cross_curls(curls, inverse_offdiagonal, components, cell_widths, seams=()):
    """Sum cross terms at their shared support before interpolating once per E."""
    node_shape = inverse_offdiagonal.shape[:-1]
    centered_curls = tuple(
        collocate_yee_component(
            curl, source, "Node", node_shape, cell_widths=cell_widths, seams=seams
        )
        for curl, source in zip(curls, components, strict=True)
    )
    cross_component = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
    updated = []
    for row, (curl, target) in enumerate(zip(curls, components, strict=True)):
        centered = sum(
            inverse_offdiagonal[..., cross_component[(min(row, col), max(row, col))]]
            * value
            for col, value in enumerate(centered_curls)
            if col != row
        )
        updated.append(
            collocate_yee_component(
                centered,
                "Node",
                target,
                curl.shape,
                cell_widths=cell_widths,
                seams=seams,
            )
        )
    return tuple(updated)


def constitutive_cell_widths(metrics):
    """Recover separable primal widths from the compiled curl metrics."""
    return tuple(jnp.reciprocal(getattr(metrics, "e_to_h_" + axis)) for axis in "xyz")


def cpml_coefficients(sigma, kappa, alpha, dt):
    """Precompute one CPML recurrence as ``a``, ``b``, and inverse-kappa."""
    xp = np if all(isinstance(v, np.ndarray) for v in (sigma, kappa, alpha)) else jnp
    dtype = jnp.result_type(sigma, kappa, alpha, jnp.float32)
    sigma = xp.asarray(sigma, dtype=dtype)
    kappa = xp.maximum(xp.asarray(kappa, dtype=dtype), 1.0)
    alpha = xp.asarray(alpha, dtype=dtype)
    one = xp.asarray(1.0, dtype=dtype)
    decay = (sigma / kappa + alpha) * (
        xp.asarray(dt, dtype=dtype) / xp.asarray(EPS_0, dtype=dtype)
    )
    b = xp.exp(-decay)
    denominator = (sigma + kappa * alpha) * kappa
    # Preserve weak damping when exp(-decay) rounds to one; vacuum has a=0.
    a = xp.expm1(-decay) * (sigma / xp.where(denominator > 0, denominator, one))
    return a, b, one / kappa


def advance_h_from_coefficients(field, curl, decay, source):
    return decay * field - source * curl


def advance_e_from_coefficients(field, curl, decay, source):
    return decay * field + source * curl


def apply_zero_mask(field, mask):
    """Apply a compiled PEC mask without changing the field representation."""
    if isinstance(mask, SeparableMask):
        mask = compact_mask(mask)
    if isinstance(mask, AxisMask):
        combined = jnp.asarray(False)
        for profile in mask.profiles:
            combined = combined | jnp.asarray(profile)
        return jnp.where(combined, 0.0, field)
    return field if mask is None else jnp.where(mask, 0.0, field)


def _scale_by_axis_metric(values, inverse_distance, axis):
    """Multiply one derivative by a scalar or separable 1-D inverse distance."""
    metric = jnp.asarray(inverse_distance, dtype=values.dtype)
    if metric.ndim == 0:
        return values * metric
    shape = [1] * values.ndim
    shape[int(axis)] = metric.shape[0]
    return values * jnp.reshape(metric, shape)


def _metric_difference(values, axis, inverse_distance):
    return _scale_by_axis_metric(jnp.diff(values, axis=axis), inverse_distance, axis)


def _axis_region(ndim, axis, start, stop):
    region = [slice(None)] * ndim
    region[axis] = slice(start, stop)
    return tuple(region)


def _pack_cpml_slab(arr, slab):
    """Gather the active low/high edge regions of one derivative."""
    xp = np if isinstance(arr, np.ndarray) else jnp
    axis, low, high = int(slab.axis), int(slab.low), int(slab.high)
    if low <= 0 and high <= 0:
        return xp.zeros(slab.shape, dtype=arr.dtype)
    parts = []
    if low:
        parts.append(arr[_axis_region(arr.ndim, axis, 0, low)])
    logical_stop = (
        int(arr.shape[axis]) if int(slab.logical_stop) < 0 else int(slab.logical_stop)
    )
    if high:
        parts.append(
            arr[_axis_region(arr.ndim, axis, logical_stop - high, logical_stop)]
        )
    return parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=axis)


def _unpack_cpml_slab(base, packed, slab):
    """Rebuild a derivative with its packed low/high CPML corrections."""
    axis, low, high = int(slab.axis), int(slab.low), int(slab.high)
    if not low and not high:
        return base
    logical_stop = (
        int(base.shape[axis]) if int(slab.logical_stop) < 0 else int(slab.logical_stop)
    )
    parts = []
    if low:
        parts.append(packed[_axis_region(packed.ndim, axis, 0, low)])
    middle_stop = logical_stop - high
    if middle_stop > low:
        parts.append(base[_axis_region(base.ndim, axis, low, middle_stop)])
    if high:
        parts.append(packed[_axis_region(packed.ndim, axis, low, low + high)])
    if logical_stop < int(base.shape[axis]):
        parts.append(
            base[_axis_region(base.ndim, axis, logical_stop, int(base.shape[axis]))]
        )
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=axis)


def _active_slab_counts(a, inv_kappa, axis):
    active = (np.abs(np.asarray(a)) > 1e-30) | (
        np.abs(np.asarray(inv_kappa) - 1.0) > 1e-7
    )
    transverse = tuple(index for index in range(active.ndim) if index != axis)
    active = np.any(active, axis=transverse) if transverse else active
    low = next((i for i, value in enumerate(active) if not value), active.size)
    tail = active[low:][::-1]
    high = next((i for i, value in enumerate(tail) if not value), tail.size)
    return int(low), int(high)


def compile_cpml_term(*, component, axis, sign, sigma, kappa, alpha, dt, full_shape):
    """Precompute and pack one dimension-independent CPML recurrence."""
    a, b, inv_kappa = cpml_coefficients(sigma, kappa, alpha, dt)
    low, high = _active_slab_counts(a, inv_kappa, int(axis))
    shape = list(full_shape)
    shape[int(axis)] = low + high
    slab = CpmlPackedSlabSpec(
        int(axis), low, high, tuple(shape), int(full_shape[int(axis)])
    )
    return CpmlTerm(
        str(component),
        int(axis),
        float(sign),
        _pack_cpml_slab(a, slab),
        _pack_cpml_slab(b, slab),
        _pack_cpml_slab(inv_kappa, slab),
        slab,
    )


def correct_cpml_term(derivative, psi, term):
    """Apply CPML in field precision, rounding only the stored auxiliary state."""
    if not term.slab.low and not term.slab.high:
        return term.sign * derivative, psi
    arithmetic_dtype = jnp.result_type(derivative.dtype, psi.dtype, jnp.float32)
    derivative_slab = _pack_cpml_slab(derivative.astype(arithmetic_dtype), term.slab)
    next_psi = (
        term.b.astype(arithmetic_dtype) * psi.astype(arithmetic_dtype)
        + term.a.astype(arithmetic_dtype) * derivative_slab
    )
    corrected = derivative_slab * term.inv_kappa.astype(arithmetic_dtype) + next_psi
    return (
        term.sign * _unpack_cpml_slab(derivative, corrected, term.slab),
        next_psi.astype(psi.dtype),
    )


def precompute_h_update_coefficients(sigma_m, dt):
    denom = 1.0 + sigma_m * dt / (2.0 * MU_0)
    decay = (1.0 - sigma_m * dt / (2.0 * MU_0)) / denom
    source = (dt / MU_0) / denom
    return decay.astype(jnp.float32), source.astype(jnp.float32)


def precompute_e_update_coefficients(shape, conductivity, permittivity, dt, region):
    denom = 1.0 + conductivity * dt / (2.0 * EPS_0 * permittivity)
    decay = (
        jnp.ones(shape, dtype=jnp.float32)
        .at[region]
        .set(
            ((1.0 - conductivity * dt / (2.0 * EPS_0 * permittivity)) / denom).astype(
                jnp.float32
            )
        )
    )
    source_value = (dt / (EPS_0 * permittivity)) / denom
    source = (
        jnp.zeros(shape, dtype=jnp.float32)
        .at[region]
        .set(source_value.astype(jnp.float32))
    )
    return decay, source


def _derivative(term, field, resolution, metrics, permeable):
    axis = term.axis
    magnetic = term.target[0] == "H"
    if metrics is not None:
        prefix = "e_to_h_" if magnetic else "h_to_e_"
        return _metric_difference(
            field, axis, getattr(metrics, prefix + term.direction)
        )
    if field.ndim == 3 and resolution is not None:
        if not magnetic:
            return _adjacent_difference(field, axis, resolution)
        if permeable:
            return _metric_difference(field, axis, 1 / resolution)
        return jnp.diff(field, axis=axis) / resolution
    difference = (
        field[_axis_region(field.ndim, axis, 1, None)]
        - field[_axis_region(field.ndim, axis, None, -1)]
    )
    if resolution is None:
        return difference
    return difference / jnp.asarray(resolution, dtype=field.dtype)


def _yee_curls(
    terms,
    fields,
    *,
    resolution=None,
    metrics=None,
    target_shapes=None,
    metallic_edges=frozenset(),
    logical_shapes=None,
    periodic_axes=frozenset(),
    periodic_phases=(),
    cpml_terms=None,
    psi=(),
    permeable=False,
):
    """Unroll the static stencil and advance each packed memory exactly once."""
    magnetic = terms[0].target[0] == "H"
    cpml = cpml_terms is not None
    if cpml and not len(terms) == len(cpml_terms) == len(psi):
        raise ValueError("CPML coefficients and memory must match the curl stencil.")
    sources = (
        tuple(fields[term.source] for term in terms)
        if magnetic
        else h_boundary_views(
            terms,
            fields,
            metallic_edges,
            logical_shapes=logical_shapes,
            periodic_axes=periodic_axes,
            periodic_phases=periodic_phases,
        )
    )
    is_3d = sources[0].ndim == 3
    scale_after_curl = (
        magnetic
        and (is_3d or terms[0].source == "Ez")
        and metrics is None
        and not cpml
        and not permeable
    )
    contributions = []
    next_psi = []
    for index, (term, field) in enumerate(zip(terms, sources, strict=True)):
        target = term.target
        value = _derivative(
            term, field, None if scale_after_curl else resolution, metrics, permeable
        )
        if target_shapes is not None and is_3d:
            value = fit_array_to_shape(value, target_shapes[target])
        if cpml_terms is not None:
            value, memory = correct_cpml_term(value, psi[index], cpml_terms[index])
            next_psi.append(memory)
        contributions.append(value)

    curls = {}
    for term, value in zip(terms, contributions, strict=True):
        target = term.target
        if not cpml and term.sign < 0:
            curls[target] = curls[target] - value if target in curls else -value
        else:
            curls[target] = curls[target] + value if target in curls else value
    if scale_after_curl:
        spacing = jnp.asarray(resolution, dtype=sources[0].dtype)
        if is_3d:
            inverse = jnp.asarray(1.0, dtype=spacing.dtype) / spacing
            curls = {target: curl * inverse for target, curl in curls.items()}
        else:
            curls = {target: curl / spacing for target, curl in curls.items()}
    if target_shapes is not None and not is_3d:
        for target, shape in target_shapes.items():
            if curls[target].shape != shape:
                raise ValueError(
                    f"curl({terms[0].source[0]}) shape {curls[target].shape} does not match {target} {shape}"
                )
        if cpml and "Ez" in curls:
            curls["Ez"] = curls["Ez"].astype(fields["Hx"].dtype)
    return curls, tuple(next_psi)


def _lossy_update(field, curl, sigma, dt, *, cpml, inverse_permittivity=None):
    """Preserve the distinct rounding order of the direct and CPML updates."""
    magnetic = inverse_permittivity is None
    combine = operator.sub if magnetic else operator.add
    one = jnp.asarray(1.0, dtype=field.dtype)
    scale = jnp.asarray(dt, dtype=field.dtype) / jnp.asarray(
        MU_0 if magnetic else EPS_0, dtype=field.dtype
    )
    loss = sigma * (0.5 * scale)
    if not magnetic:
        inverse = material_values(inverse_permittivity)
        loss = loss * inverse
        scale = scale * inverse
    denominator = one + loss
    if cpml:
        return combine((one - loss) * field, scale * curl) / denominator
    return combine((one - loss) / denominator * field, (scale / denominator) * curl)


def fused_update_h_lossy_3d_material_metric(
    ex, ey, ez, hx, hy, hz, sigma_x, sigma_y, sigma_z, dt, metrics
):
    """Advance 3D H fields using statically planned separable grid metrics."""
    curls, _ = _yee_curls(
        yee_curl_terms("H", True),
        {"Ex": ex, "Ey": ey, "Ez": ez},
        metrics=metrics,
        target_shapes={"Hx": hx.shape, "Hy": hy.shape, "Hz": hz.shape},
    )
    return tuple(
        _lossy_update(field, curl, sigma, dt, cpml=False)
        for field, curl, sigma in zip(
            (hx, hy, hz), curls.values(), (sigma_x, sigma_y, sigma_z), strict=True
        )
    )


def tm_xy_curl_e_to_h_2d(ez, resolution, hx_shape, hy_shape, metallic_edges):
    del hx_shape, hy_shape, metallic_edges  # Complete Yee supports determine the curl.
    curls, _ = _yee_curls(
        yee_curl_terms("H", False, "tm"), {"Ez": ez}, resolution=resolution
    )
    return curls["Hx"], curls["Hy"]


def tm_xy_curl_e_to_h_2d_metric(ez, metrics):
    curls, _ = _yee_curls(yee_curl_terms("H", False, "tm"), {"Ez": ez}, metrics=metrics)
    return curls["Hx"], curls["Hy"]


def tm_xy_curl_h_to_e_2d(
    hx,
    hy,
    resolution,
    ez_shape,
    metallic_edges=frozenset(),
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    curls, _ = _yee_curls(
        yee_curl_terms("E", False, "tm"),
        {"Hx": hx, "Hy": hy},
        resolution=resolution,
        target_shapes={"Ez": ez_shape},
        metallic_edges=metallic_edges,
        periodic_axes=periodic_axes,
        periodic_phases=periodic_phases,
    )
    return curls["Ez"]


def tm_xy_curl_h_to_e_2d_metric(
    hx,
    hy,
    metrics,
    ez_shape,
    metallic_edges,
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    curls, _ = _yee_curls(
        yee_curl_terms("E", False, "tm"),
        {"Hx": hx, "Hy": hy},
        metrics=metrics,
        target_shapes={"Ez": ez_shape},
        metallic_edges=metallic_edges,
        periodic_axes=periodic_axes,
        periodic_phases=periodic_phases,
    )
    return curls["Ez"]


def te_xy_curl_e_to_h_2d(ex, ey, resolution, hz_shape):
    curls, _ = _yee_curls(
        yee_curl_terms("H", False, "te"),
        {"Ex": ex, "Ey": ey},
        resolution=resolution,
        target_shapes={"Hz": hz_shape},
    )
    return curls["Hz"]


def te_xy_curl_h_to_e_2d(
    hz,
    resolution,
    ex_shape,
    ey_shape,
    metallic_edges,
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    curls, _ = _yee_curls(
        yee_curl_terms("E", False, "te"),
        {"Hz": hz},
        resolution=resolution,
        target_shapes={"Ex": ex_shape, "Ey": ey_shape},
        metallic_edges=metallic_edges,
        periodic_axes=periodic_axes,
        periodic_phases=periodic_phases,
    )
    return curls["Ex"], curls["Ey"]


def apply_post_source_boundaries(
    values: tuple[jnp.ndarray, ...],
    metallic_masks: tuple[jnp.ndarray, ...],
    *,
    components: tuple[str, ...] = (),
    periodic_axes: frozenset[int] = frozenset(),
    periodic_phases=(),
    material_shape: tuple[int, ...] = (),
    logical_shapes=None,
) -> tuple[jnp.ndarray, ...]:
    # Apply the precomputed boundary policy so kernels never reinterpret configuration
    # objects.
    constrained = tuple(
        jnp.asarray(apply_zero_mask(value, mask))
        for value, mask in zip(values, metallic_masks, strict=True)
    )
    if not periodic_axes:
        return constrained
    if (
        len(components) != len(constrained)
        or not material_shape
        or logical_shapes is None
    ):
        raise ValueError(
            "Periodic constraints require component and logical shape metadata."
        )
    out = []
    for component, value in zip(components, constrained, strict=True):
        logical_shape = logical_shapes[component]
        for axis in sorted(periodic_axes):
            if int(logical_shape[axis]) != int(material_shape[axis]) + 1:
                continue
            low = jnp.take(value, jnp.asarray([0]), axis=axis)
            high = jnp.take(
                value, jnp.asarray([int(logical_shape[axis]) - 1]), axis=axis
            )
            phase = periodic_phases[axis] if periodic_phases else 1.0
            seam = 0.5 * (low + high / phase)
            low_index = [slice(None)] * value.ndim
            high_index = [slice(None)] * value.ndim
            low_index[axis] = slice(0, 1)
            high_index[axis] = slice(
                int(logical_shape[axis]) - 1, int(logical_shape[axis])
            )
            value = value.at[tuple(low_index)].set(seam)
            value = value.at[tuple(high_index)].set(seam * phase)
        out.append(value)
    return tuple(out)


@dataclass(frozen=True)
class CompiledStepContext:
    """Static data captured by the compiled step builder."""

    # Select one concrete kernel from static plan flags. Timesteps then avoid tracing Python
    # feature branches into every compiled execution.

    config: RunConfig
    boundary: BoundaryPlan
    source_batches: Any
    metrics: Any
    resolution: float
    dt: float
    dt_scalar: jnp.ndarray
    is_3d: bool
    differentiable: bool = False
    sharding_plan: Any = None
    # Capacity scheduling is selected separately from buffer donation.
    low_memory: bool = False


@dataclass(frozen=True)
class StepUpdateKernel:
    """Planner-selected E/H update functions for a compiled program."""

    # Group these values because their positional and shape relationships form one
    # invariant.
    kind: str
    update_h: Callable[
        [SimulationState, CompiledStepContext, UpdateCoefficients], SimulationState
    ]
    update_e: Callable[
        [SimulationState, CompiledStepContext, UpdateCoefficients], SimulationState
    ]


def _advance_component(component, field, curl, ctx, coeffs, *, permeable, uniform_cpml):
    phase, axis = component
    magnetic = phase == "H"
    prefix = phase.lower()
    source = getattr(coeffs, f"{prefix}_source_{axis}")
    if not ctx.is_3d or permeable:
        advance = (
            advance_h_from_coefficients if magnetic else advance_e_from_coefficients
        )
        return advance(field, curl, getattr(coeffs, f"{prefix}_decay_{axis}"), source)

    sigma = getattr(coeffs, ("h_sigma_m_" if magnetic else "e_conductivity_") + axis)
    if uniform_cpml and source.size:
        if magnetic:
            return field - source * (curl + sigma * field)
        return field + material_values(source) * (curl - sigma * field)
    return _lossy_update(
        field,
        curl,
        sigma,
        ctx.dt_scalar,
        cpml=ctx.boundary.cpml.enabled,
        inverse_permittivity=None
        if magnetic
        else reciprocal_material(getattr(coeffs, "e_permittivity_" + axis)),
    )


def phase_materials(coeffs, phase, *, loss="decay"):
    prefix = "he"[phase]
    return tuple(
        getattr(coeffs, f"{prefix}_{kind}_{axis}")
        for kind in (loss, "source")
        for axis in "xyz"
    )


def phase_inputs(state, ctx, coeffs, phase, *, loss="decay"):
    """Pack the 3D H or E stencil in target, source, material and CPML order."""
    target, source = ("he", "eh")[phase]
    return (
        tuple(getattr(state, target + axis) for axis in "xyz"),
        tuple(getattr(state, source + axis) for axis in "xyz"),
        phase_materials(coeffs, phase, loss=loss),
        getattr(ctx.boundary.cpml, f"{target}_terms"),
        getattr(state, f"cpml_psi_{target}_terms"),
    )


def replace_phase(state, phase, fields, psi):
    prefix = "he"[phase]
    return state._replace(
        **dict(zip((prefix + axis for axis in "xyz"), fields, strict=True)),
        **{f"cpml_psi_{prefix}_terms": psi},
    )


def _phase_update(ctx: CompiledStepContext, phase: Literal["H", "E"]):
    """Specialize a phase before tracing; only array operations enter the scan."""
    magnetic = phase == "H"
    is_3d = ctx.is_3d
    metric = ctx.config.metric_kind != "isotropic_uniform"
    cpml = ctx.boundary.cpml.enabled
    uniform_cpml = is_3d and cpml and not metric
    terms = yee_curl_terms(phase, is_3d, ctx.config.polarization_2d)
    targets = tuple(dict.fromkeys(term.target for term in terms))
    sources = tuple(dict.fromkeys(term.source for term in terms))
    memory = f"cpml_psi_{phase.lower()}_terms"

    def update(state, context, coeffs):
        boundary = context.boundary
        fields = {name: getattr(state, name.lower()) for name in targets}
        permeable = (
            is_3d and magnetic and not uniform_cpml and bool(coeffs.h_source_x.size)
        )
        curls, next_psi = _yee_curls(
            terms,
            {name: getattr(state, name.lower()) for name in sources},
            resolution=context.resolution,
            metrics=context.metrics if metric else None,
            target_shapes={name: field.shape for name, field in fields.items()},
            metallic_edges=boundary.cpml.metallic_edges
            if is_3d
            else boundary.metallic_edges_2d,
            logical_shapes=boundary.logical_component_shapes if is_3d else None,
            periodic_axes=boundary.periodic_axes,
            periodic_phases=boundary.periodic_phases,
            cpml_terms=(boundary.cpml.h_terms if magnetic else boundary.cpml.e_terms)
            if cpml
            else None,
            psi=getattr(state, memory) if cpml else (),
            permeable=permeable,
        )
        if not magnetic and len(targets) > 1 and coeffs.e_inverse_offdiagonal.size:
            values = advance_e_centered_tensor(
                tuple(fields.values()),
                tuple(curls.values()),
                tuple(
                    getattr(coeffs, "e_inverse_diagonal_" + name[1]) for name in targets
                ),
                coeffs.e_inverse_offdiagonal,
                targets,
                context.dt_scalar,
                cell_widths=constitutive_cell_widths(context.metrics)
                if metric or not is_3d
                else None,
                conductivities=tuple(
                    getattr(coeffs, "e_conductivity_" + name[1]) for name in targets
                ),
                seams=periodic_seams(
                    boundary.periodic_axes, boundary.periodic_phases, 3 if is_3d else 2
                ),
            )
        else:
            values = tuple(
                _advance_component(
                    name,
                    field,
                    curls[name],
                    context,
                    coeffs,
                    permeable=permeable,
                    uniform_cpml=uniform_cpml,
                )
                for name, field in fields.items()
            )
        updates = {
            name.lower(): value.astype(fields[name].dtype)
            for name, value in zip(targets, values, strict=True)
        }
        if cpml:
            updates[memory] = next_psi
        return state._replace(**updates)

    return update


def select_update_kernel(ctx: CompiledStepContext) -> StepUpdateKernel:
    """Select the static update-kernel variant before JAX tracing."""

    if ctx.config.backend != "jax":
        if not ctx.is_3d:
            raise ValueError(
                "CUDA execution currently requires a three-dimensional grid"
            )
        if ctx.config.sharding.enabled:
            from beamz.simulation.cuda.runtime.sharding import select_sharded_kernel

            return select_sharded_kernel(ctx)
        from beamz.simulation.cuda import update_e, update_h

        return StepUpdateKernel(ctx.config.backend, update_h, update_e)

    if ctx.is_3d:
        kind = "cpml_3d" if ctx.boundary.cpml.enabled else "yee_3d"
    else:
        kind = f"physical_{ctx.config.polarization_2d}_xy"
        if ctx.boundary.cpml.enabled:
            kind += "_cpml"
    if ctx.config.metric_kind != "isotropic_uniform":
        kind = f"{ctx.config.metric_kind}_{kind}"
    return StepUpdateKernel(kind, _phase_update(ctx, "H"), _phase_update(ctx, "E"))
