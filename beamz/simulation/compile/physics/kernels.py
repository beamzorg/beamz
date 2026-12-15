"""Canonical Yee update kernels and static kernel selection."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from typing import Any, Callable, Literal

import jax.numpy as jnp
import numpy as np

from beamz._region_array import SeparableMask
from beamz.const import EPS_0, MU_0
from beamz.constitutive import advance_e_tensor_dense, periodic_seams
from beamz.constitutive import collocate_yee_component as collocate_yee_component
from beamz.constitutive import fit_array_to_shape as fit_array_to_shape
from beamz.lattice import (
    _ACTIVE_2D,
    _FIELD_COMPONENTS,
    _raw_difference,
    h_boundary_views,
    metric_adjacent_difference,
    yee_curl_terms,
)
from beamz.lattice import adjacent_difference as _adjacent_difference
from beamz.lattice import (
    build_h_boundary_views_for_e_3d as build_h_boundary_views_for_e_3d,
)

from ...model import (
    BoundaryPlan,
    CpmlPackedSlabSpec,
    CpmlTerm,
    RunConfig,
    SimulationState,
    UpdateCoefficients,
)
from ..arrays.boundary_masks import AxisMask, compact_mask
from ..arrays.material_blocks import material_values, reciprocal_material
from ..arrays.tensor_regions import TensorRegion, _cell_support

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
    inverse_diagonals = tuple(map(material_values, inverse_diagonals))
    if not isinstance(inverse_offdiagonal, TensorRegion):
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

    from .anisotropic import _PAIR, _cross_terms, _yee_box

    # Extend the active nodes by one zero halo, then use the same Yee sites
    # and shared-node averaging as a local dispersive region.
    region = inverse_offdiagonal
    cells, padding = _cell_support(region.bounds, region.node_shape)
    values = jnp.pad(region.values, (*padding, (0, 0)))
    if cell_widths is not None:
        # Widths are in xyz order and 2D may retain an empty z profile.
        parts = cells[::-1]
        cell_widths = tuple(
            w[parts[i]] if i < len(parts) and jnp.ndim(w) and jnp.size(w) else w
            for i, w in enumerate(cell_widths)
        )

    box = _yee_box("E", components, cells, cell_widths, seams)
    local = tuple(curl[s] for curl, s in zip(curls, box.slices, strict=True))

    def entry(row: int, col: int):
        return values[..., _PAIR[min(row, col), max(row, col)]]

    cross = _cross_terms(local, box, entry)
    dtype = fields[0].dtype
    scale = jnp.asarray(dt, dtype) / jnp.asarray(EPS_0, dtype)
    out = []
    for field, curl, diagonal, part, value in zip(
        fields, curls, inverse_diagonals, box.slices, cross, strict=True
    ):
        pads = tuple(
            (s.start, n - s.stop) for s, n in zip(part, field.shape, strict=True)
        )
        out.append(field + scale * (diagonal * curl + jnp.pad(value, pads)))
    return tuple(out)


def constitutive_cell_widths(metrics):
    """Recover separable primal widths from the compiled curl metrics."""
    return tuple(jnp.reciprocal(getattr(metrics, "e_to_h_" + axis)) for axis in "xyz")


def cpml_coefficients(sigma, kappa, alpha, dt):
    """Precompute one CPML recurrence as ``a``, ``b``, and inverse-kappa."""
    xp = np if all(isinstance(v, np.ndarray) for v in (sigma, kappa, alpha)) else jnp
    dtype = jnp.result_type(sigma, kappa, alpha, jnp.float32)
    sigma = xp.asarray(sigma, dtype)
    kappa = xp.maximum(xp.asarray(kappa, dtype), 1.0)
    alpha = xp.asarray(alpha, dtype)
    one = xp.asarray(1.0, dtype)
    decay = (sigma / kappa + alpha) * (xp.asarray(dt, dtype) / xp.asarray(EPS_0, dtype))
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
        mask = reduce(operator.or_, mask.profiles, jnp.asarray(False))
    return field if mask is None else jnp.where(mask, 0.0, field)


def _pack_cpml_slab(arr, slab):
    """Gather the active low/high edge regions of one derivative."""
    return _slab_parts(arr, slab)


def _unpack_cpml_slab(base, packed, slab):
    """Rebuild a derivative with its packed low/high CPML corrections."""
    return _slab_parts(base, slab, packed)


def _slab_parts(base, slab, packed=None):
    """Use the same logical edge intervals for extraction and replacement."""
    axis, low, high = int(slab.axis), int(slab.low), int(slab.high)
    xp = np if packed is None and isinstance(base, np.ndarray) else jnp
    if not low and not high:
        return xp.zeros(slab.shape, base.dtype) if packed is None else base
    size = base.shape[axis]
    stop = size if slab.logical_stop < 0 else int(slab.logical_stop)
    if packed is None:
        spans = ((base, 0, low), (base, stop - high, stop))
    else:
        spans = (
            (packed, 0, low),
            (base, low, stop - high),
            (packed, low, low + high),
            (base, stop, size),
        )
    leading = (slice(None),) * (axis % base.ndim)
    parts = [
        values[(*leading, slice(start, end))]
        for values, start, end in spans
        if start < end
    ]
    return parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=axis)


def _active_slab_counts(a, inv_kappa, axis):
    active = (np.abs(np.asarray(a)) > 1e-30) | (
        np.abs(np.asarray(inv_kappa) - 1.0) > 1e-7
    )
    active = active.any(axis=tuple(i for i in range(active.ndim) if i != axis))
    interior = np.flatnonzero(~active)
    if not interior.size:
        return active.size, 0
    return int(interior[0]), active.size - int(interior[-1]) - 1


def compile_cpml_term(*, component, axis, sign, sigma, kappa, alpha, dt, full_shape):
    """Precompute and pack one dimension-independent CPML recurrence."""
    axis = int(axis)
    profiles = cpml_coefficients(sigma, kappa, alpha, dt)
    low, high = _active_slab_counts(profiles[0], profiles[2], axis)
    shape = list(full_shape)
    shape[axis] = low + high
    slab = CpmlPackedSlabSpec(axis, low, high, tuple(shape), int(full_shape[axis]))
    a, b, inverse = (_pack_cpml_slab(value, slab) for value in profiles)
    return CpmlTerm(str(component), axis, float(sign), a, b, inverse, slab)


def correct_cpml_term(derivative, psi, term):
    """Apply CPML in field precision, rounding only the stored auxiliary state."""
    if not term.slab.low and not term.slab.high:
        return term.sign * derivative, psi
    dtype = jnp.result_type(derivative.dtype, psi.dtype, jnp.float32)
    packed = _pack_cpml_slab(derivative.astype(dtype), term.slab)
    next_psi = term.b.astype(dtype) * psi.astype(dtype) + term.a.astype(dtype) * packed
    corrected = packed * term.inv_kappa.astype(dtype) + next_psi
    signed = term.sign * _unpack_cpml_slab(derivative, corrected, term.slab)
    return signed, next_psi.astype(psi.dtype)


def _update_coefficients(loss, drive):
    denom = 1.0 + loss
    decay, source = (1.0 - loss) / denom, drive / denom
    return decay.astype(jnp.float32), source.astype(jnp.float32)


def precompute_h_update_coefficients(sigma_m, dt):
    return _update_coefficients(sigma_m * dt / (2.0 * MU_0), dt / MU_0)


def precompute_e_update_coefficients(shape, conductivity, permittivity, dt, region):
    loss = conductivity * dt / (2.0 * EPS_0 * permittivity)
    decay, source = _update_coefficients(loss, dt / (EPS_0 * permittivity))
    return (
        jnp.ones(shape, dtype=jnp.float32).at[region].set(decay),
        jnp.zeros(shape, dtype=jnp.float32).at[region].set(source),
    )


def _derivative(term, field, resolution, metrics, permeable):
    axis, magnetic = term.axis, term.target[0] == "H"
    if metrics is not None:
        prefix = "e_to_h_" if magnetic else "h_to_e_"
        inverse = getattr(metrics, prefix + term.direction)
        if magnetic and field.ndim == 3:
            scale = jnp.asarray(inverse, dtype=field.dtype)
            if scale.ndim == 1:
                scale = scale.reshape((-1,) + (1,) * (field.ndim - axis - 1))
            return _raw_difference(field, axis) * scale
        return metric_adjacent_difference(field, axis, inverse)
    if field.ndim == 3 and resolution is not None:
        if not magnetic:
            return _adjacent_difference(field, axis, resolution)
        if permeable:
            return metric_adjacent_difference(field, axis, 1 / resolution)
        return jnp.diff(field, axis=axis) / resolution
    diff = _raw_difference(field, axis)
    return diff if resolution is None else diff / jnp.asarray(resolution, field.dtype)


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
    first = terms[0]
    magnetic = first.target[0] == "H"
    cpml = cpml_terms is not None
    if cpml and not len(terms) == len(cpml_terms) == len(psi):
        raise ValueError("CPML coefficients and memory must match the curl stencil.")
    if magnetic:
        sources = tuple(fields[term.source] for term in terms)
    else:
        sources = h_boundary_views(
            terms,
            fields,
            metallic_edges,
            logical_shapes=logical_shapes,
            periodic_axes=periodic_axes,
            periodic_phases=periodic_phases,
        )
    is_3d = sources[0].ndim == 3
    uniform = metrics is None and not cpml and not permeable
    scale_after_curl = uniform and magnetic and (is_3d or first.source == "Ez")
    spacing = None if scale_after_curl else resolution
    curls = {}
    next_psi = []
    for index, (term, field) in enumerate(zip(terms, sources, strict=True)):
        target = term.target
        value = _derivative(term, field, spacing, metrics, permeable)
        if target_shapes is not None and is_3d:
            value = fit_array_to_shape(value, target_shapes[target])
        if cpml_terms is not None:
            value, memory = correct_cpml_term(value, psi[index], cpml_terms[index])
            next_psi.append(memory)
        if not cpml and term.sign < 0:
            curls[target] = curls[target] - value if target in curls else -value
        else:
            curls[target] = curls[target] + value if target in curls else value
    if scale_after_curl:
        spacing = jnp.asarray(resolution, dtype=sources[0].dtype)
        scale = operator.mul if is_3d else operator.truediv
        factor = jnp.asarray(1.0, spacing.dtype) / spacing if is_3d else spacing
        curls = {target: scale(curl, factor) for target, curl in curls.items()}
    if target_shapes is not None and not is_3d:
        for target, shape in target_shapes.items():
            if curls[target].shape != shape:
                raise ValueError(
                    f"curl({first.source[0]}) shape {curls[target].shape} does not match {target} {shape}"
                )
        if cpml and "Ez" in curls:
            curls["Ez"] = curls["Ez"].astype(fields["Hx"].dtype)
    return curls, tuple(next_psi)


def _lossy_update(field, curl, sigma, dt, *, cpml, inverse_permittivity=None):
    """Preserve the distinct rounding order of the direct and CPML updates."""
    magnetic = inverse_permittivity is None
    combine = operator.sub if magnetic else operator.add
    dtype = field.dtype
    one = jnp.asarray(1.0, dtype)
    scale = jnp.asarray(dt, dtype) / jnp.asarray(MU_0 if magnetic else EPS_0, dtype)
    loss = sigma * (0.5 * scale)
    if not magnetic:
        inverse = material_values(inverse_permittivity)
        loss, scale = loss * inverse, scale * inverse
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


def _xy_electric_curl(fields, shapes, boundary, resolution=None, *, metrics=None):
    edges, axes, phases = boundary
    polarization = "tm" if "Ez" in shapes else "te"
    curls, _ = _yee_curls(
        yee_curl_terms("E", False, polarization),
        fields,
        resolution=resolution,
        metrics=metrics,
        target_shapes=shapes,
        metallic_edges=edges,
        periodic_axes=axes,
        periodic_phases=phases,
    )
    return curls["Ez"] if polarization == "tm" else (curls["Ex"], curls["Ey"])


def tm_xy_curl_h_to_e_2d(
    hx,
    hy,
    resolution,
    ez_shape,
    metallic_edges=frozenset(),
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    walls = metallic_edges, periodic_axes, periodic_phases
    return _xy_electric_curl({"Hx": hx, "Hy": hy}, {"Ez": ez_shape}, walls, resolution)


def tm_xy_curl_h_to_e_2d_metric(
    hx,
    hy,
    metrics,
    ez_shape,
    metallic_edges,
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    walls = metallic_edges, periodic_axes, periodic_phases
    fields = {"Hx": hx, "Hy": hy}
    return _xy_electric_curl(fields, {"Ez": ez_shape}, walls, metrics=metrics)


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
    walls = metallic_edges, periodic_axes, periodic_phases
    shapes = {"Ex": ex_shape, "Ey": ey_shape}
    return _xy_electric_curl({"Hz": hz}, shapes, walls, resolution)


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
    masked = tuple(
        jnp.asarray(apply_zero_mask(value, mask))
        for value, mask in zip(values, metallic_masks, strict=True)
    )
    if not periodic_axes:
        return masked
    if len(components) != len(masked) or not material_shape or logical_shapes is None:
        raise ValueError(
            "Periodic constraints require component and logical shape metadata."
        )
    axes = sorted(periodic_axes)
    out = []
    for component, value in zip(components, masked, strict=True):
        for axis in axes:
            # The logical high face may precede the end of a padded shard.
            end = int(logical_shapes[component][axis])
            if end != int(material_shape[axis]) + 1:
                continue
            leading = (slice(None),) * (axis % value.ndim)
            low = (*leading, slice(1))
            high = (*leading, slice(end - 1, end))
            phase = periodic_phases[axis] if periodic_phases else 1.0
            seam = 0.5 * (value[low] + value[high] / phase)
            value = value.at[low].set(seam).at[high].set(seam * phase)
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
    components = _FIELD_COMPONENTS if is_3d else _ACTIVE_2D[ctx.config.polarization_2d]
    targets = tuple(dict.fromkeys(t.target for t in terms))
    axes = tuple(name[1] for name in targets)
    prefix = phase.lower()
    memory = f"cpml_psi_{prefix}_terms"
    advance = advance_h_from_coefficients if magnetic else advance_e_from_coefficients
    loss = "sigma_m" if magnetic else "conductivity"
    use_widths = metric or not is_3d

    def update(state, context, coeffs):
        boundary, dt = context.boundary, context.dt_scalar
        walls = boundary.cpml.metallic_edges if is_3d else boundary.metallic_edges_2d
        fields = {name: getattr(state, name.lower()) for name in components}
        permeable = (
            is_3d and magnetic and not uniform_cpml and bool(coeffs.h_source_x.size)
        )
        curls, next_psi = _yee_curls(
            terms,
            fields,
            resolution=context.resolution,
            metrics=context.metrics if metric else None,
            target_shapes={name: fields[name].shape for name in targets},
            metallic_edges=walls,
            logical_shapes=boundary.logical_component_shapes if is_3d else None,
            periodic_axes=boundary.periodic_axes,
            periodic_phases=boundary.periodic_phases,
            cpml_terms=getattr(boundary.cpml, prefix + "_terms") if cpml else None,
            psi=getattr(state, memory) if cpml else (),
            permeable=permeable,
        )
        old = tuple(fields[name] for name in targets)

        def materials(kind):
            return tuple(getattr(coeffs, f"{prefix}_{kind}_{a}") for a in axes)

        if not magnetic and len(targets) > 1 and coeffs.e_inverse_offdiagonal.size:
            widths = constitutive_cell_widths(context.metrics) if use_widths else None
            values = advance_e_centered_tensor(
                old,
                tuple(curls.values()),
                materials("inverse_diagonal"),
                coeffs.e_inverse_offdiagonal,
                targets,
                dt,
                cell_widths=widths,
                conductivities=materials("conductivity"),
                seams=periodic_seams(
                    boundary.periodic_axes, boundary.periodic_phases, old[0].ndim
                ),
            )
        else:
            precomputed = not is_3d or permeable
            losses = materials("decay" if precomputed else loss)
            sources = materials("source")

            def component(axis, field, curl, sigma, source):
                if precomputed:
                    return advance(field, curl, sigma, source)
                if uniform_cpml and source.size:
                    if magnetic:
                        return field - source * (curl + sigma * field)
                    return field + material_values(source) * (curl - sigma * field)
                inverse = (
                    None
                    if magnetic
                    else reciprocal_material(getattr(coeffs, "e_permittivity_" + axis))
                )
                return _lossy_update(
                    field, curl, sigma, dt, cpml=cpml, inverse_permittivity=inverse
                )

            values = tuple(map(component, axes, old, curls.values(), losses, sources))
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
            from ...cuda.runtime.sharding import select_sharded_kernel

            return select_sharded_kernel(ctx)
        from ...cuda import update_e, update_h

        return StepUpdateKernel(ctx.config.backend, update_h, update_e)

    cpml = ctx.boundary.cpml.enabled
    if ctx.is_3d:
        kind = "cpml_3d" if cpml else "yee_3d"
    else:
        suffix = "_cpml" if cpml else ""
        kind = f"physical_{ctx.config.polarization_2d}_xy{suffix}"
    if ctx.config.metric_kind != "isotropic_uniform":
        kind = f"{ctx.config.metric_kind}_{kind}"
    return StepUpdateKernel(kind, _phase_update(ctx, "H"), _phase_update(ctx, "E"))
