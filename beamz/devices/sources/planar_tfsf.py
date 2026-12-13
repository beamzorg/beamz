"""Planar launched-side TF/SF residual machinery for 3D sources."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from beamz import lattice
from beamz._plane_array import physical_crop
from beamz._region_array import active_bounds
from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import readonly_array
from beamz.devices.modes.discrete import ComponentIndex
from beamz.devices.modes.fields import _axis_coordinate, _axis_index, _phase_delay

from .specs import FieldProfile3D

_FIELD_COMPONENTS_3D = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_E_COMPONENTS_3D = ("Ex", "Ey", "Ez")
_H_COMPONENTS_3D = ("Hx", "Hy", "Hz")
_AXIS_POS_3D = {"z": 0, "y": 1, "x": 2}


def _shifted_planes(
    index: ComponentIndex | None, axis: str, shape: tuple[int, ...], max_shift: int
) -> range:
    """The same clipped support drives both the incident field and its local crop."""
    plane = _axis_index(index, axis)
    if plane is None:
        return range(0)
    radius = max(1, int(max_shift))
    return range(
        max(0, plane - radius), min(shape[_AXIS_POS_3D[axis]], plane + radius + 1)
    )


@dataclass(frozen=True)
class ModeSource3DResidual:
    """Compact local 3D source residual emitted by ModeSource compilation."""

    component: str
    timing: str
    index: tuple[slice, slice, slice]
    residual: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "residual", readonly_array(self.residual))


def _require_k_axis(field_profile: FieldProfile3D) -> float:
    if field_profile.k_axis is None:
        raise RuntimeError(
            "3D incident state requested without discrete launch metadata"
        )
    return float(field_profile.k_axis)


def _component_axis_coordinate(fields, component, axis, index, resolution) -> float:
    grid = getattr(fields, "geometry", None)
    if grid is None or grid.metric_kind == "isotropic_uniform":
        return _axis_coordinate(component, index, axis, resolution)
    return _axis_coordinate(component, index, axis, resolution, grid)


def build_incident_3d_phasor_state(
    field_profile: FieldProfile3D,
    fields,
    *,
    resolution: float,
    t_e,
    t_h,
    masked: bool,
    max_shift: int,
    dtype: DTypeLike = np.complex128,
) -> dict[str, np.ndarray]:
    """Construct a complex carrier phasor for a local 3D incident field."""
    axis = field_profile.axis
    k_num = _require_k_axis(field_profile)
    omega = float(field_profile.omega)
    plane_coord = float(field_profile.phase_plane_coord)
    ref_coord = float(field_profile.phase_ref_coord)
    direction_sign = float(field_profile.direction_sign)
    pos = _AXIS_POS_3D[axis]
    field_arrays = {
        name: np.zeros(getattr(fields, name).shape, dtype=dtype)
        for name in _FIELD_COMPONENTS_3D
    }
    for name, profile in field_profile.components.items():
        index = field_profile.indices.get(name)
        if index is None:
            continue
        target = field_arrays[name]
        source = np.asarray(profile, dtype=np.complex128)
        base_time = float(t_e if name.startswith("E") else t_h)
        mask_at = (
            ref_coord if lattice.component_axis_offsets_3d(name)[axis] else plane_coord
        )
        support = list(index)
        for i in _shifted_planes(index, axis, target.shape, max_shift):
            coord = _component_axis_coordinate(fields, name, axis, i, resolution)
            if masked and direction_sign * (coord - mask_at) < -1e-12:
                continue
            support[pos] = i
            idx = tuple(support)
            delay = _phase_delay(omega, k_num, coord - ref_coord)
            target[idx] = target[idx] + source * np.exp(
                1j * (omega * (base_time - delay))
            )
    return field_arrays


def deembed_3d_phasor_profiles(
    field_profile: FieldProfile3D,
    state: dict[str, np.ndarray],
    fields,
    *,
    resolution: float,
    t_e,
    t_h,
    residuals=(),
) -> dict[str, np.ndarray]:
    """Return local source-plane phasors in the source profile gauge."""
    axis = field_profile.axis
    k_num = _require_k_axis(field_profile)
    omega = float(field_profile.omega)
    ref_coord = float(field_profile.phase_ref_coord)
    axis_pos = _AXIS_POS_3D[axis]
    out: dict[str, np.ndarray] = {}
    for component in _FIELD_COMPONENTS_3D:
        idx = field_profile.indices.get(component)
        if idx is None or component not in state:
            continue
        axis_idx = _axis_index(idx, axis)
        if axis_idx is None:
            raise ValueError("3D source profiles require a single Yee plane")
        plane = np.take(state[component], axis_idx, axis=axis_pos).astype(
            np.complex128, copy=False
        )
        transverse = idx[:axis_pos] + idx[axis_pos + 1 :]
        # Only the profiled plane enters the launch-power quadrature.
        for residual in residuals:
            if residual.component != component:
                continue
            index = residual.index
            start, stop, _ = index[axis_pos].indices(state[component].shape[axis_pos])
            if start <= axis_idx < stop:
                region = index[:axis_pos] + index[axis_pos + 1 :]
                plane[region] += np.take(
                    residual.residual, axis_idx - start, axis=axis_pos
                )
        coord = _component_axis_coordinate(
            fields, component, axis, axis_idx, resolution
        )
        base_time = float(t_e if component.startswith("E") else t_h)
        delay = _phase_delay(omega, k_num, coord - ref_coord)
        phase = omega * (base_time - delay)
        out[component] = plane[transverse] * np.exp(-1j * phase)
    return out


def launched_side_component_mask_3d(
    field_profile: FieldProfile3D,
    component: str,
    shape: tuple[int, int, int],
    *,
    resolution: float,
) -> np.ndarray:
    """Return a broadcast mask for the component-local launched side."""
    axis = field_profile.axis
    axis_pos = _AXIS_POS_3D[axis]
    staggered = lattice.component_axis_offsets_3d(component)[axis]
    count = int(shape[axis_pos])
    grid = getattr(field_profile, "grid", None)
    if grid is None or grid.metric_kind == "isotropic_uniform":
        offset = 1.0 if staggered else 0.5
        coord = (np.arange(count, dtype=float) + offset) * float(resolution)
    else:
        base = (
            np.asarray(grid.axis_edges(axis))[1:]
            if staggered
            else np.asarray(grid.centers(axis))
        )
        if base.size < count:
            widths = np.asarray(grid.cell_widths(axis))
            extra = base[-1] + widths[-1] * np.arange(1, count - base.size + 1)
            base = np.concatenate((base, extra))
        coord = base[:count]
    mask_coord = (
        float(field_profile.phase_ref_coord)
        if staggered
        else float(field_profile.phase_plane_coord)
    )
    launched = float(field_profile.direction_sign) * (coord - mask_coord) >= -1e-12
    reshape = [1, 1, 1]
    reshape[axis_pos] = int(launched.size)
    return launched.reshape(tuple(reshape))


def mask_incident_3d_state_to_launched_side(
    field_profile: FieldProfile3D,
    state: dict[str, np.ndarray],
    *,
    resolution: float,
) -> dict[str, np.ndarray]:
    """Keep only the side of an incident state that should enter the grid."""
    out: dict[str, np.ndarray] = {}
    for component, values in state.items():
        arr = np.asarray(values)
        mask = launched_side_component_mask_3d(
            field_profile,
            component,
            arr.shape,
            resolution=resolution,
        )
        out[component] = np.where(mask, arr, np.zeros((), dtype=arr.dtype))
    return out


def component_slices_to_cell_bbox(
    component: str,
    index: tuple[slice, slice, slice],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    offsets = lattice.component_axis_offsets_3d(component)
    bounds: list[tuple[int, int]] = []
    for axis_name, item in zip(("z", "y", "x"), index, strict=True):
        start = int(item.start or 0)
        stop = int(item.stop or start)
        if float(offsets[axis_name]) == 0.5:
            stop += 1
        bounds.append((start, stop))
    return tuple(bounds)  # type: ignore[return-value]


def crop_local_residual(
    component: str,
    timing: str,
    local_index: tuple[slice, slice, slice],
    residual: np.ndarray,
    *,
    atol: float = 1e-30,
) -> ModeSource3DResidual | None:
    values = np.asarray(residual, dtype=np.complex128)
    if values.size == 0:
        return None
    mask = np.abs(values) > float(atol)
    if not np.any(mask):
        return None
    local_crop = tuple(slice(a, b) for a, b in active_bounds(mask))
    global_crop = tuple(
        slice((parent.start or 0) + child.start, (parent.start or 0) + child.stop)
        for parent, child in zip(local_index, local_crop, strict=True)
    )
    return ModeSource3DResidual(
        component=component,
        timing=timing,
        index=global_crop,  # type: ignore[arg-type]
        residual=values[local_crop].copy(),
    )


def normalize_3d_component_index(
    index: tuple,
    shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    out: list[slice] = []
    for item, dim in zip(index, shape, strict=True):
        if isinstance(item, slice):
            start, stop, step = item.indices(int(dim))
            if step != 1:
                raise ValueError("3D source component slices must be contiguous")
            out.append(slice(int(start), int(stop)))
        else:
            idx = int(item)
            if idx < 0:
                idx += int(dim)
            out.append(slice(idx, idx + 1))
    return tuple(out)  # type: ignore[return-value]


def component_slices_from_cell_bounds(
    component: str,
    cell_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    field_shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    offsets = lattice.component_axis_offsets_3d(component)
    out: list[slice] = []
    for axis, (lo, hi), dim in zip(
        ("z", "y", "x"), cell_bounds, field_shape, strict=True
    ):
        # Complete Yee supports include both bounding nodes on zero-offset axes.
        stop = int(hi) + int(float(offsets[axis]) == 0.0)
        start = max(0, min(int(lo), int(dim)))
        stop = max(start, min(stop, int(dim)))
        out.append(slice(start, stop))
    return tuple(out)  # type: ignore[return-value]


def shift_3d_component_index_to_local(
    index: tuple,
    component_slice: tuple[slice, slice, slice],
    field_shape: tuple[int, int, int],
) -> tuple:
    out = []
    normalized = normalize_3d_component_index(index, field_shape)
    for item, parent, span in zip(index, component_slice, normalized, strict=True):
        base = int(parent.start or 0)
        lo = span.start - base
        out.append(slice(lo, span.stop - base) if isinstance(item, slice) else lo)
    return tuple(out)


def translate_region_to_local(
    region: tuple[slice, slice, slice],
    component_slice: tuple[slice, slice, slice],
    field_shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    out: list[slice] = []
    for item, parent, dim in zip(region, component_slice, field_shape, strict=True):
        r_start, r_stop, r_step = item.indices(int(dim))
        if r_step != 1:
            raise ValueError("3D source update regions must be contiguous")
        base = int(parent.start or 0)
        parent_stop = int(parent.stop or base)
        start = max(int(r_start), base)
        stop = min(int(r_stop), parent_stop)
        stop = max(start, stop)
        out.append(slice(start - base, stop - base))
    return tuple(out)  # type: ignore[return-value]


def local_3d_phasor_context(
    field_profile: FieldProfile3D,
    fields,
    *,
    resolution: float,
    max_shift: int,
):
    geometry = getattr(fields, "geometry", None)
    if geometry is not None and geometry.metric_kind == "isotropic_uniform":
        geometry = None
    axis = field_profile.axis
    axis_pos = _AXIS_POS_3D[axis]
    field_shapes = {}
    for component in _FIELD_COMPONENTS_3D:
        dims = tuple(map(int, getattr(fields, component).shape))
        if len(dims) != 3:
            raise ValueError(f"Expected a 3D shape, got {dims!r}.")
        field_shapes[component] = dims
    # Uniform profiles can reach the last Yee node. A metric crop takes its
    # cell count from the parent and adds the staggered endpoints below.
    grid_shape = (
        geometry.shape[::-1]
        if geometry is not None
        else tuple(map(max, zip(*field_shapes.values(), strict=True)))
    )
    boxes = []
    for name, profile in field_profile.components.items():
        index = field_profile.indices.get(name)
        if profile is None or index is None:
            continue
        shape = field_shapes[name]
        planes = _shifted_planes(index, axis, shape, max_shift)
        if not planes:
            continue
        support = list(index)
        support[axis_pos] = slice(planes.start, planes.stop)
        spans = normalize_3d_component_index(tuple(support), shape)
        boxes.append(component_slices_to_cell_bbox(name, spans))
    if not boxes:
        return None

    # Include the four-cell stencil halo on each side.
    z, y, x = tuple(
        (max(0, min(s[0] for s in spans) - 4), min(n, max(s[1] for s in spans) + 4))
        for n, spans in zip(grid_shape, zip(*boxes, strict=True), strict=True)
    )
    cell_bounds = (z, y, x)
    component_slices = {
        c: component_slices_from_cell_bounds(c, cell_bounds, shape)
        for c, shape in field_shapes.items()
    }
    if any(s.stop <= s.start for slices in component_slices.values() for s in slices):
        return None

    local_geometry = None
    if geometry is not None:
        # Keep absolute parent coordinates and the parent metric class. All
        # six cropped supports must span the same complete cells and nodes.
        edges = []
        for i, a in enumerate("zyx"):
            cells = component_slices["E" + a][i]
            parent = np.asarray(geometry.axis_edges(a))
            if cells.stop >= parent.size:
                return None
            for name, spans in component_slices.items():
                node = lattice.component_axis_offsets_3d(name)[a] == 0
                if spans[i] != slice(cells.start, cells.stop + node):
                    return None
            edges.append(parent[cells.start : cells.stop + 1])
        local_geometry = _CroppedRectilinearGrid(
            *reversed(edges), parent_metric_kind=str(geometry.metric_kind)
        )

    cell_slice = tuple(slice(lo, hi) for lo, hi in cell_bounds)
    cell_shape = tuple(hi - lo for lo, hi in cell_bounds)
    local_fields = SimpleNamespace(
        boundaries=getattr(fields, "boundaries", None),
        permittivity=np.empty(cell_shape, dtype=fields.permittivity.dtype),
    )
    if local_geometry is not None:
        local_fields.geometry = local_geometry

    for component, slices in component_slices.items():
        shape = tuple(s.stop - s.start for s in slices)
        zero = np.zeros((), dtype=getattr(fields, component).dtype)
        setattr(local_fields, component, np.broadcast_to(zero, shape))
        phase, a = component
        names = ("eps_" + a, "sig_" + a) if phase == "E" else ("sigma_m_h" + a,)
        for name in names:
            value = getattr(fields, name)
            crop = (
                np.broadcast_to(np.asarray(value), shape)
                if np.ndim(value) == 0
                else np.asarray(physical_crop(value[slices]))
            )
            setattr(local_fields, name, crop)
        if phase == "E":
            region = getattr(
                fields, "region_" + a, (slice(None), slice(None), slice(None))
            )
            local = translate_region_to_local(region, slices, field_shapes[component])
            setattr(local_fields, "region_" + a, local)

    material_grid = getattr(fields, "material_grid", None)
    nodes = tuple(slice(lo, hi + 1) for lo, hi in cell_bounds)
    for family, phase, centered, box in (
        ("yee_tensors", "E", "eps_node", nodes),
        ("magnetic_tensors", "H", "mu_cell", cell_slice),
    ):
        tensors = getattr(fields, family, None)
        if tensors is None:
            tensors = getattr(material_grid, family, {})
        cropped = {}
        for name, values in tensors.items():
            region = box if name == centered else component_slices[phase + name[-1]]
            if phase == "H":
                values = np.asarray(values)
            cropped[name] = np.asarray(values[(slice(None), *region)])
        setattr(local_fields, family, cropped)

    offset = (
        0.0
        if local_geometry is not None
        else float(cell_bounds[axis_pos][0]) * float(resolution)
    )
    local_indices = {
        component: shift_3d_component_index_to_local(
            index,
            component_slices[component],
            field_shapes[component],
        )
        for component, index in field_profile.indices.items()
        if index is not None
    }
    local_profile = replace(
        field_profile,
        indices=local_indices,
        phase_ref_coord=float(field_profile.phase_ref_coord) - offset,
        phase_plane_coord=float(field_profile.phase_plane_coord) - offset,
        grid=local_geometry,
    )
    return local_profile, local_fields, component_slices


@dataclass(frozen=True, slots=True, eq=False)
class _CroppedRectilinearGrid(RectilinearGrid):
    """A window of a non-uniform grid that keeps the parent's metric class.

    A window of a graded grid can itself be uniform; classifying it again would
    route it to scalar-resolution kernels that use the parent's representative
    resolution instead of the window's actual widths.
    """

    parent_metric_kind: str = "rectilinear"

    @property
    def metric_kind(self):  # type: ignore[override]
        return self.parent_metric_kind

    def metric_kind_for(self, active_axes):  # type: ignore[override]
        return self.parent_metric_kind


def dense_3d_delta_residuals(
    delta: dict[str, np.ndarray],
    *,
    timing: str,
    component_indices: dict[str, tuple[slice, slice, slice]] | None = None,
) -> tuple[ModeSource3DResidual, ...]:
    out: list[ModeSource3DResidual] = []
    for component, values in delta.items():
        arr = np.asarray(values, dtype=np.complex128)
        full_index = (
            component_indices[component]
            if component_indices is not None
            else tuple(slice(0, int(size)) for size in arr.shape)
        )
        residual = crop_local_residual(
            component,
            timing,
            full_index,  # type: ignore[arg-type]
            arr,
        )
        if residual is not None:
            out.append(residual)
    return tuple(out)


@partial(jax.jit, static_argnames=("dt", "resolution", "grid"))
def _incident_h_step(state, sigma, dt, *, resolution, grid):
    ex, ey, ez, hx, hy, hz = (state[c] for c in _FIELD_COMPONENTS_3D)
    curls = (
        lattice.curl_e_to_h_3d(ex, ey, ez, resolution)
        if grid is None or grid.metric_kind == "isotropic_uniform"
        else lattice.curl_e_to_h_3d_metric(ex, ey, ez, grid)
    )
    return tuple(
        lattice.advance_h_field(field, curl, loss, dt)
        for field, curl, loss in zip((hx, hy, hz), curls, sigma, strict=True)
    )


def advance_incident_h_3d(
    fields, state, dt, *, resolution: float
) -> dict[str, np.ndarray]:
    """Advance a static incident state with one compiled H half-step."""
    grid = getattr(fields, "geometry", None)
    components = _H_COMPONENTS_3D
    sigma = tuple(getattr(fields, "sigma_m_h" + a) for a in "xyz")
    updated = _incident_h_step(
        {c: jnp.asarray(state[c]) for c in _FIELD_COMPONENTS_3D},
        tuple(map(jnp.asarray, sigma)),
        float(dt),
        resolution=resolution,
        grid=grid,
    )
    after: dict[str, np.ndarray] = dict(
        zip(components, map(np.asarray, updated), strict=True)
    )
    tensors = getattr(fields, "magnetic_tensors", None)
    if tensors is None:
        tensors = getattr(
            getattr(fields, "material_grid", None), "magnetic_tensors", {}
        )
    if not tensors:
        return after
    from beamz.const import MU_0
    from beamz.constitutive import apply_tensor_dense, lossy_tensor_inverse

    # Recover the semi-implicit vacuum increment before applying the packed
    # inverse permeability. The incident wave must follow the propagation law.
    losses = {
        c: dt * np.asarray(v, dtype=np.float64) / (2.0 * MU_0)
        for c, v in zip(components, sigma, strict=True)
    }
    diagonal, cross = lossy_tensor_inverse(
        {c: tensors["mu_" + c.lower()] for c in components},
        tensors["mu_cell"],
        losses,
        "Cell",
    )
    increments = []
    for c, beta in losses.items():
        old = np.asarray(state[c])
        delta = (after[c] - (1.0 - beta) / (1.0 + beta) * old) * (1.0 + beta)
        increments.append(jnp.asarray(delta - 2.0 * beta * old))
    widths = None
    if grid is not None and grid.metric_kind != "isotropic_uniform":
        widths = tuple(np.asarray(grid.cell_widths(a)) for a in "xyz")
    mapped = apply_tensor_dense(
        tuple(increments),
        tuple(jnp.asarray(diagonal[c]) for c in components),
        jnp.asarray(cross),
        components,
        "Cell",
        cell_widths=widths,
    )
    return {
        c: np.asarray(state[c]) + np.asarray(m)
        for c, m in zip(components, mapped, strict=True)
    }


@partial(
    jax.jit, static_argnames=("dt", "resolution", "grid", "edges", "regions", "coupled")
)
def _incident_e_step(
    state, magnetic, materials, dt, *, resolution, grid, edges, regions, coupled
):
    ex, ey, ez = (state[c] for c in _E_COMPONENTS_3D)
    hx, hy, hz = (magnetic[c] for c in _H_COMPONENTS_3D)
    kwargs = dict(
        ex_shape=ex.shape,
        ey_shape=ey.shape,
        ez_shape=ez.shape,
        boundary_views=lattice.build_h_boundary_views_for_e_3d(hx, hy, hz, edges),
    )
    curls = (
        lattice.curl_h_to_e_3d(hx, hy, hz, resolution, **kwargs)
        if grid is None or grid.metric_kind == "isotropic_uniform"
        else lattice.curl_h_to_e_3d_metric(hx, hy, hz, grid, **kwargs)
    )
    if coupled:
        from beamz.constitutive import advance_e_tensor_dense

        return advance_e_tensor_dense(
            (ex, ey, ez),
            curls,
            materials[0],
            materials[1],
            _E_COMPONENTS_3D,
            dt,
            cell_widths=(
                tuple(np.asarray(grid.cell_widths(a)) for a in "xyz")
                if grid is not None and grid.metric_kind != "isotropic_uniform"
                else None
            ),
        )
    return tuple(
        lattice.advance_e_field(
            field, curl, sigma, epsilon, dt, tuple(slice(*bounds) for bounds in region)
        )
        for field, curl, (sigma, epsilon), region in zip(
            (ex, ey, ez), curls, materials, regions, strict=True
        )
    )


def advance_incident_e_3d(
    fields, state, h_next, dt, *, resolution: float
) -> dict[str, np.ndarray]:
    """Advance a static incident state with one compiled E half-step."""
    from beamz.devices._boundary_compile import resolve_metallic_edges
    from beamz.devices.modes.constitutive import has_cross_terms

    tensors = getattr(fields, "yee_tensors", None)
    if tensors is None:
        tensors = getattr(getattr(fields, "material_grid", None), "yee_tensors", {})
    coupled = has_cross_terms(tensors)
    if coupled:
        from beamz.constitutive import electric_tensor_coefficients

        if any(np.any(np.asarray(getattr(fields, "sig_" + a)) != 0) for a in "xyz"):
            raise ValueError("Tensor incident fields require lossless electric updates")
        diagonal, cross = electric_tensor_coefficients(tensors)
        materials = (tuple(jnp.asarray(v) for v in diagonal), jnp.asarray(cross))
    else:
        materials = tuple(
            (
                jnp.asarray(getattr(fields, "sig_" + a)),
                jnp.asarray(getattr(fields, "eps_" + a)),
            )
            for a in "xyz"
        )
    updated = _incident_e_step(
        {c: jnp.asarray(state[c]) for c in _E_COMPONENTS_3D},
        {c: jnp.asarray(h_next[c]) for c in _H_COMPONENTS_3D},
        materials,
        float(dt),
        resolution=resolution,
        grid=getattr(fields, "geometry", None),
        edges=frozenset(
            resolve_metallic_edges(getattr(fields, "boundaries", None), is_3d=True)
        ),
        regions=()
        if coupled
        else tuple(
            tuple((s.start, s.stop, s.step) for s in getattr(fields, "region_" + a))
            for a in "xyz"
        ),
        coupled=coupled,
    )
    return dict(zip(_E_COMPONENTS_3D, map(np.asarray, updated), strict=True))


def _incident_targets(
    field_profile: FieldProfile3D,
    fields,
    dt: float,
    resolution: float,
    max_shift: int,
    electric: bool,
    dtype: DTypeLike = np.complex128,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Project the required unrestricted half-steps before allocating the masked fields."""

    def incident(masked):
        return build_incident_3d_phasor_state(
            field_profile,
            fields,
            resolution=resolution,
            t_e=0.0,
            dtype=dtype,
            t_h=-0.5 * dt,
            masked=masked,
            max_shift=max_shift,
        )

    def launched(state):
        return mask_incident_3d_state_to_launched_side(
            field_profile, state, resolution=resolution
        )

    full = incident(False)
    h_full = advance_incident_h_3d(fields, full, dt, resolution=resolution)
    e_target = {}
    if electric:
        for component in _H_COMPONENTS_3D:
            del full[component]
        e_target = launched(
            advance_incident_e_3d(fields, full, h_full, dt, resolution=resolution)
        )
    del full
    h_target = launched(h_full)
    del h_full

    return incident(True), h_target, e_target


def compute_discrete_3d_phasor_residuals(
    field_profile: FieldProfile3D,
    fields,
    *,
    resolution: float,
    max_shift: int,
    dt: float,
    magnetic: bool = True,
    electric: bool = True,
    masked_state: dict[str, np.ndarray] | None = None,
) -> tuple[ModeSource3DResidual, ...]:
    """Compute launched-side residuals, sharing the incident H half-step."""
    return _incident_residuals(**locals())[0]


def _incident_residuals(
    field_profile,
    fields,
    *,
    resolution,
    max_shift,
    dt,
    magnetic=True,
    electric=True,
    masked_state=None,
):
    # Keep the actual solve window with its masked half-steps for launch power.
    context = local_3d_phasor_context(
        field_profile, fields, resolution=resolution, max_shift=max_shift
    )
    component_indices = None
    if context is not None:
        field_profile, fields, component_indices = context

    def residuals(target, current, timing):
        if masked_state is not None:
            masked_state.update(current)
        return dense_3d_delta_residuals(
            {c: target[c] - current[c] for c in target},
            timing=timing,
            component_indices=component_indices,
        )

    masked, h_target, e_target = _incident_targets(
        field_profile,
        fields,
        dt,
        resolution,
        max_shift,
        electric,
        jax.dtypes.canonicalize_dtype(np.complex128),
    )
    result = ()
    if magnetic:
        result = residuals(
            h_target,
            advance_incident_h_3d(fields, masked, dt, resolution=resolution),
            "h",
        )
    if electric:
        for component in _H_COMPONENTS_3D:
            del masked[component]
        result += residuals(
            e_target,
            advance_incident_e_3d(fields, masked, h_target, dt, resolution=resolution),
            "e",
        )
    return result, context
