"""Planar launched-side TF/SF residual machinery for 3D sources."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from beamz import lattice
from beamz._plane_array import physical_crop
from beamz._region_array import active_bounds, any_nonzero
from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import readonly_array
from beamz.devices.modes.fields import (
    AXES,
    ComponentIndex,
    _axis_coordinate,
    _axis_index,
    _axis_positions,
    _phase_delay,
)
from beamz.devices.modes.plane import _shift_3d_index

from .specs import FieldProfile3D

_E_COMPONENTS_3D, _H_COMPONENTS_3D = (
    lattice._FIELD_COMPONENTS[:3],
    lattice._FIELD_COMPONENTS[3:],
)


def _shifted_planes(
    index: ComponentIndex | None, axis: str, shape: tuple[int, ...], max_shift: int
) -> range:
    """The same clipped support drives both the incident field and its local crop."""
    plane = _axis_index(index, axis)
    if plane is None:
        return range(0)
    radius = max(1, int(max_shift))
    return range(
        max(0, plane - radius), min(shape["zyx".index(axis)], plane + radius + 1)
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


def _carrier(field_profile, fields, resolution, t_e, t_h):
    """Bind the same signed propagation and Yee time gauge for both directions."""
    if field_profile.k_axis is None:
        raise RuntimeError(
            "3D incident state requested without discrete launch metadata"
        )
    grid = _metric_grid(getattr(fields, "geometry", None))
    omega = float(field_profile.omega)

    def phase(name, index):
        coordinate = _axis_coordinate(name, index, field_profile.axis, resolution, grid)
        delay = _phase_delay(
            omega, field_profile.k_axis, coordinate - field_profile.phase_ref_coord
        )
        time = t_e if name[0] == "E" else t_h
        return coordinate, omega * (float(time) - delay)

    return phase


def _launched(profile, name, coordinate, *, origin=0.0):
    stagger = lattice.component_axis_offsets_3d(name)[profile.axis]
    reference = profile.phase_ref_coord if stagger else profile.phase_plane_coord
    return profile.direction_sign * (coordinate - (reference - origin)) >= -1e-12


def _metric_grid(grid: RectilinearGrid | None) -> RectilinearGrid | None:
    return (
        grid if grid is not None and grid.metric_kind != "isotropic_uniform" else None
    )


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
    plane_offset: int = 0,
) -> dict[str, np.ndarray]:
    """Construct a complex carrier phasor for a local 3D incident field."""
    axis = field_profile.axis
    phase = _carrier(field_profile, fields, resolution, t_e, t_h)
    pos = "zyx".index(axis)
    field_arrays = {
        name: np.zeros(getattr(fields, name).shape, dtype=dtype)
        for name in lattice._FIELD_COMPONENTS
    }
    for name, profile in field_profile.components.items():
        index = field_profile.indices.get(name)
        if index is None:
            continue
        target = field_arrays[name]
        source = np.asarray(profile, dtype=np.complex128)
        if source.size and not any(source.strides):
            source = source[(0,) * source.ndim]
        support = list(index)
        for plane in _shifted_planes(index, axis, target.shape, max_shift):
            coordinate, angle = phase(name, plane + plane_offset)
            if not masked or _launched(field_profile, name, coordinate):
                support[pos] = plane
                target[tuple(support)] = source * np.exp(1j * angle)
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
    phase = _carrier(field_profile, fields, resolution, t_e, t_h)
    axis = field_profile.axis
    axis_pos = "zyx".index(axis)
    out: dict[str, np.ndarray] = {}
    for component in lattice._FIELD_COMPONENTS:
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
        _, angle = phase(component, axis_idx)
        out[component] = plane[transverse] * np.exp(-1j * angle)
    return out


def launched_side_component_mask_3d(
    field_profile: FieldProfile3D,
    component: str,
    shape: tuple[int, int, int],
    *,
    resolution: float,
    plane_offset: int = 0,
) -> np.ndarray:
    """Return a broadcast mask for the component-local launched side."""
    axis = field_profile.axis
    position = "zyx".index(axis)
    coordinates = _axis_positions(
        component,
        np.arange(plane_offset, plane_offset + shape[position]),
        axis,
        resolution,
        _metric_grid(field_profile.grid),
        extend=True,
    )
    mask = _launched(field_profile, component, coordinates)
    return np.moveaxis(mask[:, None, None], 0, position)


def mask_incident_3d_state_to_launched_side(
    field_profile: FieldProfile3D,
    state: dict[str, np.ndarray],
    *,
    resolution: float,
    plane_offset: int = 0,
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
            plane_offset=plane_offset,
        )
        out[component] = np.where(mask, arr, np.zeros((), dtype=arr.dtype))
    return out


_Value = TypeVar("_Value")


def _zyx(values: Iterable[_Value]) -> tuple[_Value, _Value, _Value]:
    depth, row, column = values
    return depth, row, column


def component_slices_to_cell_bbox(
    component: str, index: tuple[slice, slice, slice]
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    offsets = lattice.component_axis_offsets_3d(component)
    return _zyx(
        (part.start or 0, (part.stop or part.start or 0) + bool(offsets[axis]))
        for axis, part in zip("zyx", index, strict=True)
    )


def crop_local_residual(
    component: str,
    timing: str,
    local_index: tuple[slice, slice, slice],
    residual: np.ndarray,
    *,
    atol: float = 1e-30,
) -> ModeSource3DResidual | None:
    values = np.asarray(residual, dtype=np.complex128)
    mask = np.abs(values) > float(atol)
    if not np.any(mask):
        return None
    crop = lattice._YeeWindow.from_bounds(active_bounds(mask)).cells
    origin = lattice._YeeWindow(local_index).origin
    return ModeSource3DResidual(
        component, timing, _shift_3d_index(crop, origin), values[crop]
    )


def normalize_3d_component_index(
    index: tuple, shape: tuple[int, int, int]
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
    return _zyx(out)


def component_slices_from_cell_bounds(
    component: str,
    cell_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    field_shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    # Complete Yee supports include both bounding nodes on zero-offset axes.
    window = lattice._YeeWindow.from_bounds(cell_bounds)
    return _zyx(window.component(component, field_shape))


def shift_3d_component_index_to_local(
    index: tuple,
    component_slice: tuple[slice, slice, slice],
    field_shape: tuple[int, int, int],
) -> tuple:
    normalized = normalize_3d_component_index(index, field_shape)
    origin = tuple(-(part.start or 0) for part in component_slice)
    shifted = _shift_3d_index(normalized, origin)
    return tuple(
        span if isinstance(item, slice) else span.start
        for item, span in zip(index, shifted, strict=True)
    )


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
    return _zyx(out)


def _incident_tensors(fields, family):
    tensors = getattr(fields, family, None)
    if tensors is not None:
        return tensors
    return getattr(getattr(fields, "material_grid", None), family, {})


def _interface_window(window, profile, resolution):
    """Keep the two curl stencils that straddle the launch discontinuity."""
    pos = "zyx".index(profile.axis)
    origin = window.origin[pos]
    # The two complementary Yee offsets cover all six component masks.
    cuts = []
    for name in ("Ex", "Hx"):
        length = lattice.component_shape_3d(name, window.shape)[pos]
        coords = _axis_positions(
            name, np.arange(length), profile.axis, resolution, None
        )
        mask = _launched(profile, name, coords, origin=origin * resolution)
        changes = np.flatnonzero(mask[1:] != mask[:-1])
        if changes.size != 1:
            return window
        cuts.append(origin + int(changes[0]) + 1)
    # A same-side stencil cancels exactly. An E update at the interface
    # needs H on either side, and H itself reads two adjacent E planes.
    lo, hi = min(cuts) - 1, max(cuts) + 1
    if lo <= origin or hi >= window.cells[pos].stop:
        return window
    if any(
        isinstance(index[pos], slice) or not lo <= int(index[pos]) < hi
        for index in profile.indices.values()
        if index is not None
    ):
        return window
    cells = list(window.cells)
    cells[pos] = slice(lo, hi)
    return lattice._YeeWindow(tuple(cells))


def local_3d_phasor_context(
    field_profile: FieldProfile3D,
    fields,
    *,
    resolution: float,
    max_shift: int,
    residual_only: bool = False,
):
    geometry = _metric_grid(getattr(fields, "geometry", None))
    axis = field_profile.axis
    axis_pos = "zyx".index(axis)
    field_shapes = {
        name: getattr(fields, name).shape for name in lattice._FIELD_COMPONENTS
    }
    for shape in field_shapes.values():
        if len(shape) != 3:
            raise ValueError(f"Expected a 3D shape, got {shape!r}.")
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
    window = lattice._YeeWindow.from_bounds(
        (
            max(0, min(span[0] for span in spans) - 4),
            min(size, max(span[1] for span in spans) + 4),
        )
        for size, spans in zip(grid_shape, zip(*boxes, strict=True), strict=True)
    )
    # Preserve the original coordinate gauge, including its rounding, when
    # reducing the material and incident buffers to the interface.
    original = window.origin[axis_pos]
    offset = 0.0 if geometry is not None else float(original) * float(resolution)
    if (
        residual_only
        and geometry is None
        and not _incident_tensors(fields, "yee_tensors")
        and not _incident_tensors(fields, "magnetic_tensors")
    ):
        window = _interface_window(window, field_profile, resolution)
    cell_shape = window.shape
    component_slices = {}
    for name, shape in field_shapes.items():
        slices = window.component(name, shape)
        if any(part.stop <= part.start for part in slices):
            return None
        if geometry is not None and slices != window.component(name):
            return None
        component_slices[name] = slices

    local_geometry = None
    if geometry is not None:
        # Keep absolute parent coordinates and the parent metric class. All
        # six cropped supports must span the same complete cells and nodes.
        local_geometry = _CroppedRectilinearGrid(
            *window.edges(geometry), parent_metric_kind=str(geometry.metric_kind)
        )

    local_fields = SimpleNamespace(
        plane_offset=window.origin[axis_pos] - original,
        boundaries=getattr(fields, "boundaries", None),
        permittivity=np.empty(cell_shape, dtype=fields.permittivity.dtype),
    )
    if local_geometry is not None:
        local_fields.geometry = local_geometry

    for component, slices in component_slices.items():
        shape = lattice._YeeWindow(slices).shape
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

    for family, phase, centered, box in (
        ("yee_tensors", "E", "eps_node", window.nodes),
        ("magnetic_tensors", "H", "mu_cell", window.cells),
    ):
        cropped = {}
        for name, values in _incident_tensors(fields, family).items():
            region = box if name == centered else component_slices[phase + name[-1]]
            if phase == "H":
                values = np.asarray(values)
            cropped[name] = np.asarray(values[(slice(None), *region)])
        setattr(local_fields, family, cropped)

    local_indices = {
        component: shift_3d_component_index_to_local(
            index, component_slices[component], field_shapes[component]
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
    out = []
    for component, values in delta.items():
        index = (
            component_indices[component]
            if component_indices is not None
            else (slice(None), slice(None), slice(None))
        )
        residual = crop_local_residual(component, timing, index, values)
        if residual is not None:
            out.append(residual)
    return tuple(out)


def _cell_widths(grid):
    return None if grid is None else tuple(grid.cell_widths(axis) for axis in AXES)


def _host_incident_state(values):
    # The incident phasor is a one-off local host solve. Avoid compiling
    # two XLA executables for every different aperture and crop shape.
    return not jax.config.read("jax_enable_x64") and all(
        isinstance(v, np.ndarray) and v.dtype == np.complex64 for v in values
    )


def _lossless_incident_e(electric, magnetic, permittivity, dt, resolution):
    """Uniform-grid curl(H) with the default repeated outer H samples."""
    from beamz.const import EPS_0

    def derivative(component, axis):
        pads = [(0, 0)] * 3
        pads[axis] = (1, 1)
        values = np.pad(magnetic[component], pads, mode="edge")
        return np.diff(values, axis=axis) / np.float32(resolution)

    updated = {}
    for name, field, eps, (first, second) in zip(
        _E_COMPONENTS_3D, electric, permittivity, lattice.CURL_TERMS, strict=True
    ):
        curl = derivative(*first) - derivative(*second)
        step = np.float32(dt) / (np.float32(EPS_0) * eps)
        updated[name] = field + step * curl
    return updated


@partial(jax.jit, static_argnames=("dt", "resolution", "grid"))
def _incident_h_step(state, sigma, dt, *, resolution, grid):
    electric, magnetic = state[:3], state[3:]
    curls = lattice._curl_3d(electric, resolution, grid)
    return tuple(
        lattice.advance_h_field(field, curl, loss, dt)
        for field, curl, loss in zip(magnetic, curls, sigma, strict=True)
    )


def advance_incident_h_3d(
    fields, state, dt, *, resolution: float
) -> dict[str, np.ndarray]:
    """Advance a static incident state with one H half-step."""
    grid = _metric_grid(getattr(fields, "geometry", None))
    components = _H_COMPONENTS_3D
    sigma = tuple(getattr(fields, "sigma_m_h" + a) for a in "xyz")
    tensors = _incident_tensors(fields, "magnetic_tensors")
    if (
        grid is None
        and not tensors
        and _host_incident_state(state.values())
        and not any(map(any_nonzero, sigma))
    ):
        from beamz.const import MU_0

        curls = lattice.curl_e_to_h_3d(
            state["Ex"], state["Ey"], state["Ez"], np.float32(resolution)
        )
        return {
            c: state[c] - np.float32(dt / MU_0) * curl
            for c, curl in zip(components, curls, strict=True)
        }
    updated = _incident_h_step(
        tuple(jnp.asarray(state[c]) for c in lattice._FIELD_COMPONENTS),
        tuple(map(jnp.asarray, sigma)),
        float(dt),
        resolution=resolution,
        grid=grid,
    )
    after = dict(zip(components, map(np.asarray, updated), strict=True))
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
    increments = tuple(
        jnp.asarray((1.0 + beta) * (after[name] - np.asarray(state[name])))
        for name, beta in losses.items()
    )
    mapped = apply_tensor_dense(
        increments,
        tuple(jnp.asarray(diagonal[c]) for c in components),
        jnp.asarray(cross),
        components,
        "Cell",
        cell_widths=_cell_widths(grid),
    )
    return {
        c: np.asarray(state[c]) + np.asarray(m)
        for c, m in zip(components, mapped, strict=True)
    }


@partial(jax.jit, static_argnames=("dt", "resolution", "grid", "edges", "regions"))
def _incident_e_step(
    electric, magnetic, materials, dt, *, resolution, grid, edges, regions
):
    curls = lattice._curl_h(
        magnetic,
        resolution,
        grid,
        shapes=tuple(field.shape for field in electric),
        views=lattice.build_h_boundary_views_for_e_3d(*magnetic, metallic_edges=edges),
    )
    if regions is None:
        from beamz.constitutive import advance_e_tensor_dense

        diagonal, cross = materials
        return advance_e_tensor_dense(
            electric,
            curls,
            diagonal,
            cross,
            _E_COMPONENTS_3D,
            dt,
            cell_widths=_cell_widths(grid),
        )
    return tuple(
        lattice.advance_e_field(
            field, curl, sigma, epsilon, dt, tuple(slice(*bounds) for bounds in region)
        )
        for field, curl, (sigma, epsilon), region in zip(
            electric, curls, materials, regions, strict=True
        )
    )


def advance_incident_e_3d(
    fields, state, h_next, dt, *, resolution: float
) -> dict[str, np.ndarray]:
    """Advance a static incident state with one E half-step."""
    from beamz.devices._boundary_compile import resolve_metallic_edges
    from beamz.devices.modes.constitutive import has_cross_terms

    tensors = _incident_tensors(fields, "yee_tensors")
    grid = _metric_grid(getattr(fields, "geometry", None))
    edges = frozenset(
        resolve_metallic_edges(getattr(fields, "boundaries", None), is_3d=True)
    )
    electric = tuple(state[c] for c in _E_COMPONENTS_3D)
    magnetic = tuple(h_next[c] for c in _H_COMPONENTS_3D)
    regions = None
    if has_cross_terms(tensors):
        from beamz.constitutive import electric_tensor_coefficients

        if any(any_nonzero(getattr(fields, "sig_" + a)) for a in "xyz"):
            raise ValueError("Tensor incident fields require lossless electric updates")
        diagonal, cross = electric_tensor_coefficients(tensors)
        materials = (tuple(map(jnp.asarray, diagonal)), jnp.asarray(cross))
    else:
        regions = tuple(
            tuple((s.start, s.stop, s.step) for s in getattr(fields, "region_" + axis))
            for axis in AXES
        )
        if (
            grid is None
            and not edges
            and _host_incident_state(electric + magnetic)
            and all(
                slice(*bounds).indices(size) == (0, size, 1)
                for field, region in zip(electric, regions, strict=True)
                for bounds, size in zip(region, field.shape, strict=True)
            )
            and not any(any_nonzero(getattr(fields, "sig_" + a)) for a in AXES)
        ):
            eps = tuple(np.asarray(getattr(fields, "eps_" + a)) for a in AXES)
            if all(v.dtype == np.float32 for v in eps):
                return _lossless_incident_e(electric, magnetic, eps, dt, resolution)
        materials = tuple(
            tuple(jnp.asarray(getattr(fields, key + axis)) for key in ("sig_", "eps_"))
            for axis in AXES
        )
    updated = _incident_e_step(
        tuple(map(jnp.asarray, electric)),
        tuple(map(jnp.asarray, magnetic)),
        materials,
        float(dt),
        resolution=resolution,
        grid=grid,
        edges=edges,
        regions=regions,
    )
    return dict(zip(_E_COMPONENTS_3D, map(np.asarray, updated), strict=True))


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


def _constant_aperture(profile, fields):
    """Contract only translationally identical interior Yee stencils."""
    if (
        getattr(fields, "geometry", None) is not None
        or fields.yee_tensors
        or fields.magnetic_tensors
        or set(profile.components) != set(lattice._FIELD_COMPONENTS)
        or any(
            not isinstance(v, np.ndarray) or v.ndim != 2 or any(v.strides)
            for v in profile.components.values()
        )
        or set(profile.indices) != set(lattice._FIELD_COMPONENTS)
    ):
        return None
    pos = "zyx".index(profile.axis)
    bounds = {}
    slices = list(profile.indices.values())
    if any(idx is None or len(idx) != 3 for idx in slices):
        return None
    for axis in range(3):
        if axis == pos:
            continue
        spans = [idx[axis] for idx in slices]
        if any(
            not isinstance(span, slice) or span.step not in (1, None) for span in spans
        ):
            return None
        # The H and E differences move at most two sites transversely.
        # Leave three unchanged sites on each side and repeat the center.
        lo = max(span.start for span in spans) + 3
        hi = min(span.stop for span in spans) - 3
        if hi - lo < 16:
            return None
        bounds[axis] = lo, hi - lo - 1

    def trim(shape):
        return tuple(
            slice(0, n - bounds.get(i, (0, 0))[1]) for i, n in enumerate(shape)
        )

    data = vars(fields).copy()
    for c in lattice._FIELD_COMPONENTS:
        shp = getattr(fields, c).shape
        data[c] = getattr(fields, c)[trim(shp)]
        if c[0] == "E":
            region = "region_" + c[-1]
            if any(
                k.indices(n) != (0, n, 1)
                for k, n in zip(data[region], shp, strict=True)
            ):
                return None
            data[region] = trim(shp)
        for family in ("eps_", "sig_") if c[0] == "E" else ("sigma_m_h",):
            key = family + c[-1]
            v = data[key]
            if v.dtype not in (np.float32, np.float64) or v.shape != shp:
                return None
            bits = v.view("u" + str(v.itemsize))
            ref = tuple(slice(None) if i == pos else slice(0, 1) for i in range(3))
            if not np.all(bits == bits[ref]):
                return None
            data[key] = v[trim(shp)]
    data["permittivity"] = fields.permittivity[trim(fields.permittivity.shape)]
    indices = {}
    components = {}
    for c, v in profile.components.items():
        index = list(profile.indices[c])
        for i, (_, n) in bounds.items():
            index[i] = slice(index[i].start, index[i].stop - n)
        indices[c] = tuple(index)
        lengths = tuple(index[i].stop - index[i].start for i in bounds)
        if v.ndim != 2 or tuple(v.shape) != tuple(
            profile.indices[c][i].stop - profile.indices[c][i].start for i in bounds
        ):
            return None
        components[c] = np.broadcast_to(v[0, 0], lengths)
    return (
        replace(profile, indices=indices, components=components),
        SimpleNamespace(**data),
        bounds,
    )


def _expand_aperture(residual, indices, bounds):
    index = list(residual.index)
    values = residual.residual
    # Compare complex bits, including the sign of an otherwise zero component.
    # A uniform residual needs no expansion until source batching.
    bits = values.view("V16")
    constant = np.all(bits == bits.flat[0])
    for axis, (middle, extra) in bounds.items():
        center = middle + indices[residual.component][axis].start
        span = index[axis]
        if not constant and span.start <= center < span.stop:
            copies = np.ones(values.shape[axis], np.int64)
            copies[center - span.start] += extra
            values = np.repeat(values, copies, axis=axis)
        index[axis] = slice(
            span.start + extra * (span.start > center),
            span.stop + extra * (span.stop > center),
        )
    if constant:
        values = np.broadcast_to(values.flat[0], tuple(s.stop - s.start for s in index))
    return replace(residual, index=tuple(index), residual=values)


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
        field_profile,
        fields,
        resolution=resolution,
        max_shift=max_shift,
        residual_only=masked_state is None,
    )
    component_indices = None
    plane_offset = 0
    if context is not None:
        field_profile, fields, component_indices = context
        plane_offset = fields.plane_offset

    bounds = {}
    if context is not None and masked_state is None:
        compact = _constant_aperture(field_profile, fields)
        if compact is not None:
            field_profile, fields, bounds = compact

    def residuals(target, current, timing):
        if masked_state is not None:
            masked_state.update(current)
        return dense_3d_delta_residuals(
            {c: target[c] - current[c] for c in target},
            timing=timing,
            component_indices=component_indices,
        )

    # Project the unrestricted half-steps before allocating the masked fields.
    def incident(masked):
        return build_incident_3d_phasor_state(
            field_profile,
            fields,
            resolution=resolution,
            t_e=0.0,
            dtype=jax.dtypes.canonicalize_dtype(np.complex128),
            t_h=-0.5 * dt,
            masked=masked,
            plane_offset=plane_offset,
            max_shift=max_shift,
        )

    launched = partial(
        mask_incident_3d_state_to_launched_side,
        field_profile,
        resolution=resolution,
        plane_offset=plane_offset,
    )
    advance_h = partial(advance_incident_h_3d, fields, dt=dt, resolution=resolution)
    advance_e = partial(advance_incident_e_3d, fields, dt=dt, resolution=resolution)

    full = incident(False)
    h_full = advance_h(full)
    e_target = {}
    if electric:
        for component in _H_COMPONENTS_3D:
            del full[component]
        e_target = launched(advance_e(full, h_full))
    del full
    h_target = launched(h_full)
    del h_full

    masked = incident(True)
    result = ()
    if magnetic:
        result = residuals(h_target, advance_h(masked), "h")
    if electric:
        for component in _H_COMPONENTS_3D:
            del masked[component]
        result += residuals(e_target, advance_e(masked, h_target), "e")
    if bounds:
        result = tuple(_expand_aperture(r, component_indices, bounds) for r in result)
    return result, context
