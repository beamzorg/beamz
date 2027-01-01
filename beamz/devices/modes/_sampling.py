"""Physical sampling of the mode solver's native Yee components."""

from dataclasses import replace
from typing import Any

import numpy as np

from beamz.lattice import component_axis_offsets_3d, plane_axes_3d

from .fields import solver_axes
from .result import Result

TENSOR_ENTRIES = ("xx", "yy", "zz", "xy", "xz", "yz")


def tensor_pairs(axes):
    """Map each local symmetric tensor entry to its Cartesian component."""
    rotation = str.maketrans("xyz", "".join(axes))
    return {pair: "".join(sorted(pair.translate(rotation))) for pair in TENSOR_ENTRIES}


def solver_materials(normal, axes, epsilon, mu, *, spec=None):
    """Sample diagonal media on native sites and rotate both tensor indices.

    Input planes follow ``axes``. The solver always expects Cartesian tangents
    first, normal last. Coupled media use cell tensors, not staggered diagonals.
    """
    tangents = solver_axes(normal)
    transpose = tuple(axes.index(axis) for axis in tangents)
    coupled = spec is not None and (
        spec.offdiagonal_permittivity or spec.offdiagonal_permeability
    )
    scalar = epsilon["xx"] if spec is None or coupled else spec.scalar_permittivity
    vacuum = None if spec is None or coupled else np.ones_like(scalar)
    samples = {}
    if spec is not None and not coupled:
        samples = {**spec.component_permittivity, **spec.component_permeability}
    tensors = {}
    for local, physical in tensor_pairs((*tangents, normal)).items():
        diagonal = local[0] == local[1]
        if not diagonal and not coupled:
            continue
        for prefix, family, material, default in (
            ("eps_", "E", epsilon, scalar),
            ("mu_", "H", mu, vacuum),
        ):
            value = material.get(physical, default if diagonal else None)
            if value is not None:
                component = family + physical[0]
                if spec is None:
                    value = np.asarray(value, dtype=complex)
                    if value.shape != scalar.shape:
                        raise ValueError(
                            f"tensor material component has shape {value.shape}, expected {scalar.shape}"
                        )
                    value = cell_material_samples(
                        value if value.ndim == 2 else value[:, None], component, axes
                    )
                elif not coupled:
                    value = plane_material_samples(spec, component, samples, value)
                value = np.asarray(value, dtype=complex).transpose(transpose)
            tensors[prefix + local] = tensors[prefix + local[::-1]] = value
    return tensors


def _axis_edges(spec: Any, axis: str, *, unit=1.0) -> np.ndarray:
    if spec.grid is not None:
        edges = np.asarray(spec.grid.axis_edges(axis), dtype=float)
        return edges if unit == 1.0 else edges / unit
    count = spec.grid_shape["zyx".index(axis)]
    return np.arange(count + 1, dtype=float) * (spec.resolution / unit)


def native_coordinates(component, axes, edges):
    """Native solves omit the final boundary node on node-aligned axes."""
    offsets = component_axis_offsets_3d(component)
    return tuple(
        _center_nodes(edge, 0) if offsets[axis] else edge[:-1]
        for axis, edge in zip(axes, edges, strict=True)
    )


def _center_nodes(values: np.ndarray, dimension: int) -> np.ndarray:
    """Average adjacent Yee nodes without materializing either neighbour array."""
    nodes = np.moveaxis(values, dimension, 0)
    return np.moveaxis(0.5 * (nodes[:-1] + nodes[1:]), 0, dimension)


def dual_widths(widths):
    """Integrate nodal fields with half a cell at each aperture boundary."""
    return _center_nodes(np.pad(widths, 1), 0)


def _center_component(values, name, axes, *, pec_dims=None):
    """Center complete launch profiles or native profiles missing high PEC nodes."""
    offsets = component_axis_offsets_3d(name)
    for dimension, axis in enumerate(axes):
        if offsets[axis]:
            continue
        if pec_dims is not None:
            dimension = pec_dims.index(axis)
            padding = [(0, 0)] * values.ndim
            padding[dimension] = (0, 1)
            values = np.pad(values, padding)
        values = _center_nodes(values, dimension)
    return values


def collocate_result(result, axes, edges):
    """Interpolate native Yee fields onto common transverse cell centres.

    Missing high nodes have the homogeneous PEC value zero. All node-aligned
    components are either tangential E or normal H at that boundary.
    """
    coordinates = {
        axis: _center_nodes(edge, 0) for axis, edge in zip(axes, edges, strict=True)
    }
    fields = {}
    for name, data in result.field_components.items():
        if data.attrs.get("grid_sampling") == "cell_centres":
            fields[name] = data
            continue
        values = _center_component(
            np.asarray(data.values), name, axes, pec_dims=data.dims
        )
        fields[name] = data.copy(data=values).assign_coords(coordinates)
        fields[name].attrs = {**data.attrs, "grid_sampling": "cell_centres"}
    return replace(result, field_components=fields)


def _mode_planes(
    result: Result, normal: str, axes: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Select the frequency and normal plane once per component for all modes."""
    return {
        name: data.isel({"f": 0, normal: 0}, missing_dims="ignore")
        .transpose("mode_index", *axes)
        .values
        for name, data in result.field_components.items()
    }


def plane_material_samples(spec, component, values, fallback):
    """Extract propagation's component-specific materials on native solver sites."""
    shape = spec.scalar_permittivity.shape
    if component in values:
        array = np.asarray(values[component])
        dimension = "zyx".index(spec.axis)
        index = min(spec.plane_index, array.shape[dimension] - 1)
        plane = np.moveaxis(array, dimension, 0)[index]
        if spec.transverse_axes != plane_axes_3d(spec.axis):
            plane = plane.T
        return plane[: shape[0], : shape[1]]
    return cell_material_samples(fallback, component, spec.transverse_axes)


def cell_material_samples(values, component, axes):
    """Interpolate cell-centred material profiles onto native component sites."""
    plane = np.asarray(values)
    offsets = component_axis_offsets_3d(component)
    for dimension, axis in enumerate(axes):
        if offsets[axis] == 0:
            previous = np.maximum(np.arange(plane.shape[dimension]) - 1, 0)
            plane = 0.5 * (np.take(plane, previous, axis=dimension) + plane)
    return plane


def launch_samples(field, component, spec, *, interior_high=(False, False)):
    """Sample launch profiles, including the high node of an interior crop."""
    offsets = component_axis_offsets_3d(component)
    values = np.asarray(field, dtype=complex if np.iscomplexobj(field) else float)
    for dimension, axis in enumerate(spec.transverse_axes):
        cells = np.moveaxis(values, dimension, 0)
        # A cropped solve has a physical Yee node beyond its last cell.
        # At a domain boundary keep the compact one-sided launch support.
        extra = int(interior_high[dimension])
        if offsets[axis]:
            sampled = cells if extra else cells[:-1]
        else:
            edges = _axis_edges(spec, axis)
            centers = _center_nodes(edges, 0)
            slopes = np.diff(cells, axis=0) / np.diff(centers)[:, None]
            sampled = np.zeros(
                (len(cells) + extra, *cells.shape[1:]), dtype=cells.dtype
            )
            sampled[1 : len(cells)] = (
                cells[:-1] + slopes * (edges[1:-1] - centers[:-1])[:, None]
            )
        values = np.moveaxis(sampled, 0, dimension)
    return values
