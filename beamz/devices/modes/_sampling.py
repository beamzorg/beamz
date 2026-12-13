"""Physical sampling of the mode solver's native Yee components."""

from dataclasses import replace
from typing import Any

import numpy as np

from beamz.lattice import component_axis_offsets_3d, plane_axes_3d

from .result import Result


def _axis_edges(spec: Any, axis: str) -> np.ndarray:
    if spec.grid is not None:
        return np.asarray(spec.grid.axis_edges(axis), dtype=float)
    count = spec.grid_shape["zyx".index(axis)]
    return np.arange(count + 1, dtype=float) * spec.resolution


def native_coordinates(component, axes, edges):
    """Native solves omit the final boundary node on node-aligned axes."""
    offsets = component_axis_offsets_3d(component)
    return tuple(
        0.5 * (edge[:-1] + edge[1:]) if offsets[axis] == 0.5 else edge[:-1]
        for axis, edge in zip(axes, edges, strict=True)
    )


def _center_nodes(values: np.ndarray, dimension: int) -> np.ndarray:
    """Average adjacent Yee nodes without materializing either neighbour array."""
    nodes = np.moveaxis(values, dimension, 0)
    return np.moveaxis(0.5 * (nodes[:-1] + nodes[1:]), 0, dimension)


def collocate_result(result, axes, edges):
    """Interpolate native Yee fields onto common transverse cell centres.

    Missing high nodes have the homogeneous PEC value zero. All node-aligned
    components are either tangential E or normal H at that boundary.
    """
    fields = {}
    for name, data in result.field_components.items():
        if data.attrs.get("grid_sampling") == "cell_centres":
            fields[name] = data
            continue
        values = np.asarray(data.values)
        coordinates = {}
        offsets = component_axis_offsets_3d(name)
        for axis, edge in zip(axes, edges, strict=True):
            dimension = data.dims.index(axis)
            if offsets[axis] == 0:
                padding = [(0, 0)] * values.ndim
                padding[dimension] = (0, 1)
                values = _center_nodes(np.pad(values, padding), dimension)
            coordinates[axis] = 0.5 * (edge[:-1] + edge[1:])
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
            previous = np.take(
                plane,
                np.maximum(np.arange(plane.shape[dimension]) - 1, 0),
                axis=dimension,
            )
            plane = 0.5 * (previous + plane)
    return plane


def launch_samples(field, component, spec):
    """Sample a cell-centred mode on the existing compact launch Yee support."""
    offsets = component_axis_offsets_3d(component)
    values = np.asarray(field, dtype=complex if np.iscomplexobj(field) else float)
    for dimension, axis in enumerate(spec.transverse_axes):
        edge = _axis_edges(spec, axis)
        source = 0.5 * (edge[:-1] + edge[1:])
        target = edge[:-1] if offsets[axis] == 0 else source[:-1]
        # At coincident cell centres only the last site falls outside the support.
        if (
            offsets[axis]
            and values.shape[dimension] == source.size
            and np.all(source[1:] > source[:-1])
        ):
            values = values[(slice(None),) * dimension + (slice(None, -1),)]
            continue
        values = np.apply_along_axis(
            lambda row, target=target, source=source: np.interp(
                target, source, row, left=0.0, right=0.0
            ),
            dimension,
            values,
        )
    return values
