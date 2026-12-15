"""Shared coordinate reconstruction for detached monitor analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from beamz import lattice
from beamz.devices._placement import SnappedRegion, _monitor_plane


def _field_coordinates(metadata, name: str, shape: tuple[int, ...]):
    """Return public Yee coordinates in metres for a saved domain field."""
    # Rectilinear edges are in metres. Uniform Yee coordinates are in micrometres.
    grid, raw_shape = metadata.grid, metadata.fields.grid_shape
    plane = metadata.plane_2d if len(shape) == 2 else None
    if grid is not None:
        values = lattice.component_coordinates_rectilinear(
            name, grid, plane=plane, polarization=metadata.polarization_2d
        )
    else:
        dx = metadata.resolution
        if plane:
            values = lattice.component_coordinates_2d_um(
                name, raw_shape, dx * 1e6, plane, metadata.polarization_2d
            )
        else:
            domain = raw_shape if len(raw_shape) == 3 else shape
            values = lattice.component_coordinates_3d_um(name, domain, float(dx / 1e-6))
        for samples in values.values():
            samples *= 1e-6
    return lattice.coordinates_in_public_frame(values, metadata.coordinate_offset)


def monitor_plane_coordinates_3d(
    metadata,
    monitor,
    *,
    region: SnappedRegion | None = None,
) -> tuple[SnappedRegion, np.ndarray, np.ndarray]:
    """Reconstruct the exact compiled coordinates for a 3D monitor plane."""
    grid = getattr(metadata, "grid", None)
    if region is None:
        shape = (
            lattice.common_grid_shape_3d(getattr(metadata, "fields", None))
            if grid is None
            else None
        )
        region = _monitor_plane(
            monitor, grid, getattr(metadata, "resolution", None), shape
        )
    rows, columns = lattice.yee_plane_coordinates_3d(
        monitor.center, monitor.size, monitor.plane_normal, region, grid=grid
    )
    return region, rows, columns


def _axis_extent(values: Any, *, fallback_step: float) -> tuple[float, float]:
    coordinates = np.asarray(values, dtype=float)
    if coordinates.size == 0:
        raise ValueError("Recorded field coordinates are empty.")
    step = np.nanmedian(np.diff(coordinates)) if coordinates.size > 1 else fallback_step
    half = 0.5 * float(step)
    return float(coordinates[0] - half), float(coordinates[-1] + half)


def _image_extent_um(coords, horizontal, vertical, *, origin=None, resolution=None):
    offsets = {} if origin is None else dict(zip("xyz", origin, strict=True))
    step = 1.0 if resolution is None else resolution / 1e-6

    def limits(axis):
        samples = np.asarray(coords[axis], dtype=float)
        if not samples.size and resolution is None:
            return 0.0, 1.0
        return _axis_extent(
            (samples - offsets.get(axis, 0.0)) / 1e-6, fallback_step=step
        )

    return (*limits(horizontal), *limits(vertical))


def _edge_extent(x_edges, y_edges):
    return x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]


def _um_labels(horizontal, vertical):
    return dict(xlabel=f"{horizontal} (um)", ylabel=f"{vertical} (um)")


def _monitor_plane_edges(metadata, monitor, region, origin):
    """Use the recorded aperture for both DFT images and recorder videos."""
    vertical, horizontal = lattice.plane_axes_3d(monitor.plane_normal)
    shape = getattr(monitor, "_compiled_dft_shape_3d", None)
    grid = metadata.grid
    if grid is None:
        region, rows, columns = monitor_plane_coordinates_3d(
            metadata, monitor, region=region
        )
        height, width = (rows.size, columns.size) if shape is None else map(int, shape)
        x = _axis_extent(columns[:width], fallback_step=metadata.resolution)
        y = _axis_extent(rows[:height], fallback_step=metadata.resolution)
    else:
        if region is None:
            region = _monitor_plane(monitor, grid, None, None)
        # Read only the saved aperture. The extra endpoint bounds its last cell.
        y, x = (
            grid.axis_edges(axis)[span.start : span.stop + 1]
            for axis, _, span in lattice._plane_spans(monitor.plane_normal, region)
        )
        height, width = (
            (max(0, len(y) - 1), max(0, len(x) - 1))
            if shape is None
            else map(int, shape)
        )
    public = lattice.coordinates_in_public_frame({horizontal: x, vertical: y}, origin)
    for edges in public.values():
        edges /= 1e-6
    return region, (height, width), public[horizontal], public[vertical]


__all__ = ["monitor_plane_coordinates_3d"]
