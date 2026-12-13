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
    elif plane:
        local = lattice.component_coordinates_2d_um(
            name, raw_shape, metadata.resolution * 1e6, plane, metadata.polarization_2d
        )
        values = {axis: samples * 1e-6 for axis, samples in local.items()}
    else:
        values = lattice._component_coordinates_m(
            name, raw_shape if len(raw_shape) == 3 else shape, metadata.resolution, grid
        )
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
    coord0, coord1 = lattice.yee_plane_coordinates_3d(
        monitor.center, monitor.size, monitor.plane_normal, region, grid=grid
    )
    return region, np.asarray(coord0, dtype=float), np.asarray(coord1, dtype=float)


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
        values = (samples - offsets.get(axis, 0.0)) / 1e-6
        return _axis_extent(values, fallback_step=step)

    return (*limits(horizontal), *limits(vertical))


def _monitor_plane_edges(metadata, monitor, region, origin):
    """Use the recorded aperture for both DFT images and recorder videos."""
    region, rows, columns = monitor_plane_coordinates_3d(
        metadata, monitor, region=region
    )
    shape = getattr(monitor, "_compiled_dft_shape_3d", None)
    height, width = (rows.size, columns.size) if shape is None else map(int, shape)
    vertical, horizontal = lattice.plane_axes_3d(monitor.plane_normal)
    offsets = dict(zip("xyz", map(float, origin), strict=True))

    def edges(axis: str, coordinates: np.ndarray) -> np.ndarray:
        if metadata.grid is None:
            bounds = _axis_extent(coordinates, fallback_step=metadata.resolution)
            values = np.asarray(bounds)
        else:
            interval = region.axis_interval(axis)
            if interval is None:
                raise ValueError(
                    "A 3D DFT monitor is missing a tangential grid interval."
                )
            values = metadata.grid.axis_edges(axis)[interval.start : interval.stop + 1]
        return (values - offsets[axis]) / 1e-6

    return (
        region,
        (height, width),
        edges(horizontal, columns[:width]),
        edges(vertical, rows[:height]),
    )


__all__ = ["monitor_plane_coordinates_3d"]
