"""Shared coordinate reconstruction for detached monitor analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from beamz.devices._placement import SnappedRegion, snap_plane_region_grid
from beamz.lattice import (
    common_grid_shape_3d,
    component_coordinates_2d_um,
    component_coordinates_3d_um,
    component_coordinates_rectilinear,
    yee_plane_coordinates_3d,
)


def _component_coordinates(
    name: str,
    shape: tuple[int, ...],
    step_um: float,
    grid: Any,
    *,
    plane: str = "",
    polarization: str = "tm",
    unit: float = 1.0,
) -> dict[str, np.ndarray]:
    # Rectilinear edges are in metres. Uniform Yee coordinates are in micrometres.
    if grid is not None:
        values = component_coordinates_rectilinear(
            name, grid, plane=plane or None, polarization=polarization
        )
        return values if unit == 1.0 else {axis: v / unit for axis, v in values.items()}
    values = (
        component_coordinates_2d_um(name, shape, step_um, plane, polarization)
        if plane
        else component_coordinates_3d_um(name, shape, step_um)
    )
    return {axis: v * (1e-6 / unit) for axis, v in values.items()}


def monitor_plane_coordinates_3d(
    metadata,
    monitor,
    *,
    region: SnappedRegion | None = None,
) -> tuple[SnappedRegion, np.ndarray, np.ndarray]:
    """Reconstruct the exact compiled coordinates for a 3D monitor plane."""
    grid = getattr(metadata, "grid", None)
    if region is None:
        if grid is not None:
            region = snap_plane_region_grid(
                center=monitor.center,
                size=monitor.size,
                plane_normal=monitor.plane_normal,
                grid=grid,
            )
        else:
            shape = common_grid_shape_3d(getattr(metadata, "fields", None))
            step = float(metadata.resolution)
            region = monitor.get_snapped_region(
                dx=step, dy=step, dz=step, field_shape=shape
            )
            if region is None:
                raise ValueError("3D analysis plane requires a snapped monitor region.")
    coord0, coord1 = yee_plane_coordinates_3d(
        monitor.center, monitor.size, monitor.plane_normal, region, grid=grid
    )
    return region, np.asarray(coord0, dtype=float), np.asarray(coord1, dtype=float)


def _axis_extent(values: Any, *, fallback_step: float) -> tuple[float, float]:
    coordinates = np.asarray(values, dtype=float)
    if coordinates.size == 0:
        raise ValueError("Recorded field coordinates are empty.")
    step = (
        float(np.nanmedian(np.diff(coordinates)))
        if coordinates.size > 1
        else float(fallback_step)
    )
    return (
        float(coordinates[0] - 0.5 * step),
        float(coordinates[-1] + 0.5 * step),
    )


__all__ = ["monitor_plane_coordinates_3d"]
