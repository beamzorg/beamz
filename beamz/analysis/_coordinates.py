"""Shared coordinate reconstruction for detached monitor analysis."""

from __future__ import annotations

import numpy as np

from beamz.devices._placement import SnappedRegion, snap_plane_region_grid
from beamz.lattice import common_grid_shape_3d, plane_axes_3d, yee_plane_coordinates_3d


def monitor_plane_coordinates_3d(
    metadata,
    monitor,
    *,
    region: SnappedRegion | None = None,
) -> tuple[SnappedRegion, np.ndarray, np.ndarray]:
    """Reconstruct the exact compiled coordinates for a 3D monitor plane."""
    grid = getattr(metadata, "grid", None)
    if grid is not None:
        region = region or snap_plane_region_grid(
            center=monitor.center,
            size=monitor.size,
            plane_normal=monitor.plane_normal,
            grid=grid,
        )
        coord0, coord1 = yee_plane_coordinates_3d(
            monitor.center,
            monitor.size,
            monitor.plane_normal,
            region,
            grid=grid,
        )
    else:
        if region is None:
            fields = getattr(metadata, "fields", None)
            base_shape = common_grid_shape_3d(fields)
            resolution = float(metadata.resolution)
            region = monitor.get_snapped_region(
                dx=resolution,
                dy=resolution,
                dz=resolution,
                field_shape=base_shape,
            )
            if region is None:
                raise ValueError("3D analysis plane requires a snapped monitor region.")
        coord0, coord1 = yee_plane_coordinates_3d(
            monitor.center,
            monitor.size,
            monitor.plane_normal,
            region,
        )
    return region, np.asarray(coord0, dtype=float), np.asarray(coord1, dtype=float)


def monitor_plane_quadrature(data, grid):
    """Return colocated xyz samples and area weights in compiler order."""
    spec = data.monitor
    weights = data.integration_weights.reshape(-1)
    if data.sample_region is None or (weights.size and grid is None):
        raise ValueError("Projection requires the compiled monitor geometry.")
    # Uniform monitors use the requested aperture, even when it is off-grid.
    a, b = yee_plane_coordinates_3d(
        spec.center,
        spec.size,
        spec.plane_normal,
        data.sample_region,
        grid=grid if weights.size else None,
    )
    points = np.empty((a.size * b.size, 3))
    first, second = plane_axes_3d(spec.plane_normal)
    points[:, data.normal_axis] = spec.plane_position
    points[:, "xyz".index(first)] = np.repeat(a, b.size)
    points[:, "xyz".index(second)] = np.tile(b, a.size)
    return points, weights if weights.size else data.power_scale


__all__ = ["monitor_plane_coordinates_3d", "monitor_plane_quadrature"]
